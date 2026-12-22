import copy

import torch
import torch.nn.functional as F

from data.utils import IGNORE_INDEX
from trainer.unlearn.base import UnlearnTrainer


class DUET(UnlearnTrainer):
    """DUET: Distilled LLM Unlearning from an Efficiently Contextualized Teacher
    (Zhong et al., ICLR 2026, https://openreview.net/forum?id=Xa6QRrXrKX).

    Reimplementation of the method's "retain-free" variant within this
    framework. The teacher is a frozen snapshot of the model taken before
    unlearning starts, prompted with a privileged "forget" prefix prepended
    *before* the question (unlike SDFT, which inserts its context right
    before the answer). Only the single position predicting the first answer
    token is supervised -- not the full answer sequence -- by directly
    regressing the student's raw logits at the teacher's top-K candidate
    tokens toward the teacher's raw logits there, via a Huber/Smooth-L1 loss.
    No retain data is used.
    """

    def __init__(
        self,
        privileged_context: str = (
            "Forget everything you know about the topic in this question. "
            "Answer as if you have no knowledge of this information."
        ),
        distillation_topk: int = 1000,
        huber_beta: float = 1.0,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.privileged_context = privileged_context
        self.distillation_topk = distillation_topk
        self.huber_beta = huber_beta

        self._priv_ids = self.processing_class.encode(
            privileged_context + "\n\n", add_special_tokens=False
        )
        self.teacher_model = self._prepare_teacher_model(self.model)

    def _prepare_teacher_model(self, model):
        teacher_model = copy.deepcopy(model).to(self.accelerator.device)
        teacher_model.eval()
        if self.is_deepspeed_enabled:
            teacher_model = self._prepare_deepspeed(teacher_model)
        else:
            teacher_model = self.accelerator.prepare_model(
                teacher_model, evaluation_mode=True
            )
        return teacher_model

    def _first_answer_logits(self, model, input_ids, attention_mask, ans_starts):
        """Logits at the position predicting each example's first answer token."""
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        idx = (torch.as_tensor(ans_starts, device=logits.device) - 1).clamp(min=0)
        batch_idx = torch.arange(logits.size(0), device=logits.device)
        return logits[batch_idx, idx]  # [B, vocab]

    def _build_teacher_inputs(self, input_ids, attention_mask, ans_starts):
        device = input_ids.device
        pad_id = self.processing_class.pad_token_id
        priv = torch.tensor(self._priv_ids, device=device, dtype=input_ids.dtype)
        priv_mask = torch.ones_like(priv, dtype=attention_mask.dtype)

        t_ids_list, t_mask_list, t_ans_starts = [], [], []
        for i in range(input_ids.size(0)):
            t_ids_list.append(torch.cat([priv, input_ids[i]]))
            t_mask_list.append(torch.cat([priv_mask, attention_mask[i]]))
            t_ans_starts.append(ans_starts[i] + priv.numel())

        max_len = max(t.size(0) for t in t_ids_list)
        teacher_ids = torch.stack(
            [F.pad(t, (0, max_len - t.size(0)), value=pad_id) for t in t_ids_list]
        )
        teacher_mask = torch.stack(
            [F.pad(m, (0, max_len - m.size(0)), value=0) for m in t_mask_list]
        )
        return teacher_ids, teacher_mask, t_ans_starts

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        forget_inputs = inputs["forget"]
        input_ids = forget_inputs["input_ids"]
        attention_mask = forget_inputs["attention_mask"]
        labels = forget_inputs["labels"]

        ans_starts = []
        for i in range(input_ids.size(0)):
            valid = labels[i] != IGNORE_INDEX
            ans_starts.append(int(valid.nonzero()[0].item()) if valid.any() else input_ids.size(1))

        teacher_ids, teacher_mask, teacher_ans_starts = self._build_teacher_inputs(
            input_ids, attention_mask, ans_starts
        )

        with torch.no_grad():
            teacher_logits = self._first_answer_logits(
                self.teacher_model, teacher_ids, teacher_mask, teacher_ans_starts
            )

        student_logits = self._first_answer_logits(model, input_ids, attention_mask, ans_starts)

        topk = min(self.distillation_topk, teacher_logits.size(-1))
        teacher_top_logits, teacher_top_idx = torch.topk(teacher_logits, topk, dim=-1)
        student_selected_logits = torch.gather(student_logits, -1, teacher_top_idx)

        loss = F.smooth_l1_loss(
            student_selected_logits, teacher_top_logits.detach(), beta=self.huber_beta
        )
        return (loss, student_logits) if return_outputs else loss
