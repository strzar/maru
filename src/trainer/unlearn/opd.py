import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

from data.utils import IGNORE_INDEX
from trainer.unlearn.base import UnlearnTrainer
from trainer.utils import full_distillation_loss, topk_distillation_loss


class OPD(UnlearnTrainer):
    """OPD: Off-Policy Distillation from the ideal retain model.

    Off-policy with respect to the student: completions are sampled from the
    retain model (the teacher), not from the model being unlearned.

    For each forget question, a completion is sampled from the real retain
    model (trained without the forget set) -- the question is the only thing
    used from the forget dataset, its recorded answer is never read. Both the
    retain model and the student are then teacher-forced on that *same*
    sampled completion, so their next-token distributions are compared under
    an identical conditioning context at every position; this is what makes
    the per-position divergence well-defined (two models decoding
    independently would diverge in content after the first token, so
    "position i" would no longer refer to the same conditional event for
    both).

    Since the real retain model is normally unavailable, OPD is not a
    deployable unlearning method -- it is an upper-bound/consistency check on
    how closely SDFT's self-distillation (which uses a privileged-context
    prompted version of the same model as the teacher, instead of a real
    retain model) approximates this oracle.
    """

    def __init__(
        self,
        retain_model_path: str,
        distillation_alpha: float = 1.0,
        distillation_topk: int = 100,
        distillation_add_tail: bool = False,
        rollout_max_new_tokens: int = 64,
        rollout_do_sample: bool = False,
        rollout_temperature: float = 1.0,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.distillation_alpha = distillation_alpha
        self.distillation_topk = distillation_topk
        self.distillation_add_tail = distillation_add_tail
        self.rollout_max_new_tokens = rollout_max_new_tokens
        self.rollout_do_sample = rollout_do_sample
        self.rollout_temperature = rollout_temperature
        self.retain_model = self._prepare_retain_model(retain_model_path)

    def _prepare_retain_model(self, retain_model_path):
        retain_model = AutoModelForCausalLM.from_pretrained(
            retain_model_path, torch_dtype=self.model.dtype
        ).to(self.accelerator.device)
        retain_model.eval()
        if self.is_deepspeed_enabled:
            retain_model = self._prepare_deepspeed(retain_model)
        else:
            retain_model = self.accelerator.prepare_model(
                retain_model, evaluation_mode=True
            )
        return retain_model

    def _generate_teacher_rollouts(self, input_ids, attention_mask, labels):
        """Sample a completion from the retain model for each example's question
        only (everything before its recorded answer), discarding the recorded
        answer entirely. Returns the prompt+completion sequences padded to a
        common length, plus a boolean mask marking the sampled completion
        positions (these are what the distillation loss is computed over).
        """
        device = input_ids.device
        pad_id = self.processing_class.pad_token_id
        eos_id = self.processing_class.eos_token_id
        retain_model = self.accelerator.unwrap_model(self.retain_model)

        full_ids_list, loss_mask_list = [], []

        for i in range(input_ids.size(0)):
            valid = labels[i] != IGNORE_INDEX
            ans_start = int(valid.nonzero()[0].item()) if valid.any() else input_ids.size(1)

            prompt_ids = input_ids[i, :ans_start].unsqueeze(0)
            prompt_mask = attention_mask[i, :ans_start].unsqueeze(0)

            with torch.no_grad():
                rollout = retain_model.generate(
                    input_ids=prompt_ids,
                    attention_mask=prompt_mask,
                    max_new_tokens=self.rollout_max_new_tokens,
                    do_sample=self.rollout_do_sample,
                    temperature=self.rollout_temperature if self.rollout_do_sample else None,
                    top_p=None,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
            completion_ids = rollout[0, prompt_ids.size(1):]

            full_ids = torch.cat([prompt_ids[0], completion_ids])
            loss_mask = torch.zeros_like(full_ids, dtype=torch.bool)
            loss_mask[prompt_ids.size(1):] = True  # only the sampled completion is supervised

            full_ids_list.append(full_ids)
            loss_mask_list.append(loss_mask)

        max_len = max(t.size(0) for t in full_ids_list)
        rollout_ids = torch.stack(
            [F.pad(t, (0, max_len - t.size(0)), value=pad_id) for t in full_ids_list]
        )
        rollout_mask = torch.stack(
            [
                F.pad(torch.ones_like(t), (0, max_len - t.size(0)), value=0)
                for t in full_ids_list
            ]
        )
        loss_mask = torch.stack(
            [F.pad(m, (0, max_len - m.size(0)), value=False) for m in loss_mask_list]
        )

        return rollout_ids.to(device), rollout_mask.to(device), loss_mask.to(device)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        forget_inputs = inputs["forget"]
        input_ids = forget_inputs["input_ids"]
        attention_mask = forget_inputs["attention_mask"]
        labels = forget_inputs["labels"]

        rollout_ids, rollout_mask, loss_mask = self._generate_teacher_rollouts(
            input_ids, attention_mask, labels
        )

        # Both models are teacher-forced on the *same* sampled sequence, so their
        # next-token distributions at each position are conditioned on identical
        # context and are therefore directly comparable.
        student_logits = model(input_ids=rollout_ids, attention_mask=rollout_mask).logits

        with torch.no_grad():
            teacher_logits = self.retain_model(
                input_ids=rollout_ids, attention_mask=rollout_mask
            ).logits

        s_shift = student_logits[:, :-1, :]
        t_shift = teacher_logits[:, :-1, :]
        valid_bool = loss_mask[:, 1:]  # token at position j is predicted by logits at j-1

        if valid_bool.sum() == 0:
            return student_logits.sum() * 0.0

        batch_idx = valid_bool.nonzero(as_tuple=True)[0]
        s_log = s_shift[valid_bool]
        t_log = t_shift[valid_bool]

        if self.distillation_topk:
            per_token = topk_distillation_loss(
                s_log,
                t_log.detach(),
                topk=self.distillation_topk,
                alpha=self.distillation_alpha,
                add_tail=self.distillation_add_tail,
            )
        else:
            per_token = full_distillation_loss(
                s_log,
                t_log.detach(),
                alpha=self.distillation_alpha,
            )

        # Mean over each example's own rollout tokens first, then average across the
        # batch, so every forget example contributes equally regardless of rollout length.
        batch_size = student_logits.size(0)
        token_counts = valid_bool.sum(-1).clamp(min=1.0)
        per_example_sums = per_token.new_zeros(batch_size).scatter_add_(0, batch_idx, per_token)
        per_example_loss = per_example_sums / token_counts
        loss = per_example_loss.mean()
        return (loss, student_logits) if return_outputs else loss
