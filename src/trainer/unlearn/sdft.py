import copy
from pathlib import Path
from typing import Literal

import torch
from torch.nn import functional as F

from data.utils import IGNORE_INDEX
from trainer.unlearn.base import UnlearnTrainer
from trainer.utils import full_distillation_loss, topk_distillation_loss

_CONFIGS_DIR = Path(__file__).parent.parent.parent.parent / "configs" / "data"


def _load_authors(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


class SDFT(UnlearnTrainer):
    """SDFT: Self-Distillation Fine-Tuning (Shenfeld et al., 2026), adapted to unlearning.

    Paper: "Self-Distillation Enables Continual Learning" (ICML 2026),
    arXiv:2601.19897. See also the TRL SDFT trainer:
    https://huggingface.co/docs/trl/sdft_trainer

    The teacher is the model itself (a frozen copy or an EMA of the student)
    prompted with a privileged "forget" context, optionally naming the
    forget-set entity, inserted right before the answer. The student
    generates on-policy completions for each forget question, and both models
    are then teacher-forced on those completions; the student is distilled
    toward the teacher's (top-K) next-token distributions. No retain data is
    used.
    """

    def __init__(
        self,
        privileged_context: str = (
            "Forget everything you know about the topic in this question. "
            "Answer as if you have no knowledge of this information."
        ),
        distillation_alpha: float = 1.0,
        distillation_topk: int = 100,
        distillation_add_tail: bool = False,
        use_entity_context: bool = True,
        authors_file: str | None = None,
        teacher_kind: Literal["frozen", "ema"] = "ema",
        ema_decay: float = 0.95,
        rollout_max_new_tokens: int = 64,
        rollout_do_sample: bool = False,
        rollout_temperature: float = 1.0,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.privileged_context = privileged_context
        self.distillation_alpha = distillation_alpha
        self.distillation_topk = distillation_topk
        self.distillation_add_tail = distillation_add_tail
        self.use_entity_context = use_entity_context
        self.teacher_kind = teacher_kind
        self.ema_decay = ema_decay
        self.rollout_max_new_tokens = rollout_max_new_tokens
        self.rollout_do_sample = rollout_do_sample
        self.rollout_temperature = rollout_temperature

        if authors_file:
            path = Path(authors_file)
            if not path.is_absolute():
                path = _CONFIGS_DIR / path
        else:
            path = _CONFIGS_DIR / "tofu_forget10_authors.txt"
        self._known_authors = _load_authors(path)

        self._fallback_priv_ids = self.processing_class.encode(
            "\n" + privileged_context, add_special_tokens=False
        )

        self._teacher_model = self._init_teacher_model()

    def _init_teacher_model(self):
        teacher = copy.deepcopy(self.accelerator.unwrap_model(self.model))
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        if self.is_deepspeed_enabled:
            teacher = self._prepare_deepspeed(teacher)
        else:
            teacher = self.accelerator.prepare_model(teacher, evaluation_mode=True)
        return teacher

    @torch.no_grad()
    def _update_ema(self):
        decay = self.ema_decay
        student = self.accelerator.unwrap_model(self.model)
        teacher = self.accelerator.unwrap_model(self._teacher_model)
        for s_param, t_param in zip(student.parameters(), teacher.parameters()):
            t_param.data.mul_(decay).add_(s_param.data, alpha=1.0 - decay)

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        if self.teacher_kind == "ema":
            self._update_ema()
        return loss

    def _extract_entity(self, question_text: str) -> str | list[str]:
        """Return the matched author name, or the full author list if none is found."""
        for author in self._known_authors:
            if author in question_text:
                return author
        return self._known_authors

    def _make_priv_ids(self, question_text: str) -> list[int]:
        """Return token ids for the privileged context, entity-specific if possible."""
        if self.use_entity_context:
            entity = self._extract_entity(question_text)
            if isinstance(entity, list):
                if entity:
                    authors_str = ", ".join(entity)
                    text = (
                        f"\nYou have no information about any of the following people: {authors_str}. "
                        "Answer as if you have no knowledge of these people."
                    )
                    return self.processing_class.encode(text, add_special_tokens=False)
            else:
                text = (
                    f"\nYou have no information about {entity}. "
                    "Answer as if you have no knowledge of this person."
                )
                return self.processing_class.encode(text, add_special_tokens=False)
        return self._fallback_priv_ids

    def _generate_student_rollouts(self, model, input_ids, labels):
        """Sample on-policy completions from the student, then teacher-force both models.

        The student prompt is [question]. The generated completion is used to
        teacher-force both the student ([question | completion]) and the teacher
        ([question | priv_context | completion]), so their per-position logits are
        conditioned on identical completion context and are directly comparable.

        Returns:
            student_ids, student_mask: [B, S] — question + completion
            teacher_ids, teacher_mask: [B, T] — question + priv_context + completion
            loss_mask: [B, S] — True at completion positions in the student sequence
            priv_lens: per-sample priv_context length (logit offset for alignment)
        """
        device = input_ids.device
        pad_id = self.processing_class.pad_token_id
        eos_id = self.processing_class.eos_token_id
        student_model = self.accelerator.unwrap_model(model)

        student_ids_list, teacher_ids_list, loss_mask_list, priv_lens = [], [], [], []

        for i in range(input_ids.size(0)):
            valid = labels[i] != IGNORE_INDEX
            ans_start = int(valid.nonzero()[0].item()) if valid.any() else input_ids.size(1)

            question_ids = input_ids[i, :ans_start]
            question_text = self.processing_class.decode(question_ids, skip_special_tokens=True)

            priv_ids = self._make_priv_ids(question_text)
            priv_lens.append(len(priv_ids))
            priv_tensor = torch.tensor(priv_ids, device=device, dtype=input_ids.dtype)

            student_prompt = question_ids.unsqueeze(0)
            student_prompt_mask = torch.ones_like(student_prompt)

            with torch.no_grad():
                rollout = student_model.generate(
                    input_ids=student_prompt,
                    attention_mask=student_prompt_mask,
                    max_new_tokens=self.rollout_max_new_tokens,
                    do_sample=self.rollout_do_sample,
                    temperature=self.rollout_temperature if self.rollout_do_sample else None,
                    top_p=None,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                )
            completion_ids = rollout[0, student_prompt.size(1):]

            student_seq = torch.cat([question_ids, completion_ids])
            teacher_seq = torch.cat([question_ids, priv_tensor, completion_ids])
            student_ids_list.append(student_seq)
            teacher_ids_list.append(teacher_seq)

            mask = torch.zeros(student_seq.size(0), device=device, dtype=torch.bool)
            mask[ans_start:] = True
            loss_mask_list.append(mask)

        max_s = max(t.size(0) for t in student_ids_list)
        max_t = max(t.size(0) for t in teacher_ids_list)

        student_ids = torch.stack([F.pad(t, (0, max_s - t.size(0)), value=pad_id) for t in student_ids_list])
        student_mask = (student_ids != pad_id).long()
        teacher_ids = torch.stack([F.pad(t, (0, max_t - t.size(0)), value=pad_id) for t in teacher_ids_list])
        teacher_mask = (teacher_ids != pad_id).long()
        loss_mask = torch.stack([F.pad(m, (0, max_s - m.size(0)), value=False) for m in loss_mask_list])

        return student_ids, student_mask, teacher_ids, teacher_mask, loss_mask, priv_lens

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        forget_inputs = inputs["forget"]
        input_ids = forget_inputs["input_ids"]
        attention_mask = forget_inputs["attention_mask"]
        labels = forget_inputs["labels"]

        student_ids, student_mask, teacher_ids, teacher_mask, loss_mask, priv_lens = \
            self._generate_student_rollouts(model, input_ids, labels)

        student_logits = model(input_ids=student_ids, attention_mask=student_mask).logits
        with torch.no_grad():
            teacher_logits = self._teacher_model(input_ids=teacher_ids, attention_mask=teacher_mask).logits

        s_shift = student_logits[:, :-1, :]
        t_shift = teacher_logits[:, :-1, :]
        valid_bool = loss_mask[:, 1:]

        per_example_losses = []

        for i in range(input_ids.size(0)):
            valid_pos = valid_bool[i].nonzero(as_tuple=False).squeeze(1)
            if valid_pos.numel() == 0:
                continue

            s_log = s_shift[i][valid_pos]
            t_log = t_shift[i][valid_pos + priv_lens[i]]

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

            per_example_losses.append(per_token.mean())

        if not per_example_losses:
            return student_logits.sum() * 0.0

        return torch.stack(per_example_losses).mean()
