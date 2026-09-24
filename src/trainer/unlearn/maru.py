import copy

import torch
import torch.nn.functional as F

from data.utils import IGNORE_INDEX
from trainer.unlearn.base import UnlearnTrainer


class MARU(UnlearnTrainer):
    """Mode Avoiding Rényi Unlearning via a negative Rényi divergence objective.

    Retain-set-free: only the forget set is used. The loss anchors the student
    to a frozen reference (π_ref = initial model) via:

        L(θ) = 1/(α-1) · log( 1/B · Σ exp(α · log π_θ(y|x)/π_ref(y|x)) ),  α < 0

    With α < 0 this pushes π_θ away from π_ref on the forget distribution while
    the log-ratio weighting acts as RL's Razor — up-weighting already-forgotten
    examples and preventing global parameter drift.

    Since α < 0 makes the self-normalized softmax weight examples more heavily
    the more negative their log-ratio is (i.e. the more already-forgotten they
    are), the weighting can runaway-concentrate onto a handful of examples,
    especially with small per-device batches. `clip_c` lower-bounds the
    log-ratio fed into the softmax (a one-sided PPO/V-trace-style clip) so an
    example stops earning extra weight once it's been suppressed past that
    point; `None` disables clipping and recovers the exact Eq. 12 objective.
    """

    def __init__(
        self, alpha: float = -1.0, clip_c: float | None = None, *args, **kwargs
    ):
        assert alpha < 0, "alpha must be < 0 for the negative Rényi objective"
        assert clip_c is None or clip_c > 0, "clip_c must be > 0"
        super().__init__(*args, **kwargs)
        self.alpha = alpha
        self.clip_c = clip_c
        self._ref_model = self._init_ref_model()

    def _init_ref_model(self):
        ref = copy.deepcopy(self.accelerator.unwrap_model(self.model))
        ref.eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        if self.is_deepspeed_enabled:
            ref = self._prepare_deepspeed(ref)
        else:
            ref = self.accelerator.prepare_model(ref, evaluation_mode=True)
        return ref

    @staticmethod
    def _seq_log_probs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """Sum log p(y_t | context) over supervised positions for each sample.

        Args:
            logits: [B, T, V]
            labels: [B, T]  — IGNORE_INDEX where not supervised

        Returns:
            [B] summed sequence log-probs
        """
        shift_logits = logits[:, :-1, :]  # [B, T-1, V]
        shift_labels = labels[:, 1:]      # [B, T-1]
        mask = shift_labels != IGNORE_INDEX

        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_lp = log_probs.gather(
            2, shift_labels.clamp(min=0).unsqueeze(2)
        ).squeeze(2)  # [B, T-1]

        return (token_lp * mask).sum(dim=-1)  # [B]

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        forget = inputs["forget"]
        input_ids      = forget["input_ids"]
        attention_mask = forget["attention_mask"]
        labels         = forget["labels"]

        student_logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        log_pi_theta = self._seq_log_probs(student_logits, labels)  # [B]

        with torch.no_grad():
            ref_logits = self._ref_model(input_ids=input_ids, attention_mask=attention_mask).logits
        log_pi_ref = self._seq_log_probs(ref_logits, labels)  # [B]

        log_ratio = log_pi_theta - log_pi_ref  # [B]

        # One-sided clip: only the lower tail (already-suppressed examples) is
        # capped, so examples with ratio ≈ 0 (not yet forgotten) still receive
        # unbounded pressure. See class docstring.
        if self.clip_c is not None:
            log_ratio_w = log_ratio.clamp(min=-self.clip_c)
        else:
            log_ratio_w = log_ratio

        # Numerically stable Rényi objective via logsumexp:
        #   L = 1/(α-1) · (logsumexp(α·log_ratio) − log B)
        alpha = self.alpha
        B = log_ratio.size(0)
        log_B = torch.log(torch.tensor(B, dtype=log_ratio.dtype, device=log_ratio.device))
        loss = (torch.logsumexp(alpha * log_ratio_w, dim=0) - log_B) / (alpha - 1)

        return loss
