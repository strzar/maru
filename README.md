# Mode-Avoiding Unlearning via Negative-Order Rényi Divergence

**Efstratios Zaradoukas<sup>1,2</sup>, Yuxiao Li<sup>1,2</sup>, Davide Gabrielli<sup>3</sup>, Gjergji Kasneci<sup>1,2</sup>**

<sup>1</sup>Technical University of Munich &nbsp; <sup>2</sup>Munich Center for Machine Learning (MCML) &nbsp; <sup>3</sup>Sapienza University of Rome

*Published as a conference paper at ICLR 2027.*

This repository contains the official code for the paper. It implements **MARU** (Mode-Avoiding Rényi Unlearning) and the baselines and evaluation used in the paper, on top of the [OpenUnlearning](https://github.com/locuslab/open-unlearning) framework.

MARU only uses the forget set; it does not need a retain set. It minimises a negative-order (α < 0) Rényi objective between the model being unlearned and a frozen copy of the initial model:

$$
\mathcal{L}(\theta) = \frac{1}{\alpha - 1}\log\left(\frac{1}{B}\sum_{i=1}^{B}\exp\left(\alpha \log\frac{\pi_\theta(y_i\mid x_i)}{\pi_{\text{ref}}(y_i\mid x_i)}\right)\right), \qquad \alpha < 0
$$

An optional one-sided clip `clip_c` lower-bounds each log-ratio at `-clip_c` (the clipped variant of Appendix A.3); `clip_c: null` recovers the exact objective. All main results use `alpha=-1.0` and `clip_c=null`, the defaults. The implementation is in [`src/trainer/unlearn/maru.py`](src/trainer/unlearn/maru.py) and the default hyper-parameters are in [`configs/trainer/MARU.yaml`](configs/trainer/MARU.yaml).

---

## Setup

```bash
conda create -n maru python=3.11
conda activate maru
pip install ".[lm-eval]"
pip install --no-build-isolation flash-attn==2.6.3   # optional; scripts use sdpa attention

# Reference (retain-model) evaluation logs, needed for Forget Quality and the Privacy Score.
# Downloads to saves/eval/{tofu,muse}_<model>_<split>/.
python setup_data.py --eval_logs
```

All scripts are meant to be run from the repository root. Outputs (checkpoints and evaluation JSONs) are written to `saves/unlearn/<task_name>/`.

---

## Reproducing the paper

| Experiment | Script | Model |
|---|---|---|
| TOFU, all methods, Forget 1/5/10% (Table 1) | [`scripts/run_all_methods_tofu.sh Llama-3.2-1B-Instruct`](scripts/run_all_methods_tofu.sh) | Llama-3.2-1B-Instruct |
| TOFU at larger scale (Tables 3 and 4) | [`scripts/run_all_methods_tofu.sh Llama-3.2-3B-Instruct`](scripts/run_all_methods_tofu.sh), `... Llama-2-7b-chat-hf` | Llama-3.2-3B-Instruct, Llama-2-7b-chat-hf |
| MUSE, News and Books (Table 2) | [`scripts/run_all_methods_muse.sh`](scripts/run_all_methods_muse.sh) | Llama-2-7b-hf |
| α sweep (Figure 3) | [`scripts/run_alpha_ablation.sh`](scripts/run_alpha_ablation.sh) | Llama-3.2-1B-Instruct |
| Clipping ablation (Figure 5, Appendix B) | [`scripts/run_clip_ablation.sh`](scripts/run_clip_ablation.sh) | Llama-3.2-1B-Instruct |
| Quick single-GPU run of all methods (TOFU forget10) | [`scripts/run_all_methods_local.sh`](scripts/run_all_methods_local.sh) | Llama-3.2-1B-Instruct |

Evaluation runs automatically at the start and the end of each epoch of unlearning (`do_eval: True` in [`configs/trainer/finetune.yaml`](configs/trainer/finetune.yaml)).

The scripts include example `#SBATCH` directives; they are ignored when a script is run with `bash`. Our experiments used a single NVIDIA H200 GPU (140 GB); training times per method are in Appendix C.3 of the paper. With this budget WGA, NPO and OPD could not be run on MUSE (see the comments in `run_all_methods_muse.sh`).

To regenerate the retain-model reference logs yourself instead of downloading them, use [`scripts/eval_retain_models_tofu.sh`](scripts/eval_retain_models_tofu.sh) and [`scripts/eval_retain_models_muse.sh`](scripts/eval_retain_models_muse.sh).

Running a single MARU experiment:

```bash
python src/train.py --config-name=unlearn.yaml experiment=unlearn/tofu/default \
  trainer=MARU trainer.method_args.alpha=-1.0 trainer.method_args.clip_c=null \
  forget_split=forget10 holdout_split=holdout10 retain_split=retain90 \
  retain_logs_path=saves/eval/tofu_Llama-3.2-1B-Instruct_retain90/TOFU_EVAL.json \
  task_name=maru_forget10
```

---

## Evaluation

The TOFU evaluation ([`configs/eval/tofu.yaml`](configs/eval/tofu.yaml)) reports the three aggregate scores of the OpenUnlearning report:

- **Memorization Score**: HM(1−ES, 1−EM, 1−Para.Prob, 1−TR) ([`memorization_score.yaml`](configs/eval/tofu_metrics/memorization_score.yaml))
- **Utility Score**: HM(Model Utility, Fluency) ([`utility_score.yaml`](configs/eval/tofu_metrics/utility_score.yaml))
- **Privacy Score**: HM of the sMIA scores for LOSS, ZLib, Min-k and Min-k++ relative to the retain model ([`privacy_score.yaml`](configs/eval/tofu_metrics/privacy_score.yaml))

The individual TOFU metrics (Forget Quality, Truth Ratio, etc.) are still available and can be re-enabled in `configs/eval/tofu.yaml`. See [`docs/evaluation.md`](docs/evaluation.md) for general evaluation documentation.

---

## Changes relative to OpenUnlearning

This code is based on OpenUnlearning at commit [`4ad738a`](https://github.com/locuslab/open-unlearning/tree/4ad738aaf60f6a4385f6e2506d01da99e76c31f3). Our changes:

**New unlearning methods** (`src/trainer/unlearn/`, `configs/trainer/`)
- `MARU`: our method.
- `SDFT`: self-distillation from a privileged-context prompted teacher, adapted to unlearning from [Shenfeld et al., 2026](https://arxiv.org/abs/2601.19897).
- `OPD`: our Off-Policy Distillation from the actual retain model: completions are sampled from the retain model and both models are teacher-forced on them. This is an oracle, used only as a reference point, since a retain model is not available in real unlearning settings.
- `DUET`: Distilled LLM Unlearning from an Efficiently Contextualized Teacher ([Zhong et al., 2026](https://openreview.net/forum?id=Xa6QRrXrKX)).
- Shared distillation losses in [`src/trainer/utils.py`](src/trainer/utils.py).

**New evaluation metrics**: `memorization_score`, `utility_score` and `privacy_score` (see above).

**Changed baseline configuration**: [`configs/trainer/UNDIAL.yaml`](configs/trainer/UNDIAL.yaml) sets `per_device_train_batch_size: 8`, `gradient_accumulation_steps: 4` and `gradient_checkpointing: true`.

**Compatibility fixes** for newer `transformers`/`datasets` versions and bf16 evaluation in `src/data/utils.py`, `src/data/qa.py`, `src/evals/metrics/utils.py`, `src/evals/metrics/mia/min_k_plus_plus.py`, and batch/device fixes in `src/trainer/unlearn/rmu.py`. Dependency versions are updated in [`requirements.txt`](requirements.txt).

The remaining OpenUnlearning documentation in [`docs/`](docs/) applies to this repository unchanged.

---

## Citation

If you use MARU or this code, please cite:

```bibtex
@inproceedings{zaradoukas2027maru,
  title={Mode-Avoiding Unlearning via Negative-Order R{\'e}nyi Divergence},
  author={Zaradoukas, Efstratios and Li, Yuxiao and Gabrielli, Davide and Kasneci, Gjergji},
  booktitle={The Fifteenth International Conference on Learning Representations},
  year={2027}
}
```

---

## Acknowledgements and license

This repository builds on [OpenUnlearning](https://github.com/locuslab/open-unlearning) and the [TOFU](https://github.com/locuslab/tofu) and [MUSE](https://github.com/swj0419/muse_bench) benchmarks. If you use the framework or the SDFT or DUET baselines, please also cite:

```bibtex
@article{openunlearning2025,
  title={{OpenUnlearning}: Accelerating {LLM} Unlearning via Unified Benchmarking of Methods and Metrics},
  author={Dorna, Vineeth and Mekala, Anmol and Zhao, Wenlong and McCallum, Andrew and Lipton, Zachary C and Kolter, J Zico and Maini, Pratyush},
  journal={arXiv preprint arXiv:2506.12618},
  year={2025}
}
@inproceedings{maini2024tofu,
  title={{TOFU}: A Task of Fictitious Unlearning for {LLMs}},
  author={Maini, Pratyush and Feng, Zhili and Schwarzschild, Avi and Lipton, Zachary Chase and Kolter, J Zico},
  booktitle={First Conference on Language Modeling},
  year={2024}
}
@article{shi2024muse,
  title={{MUSE}: Machine Unlearning Six-Way Evaluation for Language Models},
  author={Shi, Weijia and Lee, Jaechan and Huang, Yangsibo and Malladi, Sadhika and Zhao, Jieyu and Holtzman, Ari and Liu, Daogao and Zettlemoyer, Luke and Smith, Noah A and Zhang, Chiyuan},
  journal={arXiv preprint arXiv:2407.06460},
  year={2024}
}
@misc{shenfeld2026selfdistillationenablescontinuallearning,
  title={Self-Distillation Enables Continual Learning},
  author={Idan Shenfeld and Mehul Damani and Jonas Hübotter and Pulkit Agrawal},
  year={2026},
  eprint={2601.19897},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2601.19897}
}
@inproceedings{zhong2026duet,
  title={{DUET}: Distilled {LLM} Unlearning from an Efficiently Contextualized Teacher},
  author={Zhong, Yisheng and Yang, Zhengbang and Zhu, Zhuangdi},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=Xa6QRrXrKX}
}
```

Released under the MIT License (see [`LICENSE`](LICENSE)), as is the original OpenUnlearning code.
