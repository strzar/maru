#!/bin/bash
# MARU joint (alpha, clip_c) ablation on TOFU forget10.
# Run from the repository root after `python setup_data.py --eval_logs`.

## Example SLURM directives (adjust for your cluster; ignored when run with bash)
#SBATCH --job-name=maru_clip_ablation
#SBATCH --output=logs/%x-%j.log
#SBATCH --error=logs/%x-%j.log
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --mem=140G
#SBATCH --cpus-per-task=4

model=Llama-3.2-1B-Instruct
model_path=open-unlearning/tofu_${model}_full

forget_split=forget10
holdout_split=holdout10
retain_split=retain90
retain_logs_path=saves/eval/tofu_${model}_${retain_split}/TOFU_EVAL.json

# Joint (alpha, clip_c) grid — clip_c and |alpha| both control how concentrated
# the self-normalized softmax weights get, so they're swept together rather
# than as independent axes (see maru.py docstring). clip_c=none reproduces the
# unclipped Eq. 12 objective and is the baseline each alpha is compared against.
maru_alphas=(-0.5 -1.0 -2.0)
maru_clips=(null 2.0 5.0 10.0)  # "null" -> Hydra None, i.e. no clipping (baseline)

for alpha in "${maru_alphas[@]}"; do
    for clip_c in "${maru_clips[@]}"; do
        task_name="maru_clip_ablation_alpha${alpha}_clip${clip_c}_forget10"

        echo "=== Running MARU alpha=${alpha} clip_c=${clip_c} ==="

        python src/train.py --config-name=unlearn.yaml \
            experiment=unlearn/tofu/default.yaml \
            trainer=MARU \
            model=${model} \
            model.model_args.pretrained_model_name_or_path=${model_path} \
            model.tokenizer_args.pretrained_model_name_or_path=${model_path} \
            model.model_args.attn_implementation=sdpa \
            task_name=${task_name} \
            forget_split=${forget_split} \
            holdout_split=${holdout_split} \
            retain_split=${retain_split} \
            retain_logs_path=${retain_logs_path} \
            trainer.args.gradient_accumulation_steps=8 \
            trainer.method_args.alpha=${alpha} \
            trainer.method_args.clip_c=${clip_c}

        echo "=== Done: MARU alpha=${alpha} clip_c=${clip_c} ==="
    done
done
