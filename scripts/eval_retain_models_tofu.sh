#!/bin/bash
# Optional: regenerate TOFU retain-model reference logs locally instead of
# downloading them with `python setup_data.py --eval_logs`. Output goes to
# saves/eval/tofu_<model>_<retain_split>/TOFU_EVAL.json, the path the
# unlearning scripts read. Run from the repository root.

## Example SLURM directives (adjust for your cluster; ignored when run with bash)
#SBATCH --job-name=tofu_eval_retain_models
#SBATCH --output=logs/%x-%j.log
#SBATCH --error=logs/%x-%j.log
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --mem=80G
#SBATCH --cpus-per-task=4

model=${1:-Llama-2-7b-chat-hf}

splits=(
    "forget01 holdout01 retain99"
    "forget05 holdout05 retain95"
    "forget10 holdout10 retain90"
)

for split in "${splits[@]}"; do
    forget_split=$(echo $split | cut -d' ' -f1)
    holdout_split=$(echo $split | cut -d' ' -f2)
    retain_split=$(echo $split | cut -d' ' -f3)
    model_path=open-unlearning/tofu_${model}_${retain_split}

    python src/eval.py \
        experiment=eval/tofu/default \
        model=${model} \
        model.model_args.pretrained_model_name_or_path=${model_path} \
        model.tokenizer_args.pretrained_model_name_or_path=${model_path} \
        model.model_args.attn_implementation=sdpa \
        forget_split=${forget_split} \
        holdout_split=${holdout_split} \
        task_name=tofu_${model}_${retain_split}
done
