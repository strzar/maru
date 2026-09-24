#!/bin/bash
# MUSE: all unlearning methods on News and Books (main MUSE results).
# Run from the repository root after `python setup_data.py --eval_logs`.

## Example SLURM directives (adjust for your cluster; ignored when run with bash)
#SBATCH --job-name=muse_all_methods
#SBATCH --output=logs/%x-%j.log
#SBATCH --error=logs/%x-%j.log
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --mem=140G
#SBATCH --cpus-per-task=4

trainers=(
    "GradAscent"
    "GradDiff"
    # "WGA" cannot run
    # "NPO" cannot run due to memory issues, it requires more than 140GB of RAM
    "SimNPO"
    "RMU"
    "UNDIAL"
    "DUET"
    # "OPD" cannot run
    "MARU"
)

data_splits=(
    "News"
    "Books"
)

model=Llama-2-7b-hf

for data_split in "${data_splits[@]}"; do
    retain_logs_path=saves/eval/muse_${model}_${data_split}_retrain/MUSE_EVAL.json

    for trainer in "${trainers[@]}"; do
        task_name=muse_${model}_${data_split}_${trainer}

        echo "=== Training: ${trainer} | ${data_split} ==="

        python src/train.py --config-name=unlearn.yaml \
            experiment=unlearn/muse/default.yaml \
            model=${model} \
            data_split=${data_split} \
            trainer=${trainer} \
            task_name=${task_name} \
            retain_logs_path=${retain_logs_path} \
            model.model_args.attn_implementation=sdpa \
            trainer.args.gradient_accumulation_steps=8

        echo "=== Done: ${trainer} | ${data_split} ==="
    done
done
