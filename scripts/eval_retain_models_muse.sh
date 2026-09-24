#!/bin/bash
# Optional: regenerate MUSE retain-model reference logs locally instead of
# downloading them with `python setup_data.py --eval_logs`. Output goes to
# saves/eval/muse_<model>_<data_split>_retrain/MUSE_EVAL.json. Run from the
# repository root.

## Example SLURM directives (adjust for your cluster; ignored when run with bash)
#SBATCH --job-name=muse_eval_retain_models
#SBATCH --output=logs/%x-%j.log
#SBATCH --error=logs/%x-%j.log
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --mem=80G
#SBATCH --cpus-per-task=4

model=Llama-2-7b-hf

data_splits=(
    "News"
    "Books"
)

for data_split in "${data_splits[@]}"; do
    task_name=muse_${model}_${data_split}_retrain

    python src/eval.py \
        experiment=eval/muse/default.yaml \
        model=${model} \
        data_split=${data_split} \
        model.model_args.pretrained_model_name_or_path=muse-bench/MUSE-${data_split}_retrain \
        model.model_args.attn_implementation=sdpa \
        task_name=${task_name}
done
