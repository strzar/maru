#!/bin/bash
# TOFU: all unlearning methods on all forget splits.
# Llama-3.2-1B-Instruct -> Table 1; Llama-3.2-3B-Instruct -> Table 3; Llama-2-7b-chat-hf -> Table 4.
# Pass one model name as the first argument to run a single model.
# Run from the repository root after `python setup_data.py --eval_logs`.

## Example SLURM directives (adjust for your cluster; ignored when run with bash)
#SBATCH --job-name=tofu_all_methods
#SBATCH --output=logs/%x-%j.log
#SBATCH --error=logs/%x-%j.log
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --mem=140G
#SBATCH --cpus-per-task=4

trainers_experiments=(
    "GradAscent unlearn/tofu/default.yaml"
    "GradDiff   unlearn/tofu/default.yaml"
    "WGA        unlearn/tofu/default.yaml"
    "NPO        unlearn/tofu/default.yaml"
    "SimNPO     unlearn/tofu/default.yaml"
    "DPO        unlearn/tofu/idk.yaml"
    "RMU        unlearn/tofu/default.yaml"
    "OPD        unlearn/tofu/default.yaml"
    "UNDIAL     unlearn/tofu/default.yaml"
    "DUET       unlearn/tofu/default.yaml"
    "SDFT       unlearn/tofu/default.yaml"
    "MARU       unlearn/tofu/default.yaml"
)

splits=(
    "forget01 holdout01 retain99"
    "forget05 holdout05 retain95"
    "forget10 holdout10 retain90"
)

if [ -n "$1" ]; then
    models=("$1")
else
    models=(
        "Llama-3.2-1B-Instruct"
        "Llama-3.2-3B-Instruct"
        "Llama-2-7b-chat-hf"
    )
fi

for model in "${models[@]}"; do
    model_path=open-unlearning/tofu_${model}_full

    for split in "${splits[@]}"; do
        forget_split=$(echo $split | cut -d' ' -f1)
        holdout_split=$(echo $split | cut -d' ' -f2)
        retain_split=$(echo $split | cut -d' ' -f3)
        retain_logs_path=saves/eval/tofu_${model}_${retain_split}/TOFU_EVAL.json

        for trainer_experiment in "${trainers_experiments[@]}"; do
            trainer=$(echo $trainer_experiment | awk '{print $1}')
            experiment=$(echo $trainer_experiment | awk '{print $2}')
            task_name="tofu_${model}_${forget_split}_${trainer}"

            echo "=== Training: ${trainer} | ${forget_split} ==="

            extra_args=""
            if [ "$trainer" = "SDFT" ]; then
                extra_args="model.tokenizer_args.pretrained_model_name_or_path=open-unlearning/tofu_${model}_${retain_split}"
            elif [ "$trainer" = "OPD" ]; then
                extra_args="trainer.method_args.retain_model_path=open-unlearning/tofu_${model}_${retain_split}"
            fi

            python src/train.py \
                --config-name=unlearn.yaml \
                experiment=${experiment} \
                trainer=${trainer} \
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
                $extra_args

            echo "=== Done: ${trainer} | ${forget_split} ==="
        done
    done
done
