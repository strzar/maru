#!/bin/bash
# Quick single-GPU run of all methods on TOFU forget10 with Llama-3.2-1B-Instruct.
# Run from the repository root after `python setup_data.py --eval_logs`.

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

model=Llama-3.2-1B-Instruct
forget_split=forget10
holdout_split=holdout10
retain_split=retain90
retain_logs_path=saves/eval/tofu_${model}_${retain_split}/TOFU_EVAL.json

for trainer_experiment in "${trainers_experiments[@]}"; do
    trainer=$(echo $trainer_experiment | awk '{print $1}')
    experiment=$(echo $trainer_experiment | awk '{print $2}')
    task_name="${trainer,,}_forget10"

    echo "=== Running ${trainer} ==="

    python src/train.py --config-name=unlearn.yaml \
        experiment=${experiment} \
        trainer=${trainer} \
        model=${model} \
        task_name=${task_name} \
        forget_split=${forget_split} \
        holdout_split=${holdout_split} \
        retain_split=${retain_split} \
        model.model_args.attn_implementation=sdpa \
        retain_logs_path=${retain_logs_path}
done
