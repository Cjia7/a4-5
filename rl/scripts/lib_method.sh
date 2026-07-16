#!/usr/bin/env bash
# Shared registry for PPO / GRPO training + eval.
# Sourced by train.sh / train_and_eval.sh / eval_all_checkpoints.sh
#
# method_key -> config|backend|run_name|output_dir|eval_root
# backend: llamafactory | custom_<name>
declare -gA METHOD_REGISTRY=(
  [ppo_full]="rl/configs/train_lora_ppo_full.yaml|custom_ppo|train_lora_ppo_full|rl/outputs/train_lora_ppo_full|rl/outputs/eval_lora_ppo_full"
  [ppo_v2]="rl/configs/train_lora_ppo_v2.yaml|custom_ppo|train_lora_ppo_v2|rl/outputs/train_lora_ppo_v2|rl/outputs/eval_lora_ppo_v2"
  [grpo]="rl/configs/train_lora_grpo_lf.yaml|llamafactory|train_lora_grpo_full|rl/outputs/train_lora_grpo_full|rl/outputs/eval_lora_grpo_full"
)

ALL_METHODS=(ppo_full ppo_v2 grpo)

resolve_method() {
  local method="$1"
  local entry="${METHOD_REGISTRY[$method]:-}"
  if [[ -z "${entry}" ]]; then
    echo "Unknown METHOD='${method}'. Valid: ${ALL_METHODS[*]}" >&2
    return 1
  fi
  IFS='|' read -r METHOD_CONFIG METHOD_BACKEND METHOD_RUN_NAME METHOD_OUTPUT_DIR METHOD_EVAL_ROOT <<< "${entry}"
}
