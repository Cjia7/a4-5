#!/usr/bin/env bash
# Shared registry for full-pipeline DPO-family training + eval.
# Sourced by train_method_full.sh / eval_all_checkpoints_method_full.sh / run_all_methods_full.sh

# method_key -> config|run_name|output_dir|eval_root|dataset_samples
declare -gA METHOD_REGISTRY=(
  [dpo_full]="dpo/configs/train_full_dpo_with.yaml|train_full_dpo_full|dpo/outputs/train_full_dpo_full|dpo/outputs/eval_full_dpo_full|8924"
  [dpo_lora]="dpo/configs/train_lora_sigmoid.yaml|train_lora_dpo_full|dpo/outputs/train_lora_dpo_full|dpo/outputs/eval_lora_dpo_full|8924"
  [kto]="dpo/configs/train_lora_kto.yaml|train_lora_kto_full|dpo/outputs/train_lora_kto_full|dpo/outputs/eval_lora_kto_full|14901"
  [orpo]="dpo/configs/train_lora_orpo.yaml|train_lora_orpo_full|dpo/outputs/train_lora_orpo_full|dpo/outputs/eval_lora_orpo_full|8924"
)

ALL_METHODS=(dpo_full dpo_lora kto orpo)

resolve_method() {
  local method="$1"
  local entry="${METHOD_REGISTRY[$method]:-}"
  if [[ -z "${entry}" ]]; then
    echo "Unknown METHOD='${method}'. Valid: ${ALL_METHODS[*]}" >&2
    return 1
  fi
  IFS='|' read -r METHOD_CONFIG METHOD_RUN_NAME METHOD_OUTPUT_DIR METHOD_EVAL_ROOT METHOD_DATASET_SAMPLES <<< "${entry}"
}
