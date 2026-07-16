#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

DEFAULT_PYTHON="/opt/conda/envs/cjqsft/bin/python"
if [[ -x "${DEFAULT_PYTHON}" ]]; then
  PYTHON_BIN="${PYTHON_BIN:-${DEFAULT_PYTHON}}"
else
  PYTHON_BIN="${PYTHON_BIN:-python3}"
fi

cd "${PROJECT_ROOT}"

echo "==> Step 1: Prepare RL prompts from MBPP train/validation"
"${PYTHON_BIN}" rl/scripts/prepare_rl_data.py

echo "==> Step 2: Verify reward on reference solutions"
"${PYTHON_BIN}" rl/scripts/test_reward.py --limit 10

echo "==> Step 3: Start reward server"
bash rl/scripts/start_reward_server.sh

echo "==> Step 4: PPO training (requires GPU)"
echo "Run manually when ready:"
echo "  GPU_ID=0 bash rl/scripts/train_rl.sh"
echo
echo "==> Step 5: MBPP evaluation after training"
echo "  GPU_ID=0 bash rl/scripts/eval.sh"
