#!/usr/bin/env bash
# Launch SFT or DPO on one GPU (or on the Mac / CPU with the device fallbacks).
#
#   bash scripts/train.sh <run-config.yaml> [extra overrides...]
#
#   bash scripts/train.sh configs/sft/qwen3-8b-qlora-bactrian.yaml
#   bash scripts/train.sh configs/sft/qwen3-8b-qlora-bactrian.yaml --max_steps 50
#
# The task (SFT / DPO) is picked from the config path (configs/dpo/* -> DPO) or TASK=sft|dpo.
set -euo pipefail

CONFIG=${1:?usage: train.sh <config.yaml> [overrides...]}
shift

if [[ -z "${TASK:-}" ]]; then
  [[ "$CONFIG" == *"/dpo/"* ]] && TASK=dpo || TASK=sft
fi
echo ">>> task=$TASK config=$CONFIG"

if [[ -z "${WANDB_API_KEY:-}" && -z "${WANDB_MODE:-}" ]]; then
  export WANDB_MODE=offline   # still logs locally; sync later with `wandb sync`
fi
# Run inside the project's uv environment (no implicit re-sync: extras installed by `uv sync` are kept).
RUN=()
if command -v uv >/dev/null && [[ -f pyproject.toml ]]; then
  RUN=(uv run --no-sync)
fi

export HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER:-1}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

exec "${RUN[@]}" python -m "vietllm.train_${TASK}" --config "$CONFIG" "$@"
