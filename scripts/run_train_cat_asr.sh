#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Hardcoded defaults for direct execution.
# Environment variables with the same names still take precedence.
DEFAULT_CONDA_ENV="dac"
DEFAULT_CONFIG_PATH="${REPO_ROOT}/conf/asr/qwen3_1.7b_full.yml"
DEFAULT_GPU_IDS="0,1,2,3,4,5,6,7"
DEFAULT_WANDB_API_KEY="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"
DEFAULT_WANDB_PROJECT="cat-asr"
DEFAULT_WANDB_ENTITY="mizzle-uestc"
DEFAULT_WANDB_RUN_NAME="qwen3_1.7b_cat_asr"
DEFAULT_WANDB_NOTES=""

CONDA_ENV="${CONDA_ENV:-dac}"
CONFIG_PATH="${CONFIG_PATH:-${DEFAULT_CONFIG_PATH}}"
RESUME_FROM="${RESUME_FROM:-}"
GPU_IDS="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-${DEFAULT_GPU_IDS}}}"
WANDB_API_KEY="${WANDB_API_KEY:-${DEFAULT_WANDB_API_KEY}}"
WANDB_PROJECT="${WANDB_PROJECT:-${DEFAULT_WANDB_PROJECT}}"
WANDB_ENTITY="${WANDB_ENTITY:-${DEFAULT_WANDB_ENTITY}}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-${DEFAULT_WANDB_RUN_NAME}}"
WANDB_NOTES="${WANDB_NOTES:-${DEFAULT_WANDB_NOTES}}"

IFS=',' read -r -a GPU_ARRAY <<< "${GPU_IDS}"
NUM_GPUS="${#GPU_ARRAY[@]}"

CMD=(
  env
  CUDA_VISIBLE_DEVICES="${GPU_IDS}"
  WANDB_API_KEY="${WANDB_API_KEY}"
  WANDB_PROJECT="${WANDB_PROJECT}"
  WANDB_ENTITY="${WANDB_ENTITY}"
  WANDB_RUN_NAME="${WANDB_RUN_NAME}"
  WANDB_NOTES="${WANDB_NOTES}"
  conda run --live-stream -n "${CONDA_ENV}"
  accelerate launch
  --num_processes "${NUM_GPUS}"
  --multi_gpu
  --mixed_precision bf16
  --gpu_ids "${GPU_IDS}"
  "${REPO_ROOT}/scripts/train_cat_asr.py"
  --config "${CONFIG_PATH}"
)

if [[ -n "${RESUME_FROM}" ]]; then
  CMD+=(--resume_from "${RESUME_FROM}")
fi

echo "Launching CAT-ASR training on GPUs: ${GPU_IDS}"
echo "Number of GPUs: ${NUM_GPUS}"
echo "Hostname: $(hostname)"
echo "Config: ${CONFIG_PATH}"
if [[ -n "${WANDB_API_KEY}" ]]; then
  echo "wandb: enabled"
  echo "wandb project: ${WANDB_PROJECT}"
  if [[ -n "${WANDB_ENTITY}" ]]; then
    echo "wandb entity: ${WANDB_ENTITY}"
  fi
  if [[ -n "${WANDB_RUN_NAME}" ]]; then
    echo "wandb run name: ${WANDB_RUN_NAME}"
  fi
else
  echo "wandb: disabled (WANDB_API_KEY not set)"
fi
"${CMD[@]}"
