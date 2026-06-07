#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONDA_ENV="${CONDA_ENV:-dac}"
CAT_CHECKPOINT="${CAT_CHECKPOINT:-/data1/models/arc_audio_tokenizer/cat_base_continue_s2/latest}"

TRAIN_INPUT="${TRAIN_INPUT:-/home/chenmingzhen/Indonesia_metadata/gigaspeech2_train_cat.tsv}"
VAL_INPUT="${VAL_INPUT:-/home/chenmingzhen/Indonesia_metadata/gigaspeech2_dev_cat.tsv}"

TRAIN_OUTPUT_DIR="${TRAIN_OUTPUT_DIR:-/home/chenmingzhen/Indonesia_metadata/cat_asr_pretok/train}"
VAL_OUTPUT_DIR="${VAL_OUTPUT_DIR:-/home/chenmingzhen/Indonesia_metadata/cat_asr_pretok/dev}"

TRAIN_OUTPUT_MANIFEST="${TRAIN_OUTPUT_MANIFEST:-/home/chenmingzhen/Indonesia_metadata/gigaspeech2_train_cat_asr_pretok.tsv}"
VAL_OUTPUT_MANIFEST="${VAL_OUTPUT_MANIFEST:-/home/chenmingzhen/Indonesia_metadata/gigaspeech2_dev_cat_asr_pretok.tsv}"

GPU_IDS="${GPU_IDS:-${CUDA_VISIBLE_DEVICES:-0}}"
BATCH_SIZE="${BATCH_SIZE:-8}"
NUM_LOADER_WORKERS="${NUM_LOADER_WORKERS:-2}"
NUM_SAVER_WORKERS="${NUM_SAVER_WORKERS:-1}"
IFS=',' read -r -a GPU_ARRAY <<< "${GPU_IDS}"
NUM_GPUS="${#GPU_ARRAY[@]}"

run_split() {
  local split_name="$1"
  local input_manifest="$2"
  local output_manifest="$3"
  local output_dir="$4"

  mkdir -p "${output_dir}"

  echo "[${split_name}] launching ${NUM_GPUS} workers on GPUs: ${GPU_IDS}"
  echo "[${split_name}] per-GPU batch size: ${BATCH_SIZE}"
  echo "[${split_name}] per-GPU loader workers: ${NUM_LOADER_WORKERS}"
  echo "[${split_name}] per-GPU saver workers: ${NUM_SAVER_WORKERS}"

  local pids=()
  local rank
  for rank in "${!GPU_ARRAY[@]}"; do
    local gpu_id="${GPU_ARRAY[$rank]}"
    CUDA_VISIBLE_DEVICES="${gpu_id}" \
    RANK="${rank}" \
    LOCAL_RANK=0 \
    WORLD_SIZE="${NUM_GPUS}" \
    conda run --live-stream -n "${CONDA_ENV}" python -u "${REPO_ROOT}/scripts/pretokenize_cat_asr.py" \
      --input_manifest "${input_manifest}" \
      --output_manifest "${output_manifest}" \
      --output_dir "${output_dir}" \
      --cat_checkpoint "${CAT_CHECKPOINT}" \
      --device cuda \
      --chunk_duration 30.0 \
      --batch_size "${BATCH_SIZE}" \
      --num_loader_workers "${NUM_LOADER_WORKERS}" \
      --num_saver_workers "${NUM_SAVER_WORKERS}" \
      --skip_existing &
    pids+=($!)
  done

  local pid
  for pid in "${pids[@]}"; do
    wait "${pid}"
  done

  conda run --live-stream -n "${CONDA_ENV}" env WORLD_SIZE="${NUM_GPUS}" python -u "${REPO_ROOT}/scripts/pretokenize_cat_asr.py" \
    --output_manifest "${output_manifest}" \
    --output_dir "${output_dir}" \
    --input_manifest "${input_manifest}" \
    --cat_checkpoint "${CAT_CHECKPOINT}" \
    --merge_only

  echo "[${split_name}] merged manifest -> ${output_manifest}"
}

run_split train "${TRAIN_INPUT}" "${TRAIN_OUTPUT_MANIFEST}" "${TRAIN_OUTPUT_DIR}"
run_split dev "${VAL_INPUT}" "${VAL_OUTPUT_MANIFEST}" "${VAL_OUTPUT_DIR}"

echo "Pretokenization finished."
echo "Train manifest: ${TRAIN_OUTPUT_MANIFEST}"
echo "Val manifest:   ${VAL_OUTPUT_MANIFEST}"
