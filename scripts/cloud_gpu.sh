#!/usr/bin/env bash
# Linux cloud only. --dry-run prints commands without installing or training.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODE=${1:-help}
if [[ $# -gt 0 ]]; then shift; fi
DRY_RUN=0
if [[ ${1:-} == --dry-run ]]; then DRY_RUN=1; shift; fi
if [[ $# -gt 0 ]]; then echo "Unexpected arguments: $*" >&2; exit 2; fi
case "$MODE" in
    setup|probe|data|config|train) ;;
    *) echo "Usage: bash scripts/cloud_gpu.sh {setup|probe|data|config|train} [--dry-run]"; exit 2 ;;
esac

export AGENTENV_DATA_DIR=${AGENTENV_DATA_DIR:-$ROOT/data/gsm8k}
export HF_HOME=${HF_HOME:-$ROOT/models/huggingface}
export DEVICE=gpu INFER_BACKEND=vllm VERL_USE_UV=1
export MODEL_PATH=${MODEL_PATH:-Qwen/Qwen2.5-0.5B-Instruct}
export NNODES=1 NGPUS_PER_NODE=1 ROLLOUT_TP=1
export TRAIN_BATCH_SIZE=16 PPO_MINI_BATCH_SIZE=16 ROLLOUT_N=4
export MAX_PROMPT_LENGTH=512 MAX_RESPONSE_LENGTH=512
export PPO_MAX_TOKEN_LEN_PER_GPU=2048 ROLLOUT_GPU_MEM_UTIL=0.35
export TOTAL_EPOCHS=1 SAVE_FREQ=-1 TEST_FREQ=-1
export PROJECT_NAME=agentenv EXPERIMENT_NAME=grpo_cloud_smoke
export UV_PYTHON=3.12

UV=(uv run --frozen --all-packages --extra vllm --extra fsdp)
case "$MODE" in
    setup) CMD=(uv sync --frozen --all-packages --extra vllm --extra fsdp --python 3.12) ;;
    probe) CMD=("${UV[@]}" python "$ROOT/scripts/gpu_probe.py") ;;
    data) CMD=("${UV[@]}" python examples/data_preprocess/gsm8k.py --local_save_dir "$AGENTENV_DATA_DIR") ;;
    config|train)
        CMD=(bash examples/grpo_trainer/run_qwen3_8b_fsdp.sh
            "data.train_files=['$AGENTENV_DATA_DIR/train.parquet']"
            "data.val_files=['$AGENTENV_DATA_DIR/test.parquet']"
            data.seed=42 actor_rollout_ref.rollout.seed=42
            actor_rollout_ref.rollout.enforce_eager=True
            actor_rollout_ref.rollout.max_model_len=1024
            actor_rollout_ref.rollout.max_num_seqs=16
            'trainer.logger=[console]' trainer.val_before_train=False
            trainer.total_training_steps=2
            "trainer.default_local_dir=$ROOT/checkpoints/grpo_cloud_smoke")
        if [[ "$MODE" == config ]]; then CMD+=(--cfg job --resolve); fi
        ;;
esac
if [[ "$DRY_RUN" == 1 ]]; then
    printf 'Working directory: %s\nModel: %s\n' "$ROOT/third_party/verl" "$MODEL_PATH"
    printf '%q ' "${CMD[@]}"; printf '\n'
    exit 0
fi
if [[ $(uname -s) != Linux ]]; then echo "Run on the Linux cloud host" >&2; exit 1; fi
python3 "$ROOT/scripts/prepare_verl.py" --check
mkdir -p "$ROOT/artifacts" "$AGENTENV_DATA_DIR" "$HF_HOME"
cd "$ROOT/third_party/verl"
RUN_ID=$(date -u +%Y%m%dT%H%M%SZ)-$$
LOG="$ROOT/artifacts/gpu-$MODE-$RUN_ID.log"
"${CMD[@]}" 2>&1 | tee "$LOG"
if [[ "$MODE" == setup ]]; then
    uv pip freeze --python .venv/bin/python > "$ROOT/artifacts/gpu-packages-$RUN_ID.txt"
fi
