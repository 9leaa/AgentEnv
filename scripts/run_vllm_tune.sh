#!/usr/bin/env bash
# vLLM generation-config tuning: D2 timing config (6 steps, 16x4 rollouts, gpu_mem 0.35, eager, max_num_seqs=16)
# + D3 fast-poll sampler (real timing_s/gen), then only the overrides passed on the command line change.
# Usage: bash scripts/run_vllm_tune.sh TAG SEED [extra hydra overrides...]
#   e.g. bash scripts/run_vllm_tune.sh A_seqs64 42 actor_rollout_ref.rollout.max_num_seqs=64
# Env: STEPS (default 6), GPU_MEM (default 0.35, -> ROLLOUT_GPU_MEM_UTIL).
set -uo pipefail
TAG=${1:?tag}; SEED=${2:?seed}; shift 2
STEPS=${STEPS:-6}
ROOT=~/AgentEnv
OUT=$ROOT/artifacts/vllm_tune/${TAG}_s$SEED
mkdir -p $OUT
export PATH=$HOME/.local/bin:$PATH UV_PYTHON_PREFERENCE=only-managed
export HF_HOME=$ROOT/models/huggingface HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export AGENTENV_DATA_DIR=$ROOT/data/gsm8k
export DEVICE=gpu INFER_BACKEND=vllm VERL_USE_UV=1
export MODEL_PATH=Qwen/Qwen2.5-0.5B-Instruct
export NNODES=1 NGPUS_PER_NODE=1 ROLLOUT_TP=1
export TRAIN_BATCH_SIZE=16 PPO_MINI_BATCH_SIZE=16 ROLLOUT_N=4
export MAX_PROMPT_LENGTH=512 MAX_RESPONSE_LENGTH=512
export PPO_MAX_TOKEN_LEN_PER_GPU=2048 ROLLOUT_GPU_MEM_UTIL=${GPU_MEM:-0.35}
export TOTAL_EPOCHS=1 SAVE_FREQ=-1 TEST_FREQ=-1
export PROJECT_NAME=agentenv EXPERIMENT_NAME=grpo_vllm_tune_$TAG
export UV_PYTHON=3.12
RUN_ID=$(date -u +%Y%m%dT%H%M%SZ)-$$
LOG=$OUT/gpu-train-$RUN_ID.log
export STAMP_T0=$(date +%s.%N)
echo "RUNNING $RUN_ID $(date '+%F %T')" > $OUT/status
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > $OUT/gpu-apps-start-$RUN_ID.csv
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 1 > $OUT/nvsmi-$RUN_ID.csv &
SMI=$!
python3 $ROOT/scripts/prepare_verl.py --check
cd $ROOT/third_party/verl
CMD=(bash examples/grpo_trainer/run_qwen3_8b_fsdp.sh
  "data.train_files=['$AGENTENV_DATA_DIR/train.parquet']"
  "data.val_files=['$AGENTENV_DATA_DIR/test.parquet']"
  data.seed=$SEED actor_rollout_ref.rollout.seed=$SEED
  actor_rollout_ref.rollout.enforce_eager=True
  actor_rollout_ref.rollout.max_model_len=1024
  actor_rollout_ref.rollout.max_num_seqs=16
  'trainer.logger=[console]' trainer.val_before_train=False
  trainer.total_training_steps=$STEPS
  data.dataloader_num_workers=0
  trainer.v1.sampler.custom_sampler.path=$ROOT/scripts/fast_poll_sampler.py
  trainer.v1.sampler.custom_sampler.name=FastPollReplayBuffer
  +trainer.v1.sampler.sampler_kwargs.train_batch_size=16
  +trainer.v1.sampler.sampler_kwargs.poll_interval=0.05
  "trainer.default_local_dir=$ROOT/checkpoints/grpo_vllm_tune_$TAG"
  "$@")
printf '%q ' "${CMD[@]}" > $OUT/cmd-$RUN_ID.txt
"${CMD[@]}" --cfg job --resolve > $OUT/config-$RUN_ID.yaml 2>&1
STAMP_T0=$(date +%s.%N)
"${CMD[@]}" 2>&1 | tee "$LOG" | python3 -u $ROOT/scripts/stamp_lines.py > $OUT/stamps-$RUN_ID.tsv
RC=${PIPESTATUS[0]}
kill $SMI
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > $OUT/gpu-apps-end-$RUN_ID.csv
echo "EXIT $RC $RUN_ID $(date '+%F %T')" > $OUT/status
