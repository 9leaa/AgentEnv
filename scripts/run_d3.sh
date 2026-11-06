#!/usr/bin/env bash
# D3: D2 config + plan-A reward (rewards/gsm8k_lenient.py) + per-step rollout dumps.
# Usage: bash scripts/run_d3.sh TAG STEPS [extra hydra overrides...]
set -uo pipefail
TAG=${1:?tag}; STEPS=${2:?steps}; shift 2
ROOT=~/AgentEnv
OUT=$ROOT/artifacts/d3/$TAG
mkdir -p $OUT
export PATH=$HOME/.local/bin:$PATH UV_PYTHON_PREFERENCE=only-managed
export HF_HOME=$ROOT/models/huggingface HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export AGENTENV_DATA_DIR=$ROOT/data/gsm8k
export DEVICE=gpu INFER_BACKEND=vllm VERL_USE_UV=1
export MODEL_PATH=Qwen/Qwen2.5-0.5B-Instruct
export NNODES=1 NGPUS_PER_NODE=1 ROLLOUT_TP=1
export TRAIN_BATCH_SIZE=16 PPO_MINI_BATCH_SIZE=16 ROLLOUT_N=4
export MAX_PROMPT_LENGTH=512 MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-512}
export PPO_MAX_TOKEN_LEN_PER_GPU=2048 ROLLOUT_GPU_MEM_UTIL=0.35
export TOTAL_EPOCHS=1 SAVE_FREQ=-1 TEST_FREQ=-1
export PROJECT_NAME=agentenv EXPERIMENT_NAME=grpo_d3_$TAG
export UV_PYTHON=3.12
RUN_ID=$(date -u +%Y%m%dT%H%M%SZ)-$$
LOG=$OUT/gpu-train-$RUN_ID.log
echo "RUNNING $RUN_ID $(date '+%F %T')" > $OUT/status
nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv -l 1 > $OUT/nvsmi-$RUN_ID.csv &
SMI=$!
python3 $ROOT/scripts/prepare_verl.py --check
cd $ROOT/third_party/verl
CMD=(bash examples/grpo_trainer/run_qwen3_8b_fsdp.sh
  "data.train_files=['$AGENTENV_DATA_DIR/train.parquet']"
  "data.val_files=['$AGENTENV_DATA_DIR/test.parquet']"
  data.seed=42 actor_rollout_ref.rollout.seed=42
  actor_rollout_ref.rollout.enforce_eager=True
  actor_rollout_ref.rollout.max_model_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))
  actor_rollout_ref.rollout.max_num_seqs=16
  'trainer.logger=[console]' trainer.val_before_train=False
  trainer.total_training_steps=$STEPS
  data.dataloader_num_workers=0
  reward.custom_reward_function.path=$ROOT/rewards/gsm8k_lenient.py
  reward.custom_reward_function.name=compute_score
  trainer.rollout_data_dir=$OUT/rollouts
  "trainer.default_local_dir=$ROOT/checkpoints/grpo_d3_$TAG"
  "$@")
printf '%q ' "${CMD[@]}" > $OUT/cmd-$RUN_ID.txt
"${CMD[@]}" --cfg job --resolve > $OUT/config-$RUN_ID.yaml 2>&1
"${CMD[@]}" 2>&1 | tee "$LOG"
RC=${PIPESTATUS[0]}
kill $SMI
echo "EXIT $RC $RUN_ID $(date '+%F %T')" > $OUT/status
