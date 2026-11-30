#!/usr/bin/env bash
set -euo pipefail

tag=${1:?Run tag}
steps=${2:?Training steps}
policy=${3:?Failure policy}
rate=${4:?Fault rate}
seed=${5:?Seed}
eval_samples=${6:--1}
learning_rate=${7:-3e-6}
root=$(cd "$(dirname "$0")/.." && pwd)
data="$root/artifacts/d24/difficulty-calibration"
model="$root/models/Qwen3-1.7B-70d244cc"
test -s "$model/model-00001-of-00002.safetensors"
test -s "$model/model-00002-of-00002.safetensors"
test -s "$data/divisor_count_test.parquet"

bash "$root/scripts/run_d24_policy.sh" "$tag" "$steps" "$policy" "$rate" "$seed" "$data/divisor_count_train.parquet" \
    "actor_rollout_ref.model.path=$model" \
    ++data.apply_chat_template_kwargs.enable_thinking=false \
    actor_rollout_ref.model.lora_rank=16 actor_rollout_ref.model.lora_alpha=32 \
    'actor_rollout_ref.model.target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]' \
    "actor_rollout_ref.actor.optim.lr=$learning_rate" actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.rollout.load_format=safetensors actor_rollout_ref.rollout.layered_summon=false \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    ++actor_rollout_ref.actor.checkpoint.save_lora_only=true ++trainer.agentenv_save_step_zero=true \
    trainer.val_before_train=true trainer.save_freq=20 trainer.test_freq=20 \
    "trainer.validation_data_dir=$root/artifacts/d3/$tag/validation" \
    "data.val_files=['$data/divisor_count_test.parquet']" "data.val_max_samples=$eval_samples" data.val_batch_size=8 \
    actor_rollout_ref.rollout.val_kwargs.n=4 actor_rollout_ref.rollout.val_kwargs.do_sample=true \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 "${@:8}"
