#!/usr/bin/env bash
# Four-sample validation smoke through the existing verl/Ray entry point.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source .env.osb
if [[ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]; then
    echo "GPU already in use" >&2
    exit 3
fi
tag="sched-s7-verl-$(date +%s)"
export AGENTENV_SCHED_PREFIX="agentenv:sched:$tag"
sched_dir=/data/agentenv-ssd/agentenv-sched
PYTHONPATH=.:$sched_dir/s1-python .venv-osb/bin/python -u scripts/run_sched_service.py \
    --backend 1=127.0.0.1:18091 --recover --execution-timeout 8 >"$sched_dir/$tag-service.log" 2>&1 &
service=$!
trap 'kill -TERM "$service" 2>/dev/null || true; wait "$service" || true' EXIT
echo "verl evaluation: $tag"
MAX_RESPONSE_LENGTH=384 bash scripts/run_d24_tool_eval.sh "$tag" 42 '' \
    "actor_rollout_ref.model.path=$PWD/models/Qwen3-1.7B-70d244cc" \
    "actor_rollout_ref.rollout.multi_turn.tool_config_path=$PWD/configs/tools/stateful_code_tool.yaml" \
    "actor_rollout_ref.rollout.agent.agent_loop_config_path=$PWD/configs/tools/stateful_agent_loop.yaml" \
    actor_rollout_ref.rollout.agent.default_agent_loop=agentenv_stateful \
    "++ray_kwargs.ray_init.runtime_env.env_vars.AGENTENV_SCHED_PREFIX=$AGENTENV_SCHED_PREFIX" \
    ++data.apply_chat_template_kwargs.enable_thinking=false \
    actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 \
    actor_rollout_ref.actor.fsdp_config.param_offload=true \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=128 \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    data.val_max_samples=4 data.val_batch_size=4 actor_rollout_ref.rollout.val_kwargs.n=1
