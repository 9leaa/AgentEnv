#!/usr/bin/env bash
# 2026-11-25 overload pilot for the execution-layer comparison (requirement: schedule experiments autonomously; 2026-11-25 22:53 CST).
# Our own second OpenSandbox server on the rootless SSD docker (port 18092, separate sqlite store) with a small
# uvicorn connection cap stands in for an overloaded sandbox service; nobody else's services are touched.
#   1. no-GPU probe: 64 concurrent trajectories x 2 calls, direct / pool / layer, caps 8 and 4
#   2. pick the largest cap whose direct-arm infra rate is >= 20%; if none, stop and report
#   3. GPU pilot at that cap: direct / pool / layer, seed 42, 0% injected faults, 10 steps (audited like the 12 groups)
# Runs after the pool-only queue. Run in tmux agentenv-d25-overload:  bash scripts/run_d25_overload.sh
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out="$root/artifacts/d24/d25-overload"
py="$root/third_party/verl/.venv/bin/python"
mkdir -p "$out/probe"
exec 9>"$out/lock"
flock -n 9
tag=preflight
trap 'printf "FAILED %s line=%s\n" "$tag" "$LINENO" > "$out/STATUS"; stop_server' ERR
status() { printf '%s\n' "$*" > "$out/STATUS"; echo "$(date +%F' '%T) $*" >> "$out/progress.log"; }
DH=unix:///run/user/$(id -u)/docker.sock
leftover() { DOCKER_HOST=$DH docker ps -aq --filter label=owner=agentenv | wc -l; }
clean() { bash scripts/d13/cleanup.sh ssd > /dev/null 2>&1 || true; }

start_server() {   # $1 = connection cap
    sed -e 's/^port = 18091/port = 18092/' \
        -e 's#^path = "/data/agentenv-ssd/osb/opensandbox.db"#path = "/data/agentenv-ssd/osb/opensandbox-limited.db"#' \
        -e "s/^max_sandbox_timeout_seconds = 3600/max_sandbox_timeout_seconds = 3600\nlimit_concurrency = $1/" \
        configs/osb/server.rootless-ssd.toml > "$out/server-limited-$1.toml"
    grep -q "^limit_concurrency = $1$" "$out/server-limited-$1.toml"
    tmux new-session -d -s agentenv-osb-limited \
        "cd $root && source .env.osb && export DOCKER_HOST=$DH && .venv-osb/bin/opensandbox-server --config $out/server-limited-$1.toml 2>&1 | tee -a $out/server-limited.log"
    for _ in $(seq 1 60); do curl -s -m 2 127.0.0.1:18092/health | grep -q healthy && return 0; sleep 2; done
    return 1
}
stop_server() { tmux kill-session -t agentenv-osb-limited 2>/dev/null || true; sleep 3; }

status "WAITING_POOL_QUEUE"
until grep -qE "^(DONE|FAILED)" artifacts/d24/d25-pool/STATUS 2>/dev/null; do sleep 60; done
clean
set -a; source .env.osb; set +a
export PYTHONPATH="$root"

chosen=""
for cap in 8 4; do
    tag=probe-cap$cap
    status "PROBING cap=$cap"
    stop_server
    start_server "$cap"
    for variant in direct pool layer; do
        "$py" scripts/probe_d25_overload.py 127.0.0.1:18092 "$variant" 64 $((cap / 2)) \
            "$out/probe/cap$cap-$variant.json" >> "$out/probe.log" 2>&1
        clean
    done
    rate=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["infra_rate"])' "$out/probe/cap$cap-direct.json")
    if [ -z "$chosen" ] && "$py" -c "import sys; sys.exit(0 if $rate >= 0.2 else 1)"; then chosen=$cap; fi
done
stop_server
if [ -z "$chosen" ]; then status "DONE no cap reached 20% direct infra rate; GPU pilot skipped"; exit 0; fi
echo "$chosen" > "$out/chosen_cap"

start_server "$chosen"
for variant in direct pool layer; do
    tag="d25-overload-pilot-$variant-cap$chosen-s42"
    run="$root/artifacts/d3/$tag"
    if [ ! -s "$out/$tag.audit.json" ]; then
        status "WAITING_GPU $tag"
        until processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [ -z "$processes" ]; do sleep 20; done
        status "RUNNING $tag"
        ckpt="$root/checkpoints/grpo_d3_$(awk '$4==42{print $5; exit}' artifacts/d24/r1-formal/plan.tsv)/global_step_0"
        AGENTENV_OSB_DOMAIN=127.0.0.1:18092 AGENTENV_TOOL_VARIANT=$variant AGENTENV_LAYER_TOKENS=$((chosen / 2)) \
        AGENTENV_SAMPLER=FastPollProbeReplayBuffer MAX_RESPONSE_LENGTH=1024 \
        bash scripts/run_d24_policy.sh "$tag" 10 exclude_min_k 0 42 "$root/artifacts/d24/r1-formal/train.parquet" \
            "actor_rollout_ref.model.path=$root/models/Qwen3-1.7B-70d244cc" \
            ++data.apply_chat_template_kwargs.enable_thinking=false data.shuffle=false \
            actor_rollout_ref.model.lora_rank=16 actor_rollout_ref.model.lora_alpha=32 \
            'actor_rollout_ref.model.target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]' \
            actor_rollout_ref.actor.optim.lr=1e-5 actor_rollout_ref.actor.use_kl_loss=false \
            actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 actor_rollout_ref.actor.fsdp_config.param_offload=true \
            actor_rollout_ref.rollout.load_format=safetensors actor_rollout_ref.rollout.layered_summon=false \
            actor_rollout_ref.rollout.multi_turn.format=hermes actor_rollout_ref.rollout.multi_turn.max_assistant_turns=6 \
            actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
            trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=-1 trainer.total_epochs=1 \
            data.max_prompt_length=768 actor_rollout_ref.rollout.max_model_len=1792 \
            actor_rollout_ref.actor.ppo_max_token_len_per_gpu=1792 \
            "reward.custom_reward_function.path=$root/rewards/r1_adaptive.py" \
            trainer.resume_mode=resume_path "trainer.resume_from_path=$ckpt" trainer.del_local_ckpt_after_load=false \
            'actor_rollout_ref.actor.checkpoint.load_contents=[model]' > "$out/$tag.log" 2>&1 || true
        clean
        docker exec agentenv-redis redis-cli -p 6379 DEL "agentenv:d24:$tag" > /dev/null
        status "AUDITING $tag"
        "$py" scripts/audit_d25_layer.py "$run" "$variant" 10 0 "$out/$tag.log" > "$out/$tag.audit.json.tmp"
        mv "$out/$tag.audit.json.tmp" "$out/$tag.audit.json"
    fi
done
stop_server
clean
status "DONE cap=$chosen"
