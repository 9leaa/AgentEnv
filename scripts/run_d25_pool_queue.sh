#!/usr/bin/env bash
# 2026-11-25 pool-only arm (PLAN group B) for the execution-layer comparison; requirement (2026-11-25 22:53 CST):
# schedule experiments autonomously. Same settings as run_d25_layer_queue.sh, runs after the rg calibration queue.
# Original header of the layer queue follows.
#
# direct OpenSandbox tool vs AgentEnv execution layer x create-fault 0% / 10% x seed 42-44 x 30 steps,
# policy exclude_min_k, R1 frozen train order, R1 Qwen3-1.7B+LoRA config, LoRA init from the R1 step-0 anchors,
# 0.05 s sampler for both arms, no accuracy evaluation. A 3-step smoke pair runs first and must pass the audit.
# Run in tmux agentenv-d25-pool:  bash scripts/run_d25_pool_queue.sh
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out="$root/artifacts/d24/d25-pool"
py="$root/third_party/verl/.venv/bin/python"
mkdir -p "$out"
exec 9>"$out/lock"
flock -n 9
tag=preflight
trap 'printf "FAILED %s line=%s\n" "$tag" "$LINENO" > "$out/STATUS"' ERR
status() { printf '%s\n' "$*" > "$out/STATUS"; echo "$(date +%F' '%T) $*" >> "$out/progress.log"; }
redis_del() { docker exec agentenv-redis redis-cli -p 6379 DEL "$1" > /dev/null; }
leftover() { DOCKER_HOST=unix:///run/user/$(id -u)/docker.sock docker ps -aq --filter label=owner=agentenv | wc -l; }

# seed -> R1 step-0 anchor (same LoRA init as the R1 matrix, see artifacts/d24/r1-formal/plan.tsv)
anchor() { awk -v s="$1" '$4==s{print $5; exit}' artifacts/d24/r1-formal/plan.tsv; }

# order counterbalanced inside each seed block; written once so a restart keeps it
if [ ! -s "$out/plan.tsv" ]; then
    cat > "$out/plan.tsv" <<'EOF2'
smoke	pool	10	42	3
formal	pool	0	42	30
formal	pool	10	42	30
formal	pool	10	43	30
formal	pool	0	43	30
formal	pool	0	44	30
formal	pool	10	44	30
EOF2
fi
status "WAITING_RG_CALIBRATION"
until grep -qE "^(DONE|FAILED)" "$root/artifacts/d24/d25-rg-calibration/STATUS" 2>/dev/null; do sleep 60; done

while IFS=$'\t' read -r stage variant rate seed steps; do
    tag="d25-pool-$stage-$variant-f$rate-s$seed"
    run="$root/artifacts/d3/$tag"
    if [ -s "$out/$tag.audit.json" ]; then continue; fi
    if ! grep -q '^EXIT 0 ' "$run/status" 2>/dev/null; then
        if [ -d "$run" ]; then mv "$run" "$run.failed-$(date +%s)"; fi
        status "WAITING_GPU $tag"
        until processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [ -z "$processes" ]; do
            sleep 20
        done
        [ "$(leftover)" = 0 ] || bash scripts/d13/cleanup.sh ssd > /dev/null
        status "RUNNING $tag"
        ckpt="$root/checkpoints/grpo_d3_$(anchor "$seed")/global_step_0"
        test -s "$ckpt/actor/model_world_size_1_rank_0.pt"
        fraction=$("$py" -c "print($rate/100)")
        AGENTENV_TOOL_VARIANT=$variant AGENTENV_SAMPLER=FastPollProbeReplayBuffer MAX_RESPONSE_LENGTH=1024 \
        bash scripts/run_d24_policy.sh "$tag" "$steps" exclude_min_k "$fraction" "$seed" \
            "$root/artifacts/d24/r1-formal/train.parquet" \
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
        bash scripts/d13/cleanup.sh ssd > "$out/$tag.cleanup.log" 2>&1 || true
        redis_del "agentenv:d24:$tag"
    fi
    status "AUDITING $tag"
    "$py" scripts/audit_d25_layer.py "$run" "$variant" "$steps" "$rate" "$out/$tag.log" > "$out/$tag.audit.json.tmp"
    mv "$out/$tag.audit.json.tmp" "$out/$tag.audit.json"
done < "$out/plan.tsv"
status "DONE"
