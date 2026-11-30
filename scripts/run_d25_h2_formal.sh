#!/usr/bin/env bash
# 2026-11-26 highlight-② follow-up of the 10-step pilot (same design, 3 seeds x 30 steps; still outside the
# pre-fixed calibration rule, see docs/runs/2026-11-26-D25-新题校准结果.md). Pilot header follows.
# 2026-11-25 exploratory highlight-② pilot (requirement: schedule experiments autonomously and keep the server busy; 2026-11-25 22:53/23:53 CST).
# Outside the pre-fixed calibration rule: no generated type met it; ransom_note fails only the call-rate cap
# (p 0.86-0.88 > 0.80) and its no-tool accuracy (0.49-0.55) sits near the 50% chance level. With a_T 0.78-0.84,
# window.py puts f=0.5 (unrecoverable) in interval I: unmasked pushes away from the tool, mask_only/exclude_min_k
# toward it (single-step expected gradient, hypothesis for training). 4 arms x seed 42 x 10 steps:
# 0% reference, unmasked / mask_only / exclude_min_k at 50% first-create faults, unrecoverable, direct tool (SSD).
# Runs after the overload chain. Run in tmux agentenv-d25-h2pilot:  bash scripts/run_d25_h2_pilot.sh
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out="$root/artifacts/d24/d25-h2formal"
py="$root/third_party/verl/.venv/bin/python"
train="$root/artifacts/d24/d25-h2pilot/ransom_train.parquet"
mkdir -p "$out"
exec 9>"$out/lock"
flock -n 9
tag=preflight
trap 'printf "FAILED %s line=%s\n" "$tag" "$LINENO" > "$out/STATUS"' ERR
status() { printf '%s\n' "$*" > "$out/STATUS"; echo "$(date +%F' '%T) $*" >> "$out/progress.log"; }
clean() { bash scripts/d13/cleanup.sh ssd > /dev/null 2>&1 || true; }

test -s "$train"
for seed in 42 43 44; do
ckpt="$root/checkpoints/grpo_d3_$(awk -v s=$seed '$4==s{print $5; exit}' artifacts/d24/r1-formal/plan.tsv)/global_step_0"
order="unmasked:0 unmasked:50 mask_only:50 exclude_min_k:50"
[ $seed = 43 ] && order="exclude_min_k:50 mask_only:50 unmasked:50 unmasked:0"
[ $seed = 44 ] && order="mask_only:50 unmasked:0 exclude_min_k:50 unmasked:50"
for spec in $order; do
    policy=${spec%:*}; rate=${spec#*:}
    tag="d25-h2formal-$policy-f$rate-s$seed"
    run="$root/artifacts/d3/$tag"
    [ -s "$out/$tag.audit.json" ] && continue
    status "WAITING_GPU $tag"
    until processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [ -z "$processes" ]; do sleep 20; done
    clean
    status "RUNNING $tag"
    AGENTENV_UNRECOVERABLE=1 AGENTENV_FAULT_FIRST_CREATE_ONLY=1 AGENTENV_TOOL_VARIANT=direct \
    AGENTENV_SAMPLER=FastPollProbeReplayBuffer MAX_RESPONSE_LENGTH=1024 \
    bash scripts/run_d24_policy.sh "$tag" 30 "$policy" "$("$py" -c "print($rate/100)")" "$seed" "$train" \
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
            "reward.custom_reward_function.path=$root/rewards/d25_rg.py" \
            trainer.resume_mode=resume_path "trainer.resume_from_path=$ckpt" trainer.del_local_ckpt_after_load=false \
            'actor_rollout_ref.actor.checkpoint.load_contents=[model]' > "$out/$tag.log" 2>&1 || true
    clean
    status "AUDITING $tag"
    "$py" scripts/audit_d25_layer.py "$run" direct 30 "$rate" "$out/$tag.log" > "$out/$tag.audit.json.tmp"
    mv "$out/$tag.audit.json.tmp" "$out/$tag.audit.json"
done
done
status "DONE"
