#!/usr/bin/env bash
# D27 highlight-② 30-step climbing-window probe (and expandable multi-seed queue) on divisor_count.
#
# Design after reflection & calibrated simulation:
#   - Task: divisor_count (true skill climbs from ~19% to ~97%; we evaluate at steps 0/15/30 in the
#     steep climbing window before ceiling saturation; ~18-20 min per run on 4090).
#   - Reward: rewards/divisor_process.py (1.0 strict correct / 0.5 clean code execution / 0.0 error or crash).
#   - Faults: 35% unrecoverable fault on first create (AGENTENV_UNRECOVERABLE=1).
#   - Group shape: 8 prompts x 8 rollouts = 64/step (cuts P(valid < 2) at f=0.35 from 12.6% to 0.36%).
#   - Denominator alignment: grpo_mask_only_zero_loss_mask=true so mask_only and exclude_min_k differ
#     ONLY in whether invalid trajectories pollute group mean/std.
#
# Usage on 406:
#   bash scripts/run_d27_divisor_probe.sh --smoke               # 2-step smoke check (~2 min)
#   bash scripts/run_d27_divisor_probe.sh                       # default: seed 42 paired probe (~40 min)
#   SEEDS="42 43 44 45 46" bash scripts/run_d27_divisor_probe.sh # expand to 5 seeds (skips completed runs)
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out="$root/artifacts/d24/d27-divisor-probe"
py="$root/third_party/verl/.venv/bin/python"
mkdir -p "$out"
exec 9>"$out/lock"
flock -n 9

SMOKE=0
if [ "${1:-}" = "--smoke" ]; then
    SMOKE=1
fi

PROCESS_REWARD=${AGENTENV_PROCESS_REWARD:-0.5}
FAULT_RATE=${AGENTENV_FAULT_RATE:-0.35}
FAULT_PCT=$("$py" -c "print(int(round(float('$FAULT_RATE') * 100)))")
POLICIES=${POLICIES:-"mask_only exclude_min_k"}
SEEDS=${SEEDS:-"42"}
STEPS=${STEPS:-30}
TEST_FREQ=${TEST_FREQ:-15}
VAL_BEFORE=true

if [ "$SMOKE" -eq 1 ]; then
    SEEDS="42"
    STEPS=2
    TEST_FREQ=-1
    VAL_BEFORE=false
fi

tag=preflight
trap 'printf "FAILED %s line=%s\n" "$tag" "$LINENO" > "$out/STATUS"' ERR
status() { printf '%s\n' "$*" > "$out/STATUS"; echo "$(date +%F' '%T) $*" >> "$out/progress.log"; }
clean() { bash scripts/d13/cleanup.sh ssd > /dev/null 2>&1 || true; }

train="$root/artifacts/d24/difficulty-calibration/divisor_count_train.parquet"
val="$root/artifacts/d24/difficulty-calibration/divisor_count_test.parquet"
model="$root/models/Qwen3-1.7B-70d244cc"
test -s "$train" && test -s "$val"
test -s "$model/model-00001-of-00002.safetensors"

plan_file="$out/plan.tsv"
if [ "$SMOKE" -eq 1 ]; then
    plan_file="$out/smoke_plan.tsv"
fi
: > "$plan_file"
for s in $SEEDS; do
    if [ $((s % 2)) -eq 0 ]; then
        for p in $POLICIES; do printf '%s\t%s\n' "$p" "$s" >> "$plan_file"; done
    else
        rev_policies=$(printf '%s\n' $POLICIES | tac)
        for p in $rev_policies; do printf '%s\t%s\n' "$p" "$s" >> "$plan_file"; done
    fi
done

resolve_anchor_ckpt() {
    local s=$1
    echo "$root/checkpoints/grpo_d3_d27-div8x8-anchor-s${s}/global_step_0"
}

while IFS=$'\t' read -r policy seed; do
    prefix="d27-div8x8"
    if [ "$SMOKE" -eq 1 ]; then prefix="d27-div8x8-smoke"; fi
    tag="${prefix}-${policy}-u${FAULT_PCT}-p${PROCESS_REWARD}-s${seed}"
    run="$root/artifacts/d3/$tag"
    [ -s "$out/$tag.audit.json" ] && continue

    if ! grep -q '^EXIT 0 ' "$run/status" 2>/dev/null; then
        [ -d "$run" ] && mv "$run" "$run.failed-$(date +%s)"
        ckpt=$(resolve_anchor_ckpt "$seed")
        init=(trainer.resume_mode=resume_path "trainer.resume_from_path=$ckpt"
              trainer.del_local_ckpt_after_load=false 'actor_rollout_ref.actor.checkpoint.load_contents=[model]')
        extra=()
        if [ ! -s "$ckpt/actor/model_world_size_1_rank_0.pt" ]; then
            init=(trainer.resume_mode=disable)
            extra=(++trainer.agentenv_save_step_zero=true
                   "trainer.default_local_dir=$root/checkpoints/grpo_d3_d27-div8x8-anchor-s${seed}")
        fi

        status "WAITING_GPU $tag"
        until processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [ -z "$processes" ]; do
            sleep 20
        done
        clean
        status "RUNNING $tag"

        AGENTENV_UNRECOVERABLE=1 AGENTENV_FAULT_FIRST_CREATE_ONLY=1 AGENTENV_TOOL_VARIANT=direct \
        AGENTENV_SAMPLER=FastPollProbeReplayBuffer AGENTENV_PROCESS_REWARD="$PROCESS_REWARD" \
        bash scripts/run_d24_policy.sh "$tag" "$STEPS" "$policy" "$FAULT_RATE" "$seed" "$train" \
            "actor_rollout_ref.model.path=$model" \
            ++data.apply_chat_template_kwargs.enable_thinking=false \
            data.train_batch_size=8 actor_rollout_ref.actor.ppo_mini_batch_size=8 actor_rollout_ref.rollout.n=8 \
            ++algorithm.grpo_mask_only_zero_loss_mask=true \
            "++ray_kwargs.ray_init.runtime_env.env_vars.AGENTENV_PROCESS_REWARD=\"$PROCESS_REWARD\"" \
            actor_rollout_ref.model.lora_rank=16 actor_rollout_ref.model.lora_alpha=32 \
            'actor_rollout_ref.model.target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]' \
            actor_rollout_ref.actor.optim.lr=1e-5 actor_rollout_ref.actor.use_kl_loss=false \
            actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 actor_rollout_ref.actor.fsdp_config.param_offload=true \
            actor_rollout_ref.rollout.load_format=safetensors actor_rollout_ref.rollout.layered_summon=false \
            actor_rollout_ref.rollout.multi_turn.format=hermes \
            ++actor_rollout_ref.actor.checkpoint.save_lora_only=true trainer.save_freq=-1 \
            "trainer.val_before_train=$VAL_BEFORE" "trainer.test_freq=$TEST_FREQ" trainer.total_epochs=1 \
            "data.val_files=['$val']" data.val_max_samples=-1 data.val_batch_size=8 \
            "trainer.validation_data_dir=$run/validation" \
            actor_rollout_ref.rollout.val_kwargs.n=4 actor_rollout_ref.rollout.val_kwargs.do_sample=true \
            actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
            "reward.custom_reward_function.path=$root/rewards/divisor_process.py" \
            "${init[@]}" "${extra[@]}" \
            > "$out/$tag.log" 2>&1 || true
        clean
    fi

    status "AUDITING $tag"
    "$py" scripts/audit_d25_layer.py "$run" direct "$STEPS" "$FAULT_PCT" "$out/$tag.log" > "$out/$tag.audit.json.tmp"
    mv "$out/$tag.audit.json.tmp" "$out/$tag.audit.json"
done < "$plan_file"

if [ "$SMOKE" -eq 0 ]; then
    PYTHONPATH="$root" "$py" scripts/summarize_d27_divisor_probe.py --root "$root" --out "$out/summary.json"
fi
status "DONE"
