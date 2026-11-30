#!/usr/bin/env bash
# D27 highlight-② shaped-reward + G=8 paired experiment: mask_only vs exclude_min_k
#
# Motivation:
#   - Under pure binary {0, 1} rewards, mask_only is sign-preserving and never rewards wrong valid answers.
#   - Under standard RLVR three-tier Format+Accuracy rewards (1.0 / 0.3 / 0.0) + unrecoverable faults,
#     0.0_invalid trajectories pull down the group mean in mask_only, flipping wrong format-valid
#     answers (0.3) to POSITIVE advantage (reward hacking).
#   - Changing group shape from 16x4 to 8x8 keeps 64 rollouts/step while cutting P(valid < 2) from
#     ~8.4% to ~0.13% at 30% unrecoverable fault rate.
#   - Setting grpo_mask_only_zero_loss_mask=true aligns batch_num_tokens denominators between both arms.
#
# Usage (on 406, inside tmux):
#   bash scripts/run_d27_shaped_8x8_queue.sh --smoke          # 2-step smoke for both arms (seed 42)
#   bash scripts/run_d27_shaped_8x8_queue.sh                  # formal 3 seeds (42-44) x 60 steps (~12 GPU h)
#   SEEDS="42 43 44 45 46" bash scripts/run_d27_shaped_8x8_queue.sh
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out="$root/artifacts/d24/d27-shaped-8x8"
py="$root/third_party/verl/.venv/bin/python"
mkdir -p "$out"
exec 9>"$out/lock"
flock -n 9

SMOKE=0
if [ "${1:-}" = "--smoke" ]; then
    SMOKE=1
fi

FORMAT_REWARD=${AGENTENV_FORMAT_REWARD:-0.3}
SEEDS=${SEEDS:-"42 43 44"}
STEPS=60
TEST_FREQ=20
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

cap=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["prompt_limit"])' artifacts/d24/r1-formal/manifest.json)
val="$root/artifacts/d24/r1-adaptive/fixed_validation.parquet"
train="$root/artifacts/d24/r1-formal/train.parquet"
test -s "$val" && test -s "$train"

plan_file="$out/plan.tsv"
if [ "$SMOKE" -eq 1 ]; then
    plan_file="$out/smoke_plan.tsv"
    printf '%s\n' "mask_only 42" "exclude_min_k 42" > "$plan_file"
elif [ ! -s "$plan_file" ]; then
    : > "$plan_file"
    for s in $SEEDS; do
        if [ $((s % 2)) -eq 0 ]; then
            printf '%s\n' "mask_only $s" "exclude_min_k $s" >> "$plan_file"
        else
            printf '%s\n' "exclude_min_k $s" "mask_only $s" >> "$plan_file"
        fi
    done
fi

while read -r policy seed; do
    prefix="d27-shaped8x8"
    if [ "$SMOKE" -eq 1 ]; then prefix="d27-shaped8x8-smoke"; fi
    tag="${prefix}-${policy}-u30-f${FORMAT_REWARD}-s${seed}"
    run="$root/artifacts/d3/$tag"
    [ -s "$out/$tag.audit.json" ] && continue

    if ! grep -q '^EXIT 0 ' "$run/status" 2>/dev/null; then
        [ -d "$run" ] && mv "$run" "$run.failed-$(date +%s)"
        anchor=$(awk -v s="$seed" '$4==s{print $5; exit}' artifacts/d24/r1-formal/plan.tsv)
        ckpt="$root/checkpoints/grpo_d3_$anchor/global_step_0"
        test -s "$ckpt/actor/model_world_size_1_rank_0.pt"

        status "WAITING_GPU $tag"
        until processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [ -z "$processes" ]; do
            sleep 20
        done
        clean
        status "RUNNING $tag"

        AGENTENV_UNRECOVERABLE=1 AGENTENV_FAULT_FIRST_CREATE_ONLY=1 AGENTENV_TOOL_VARIANT=direct \
        AGENTENV_SAMPLER=FastPollProbeReplayBuffer MAX_RESPONSE_LENGTH=1024 \
        AGENTENV_FORMAT_REWARD="$FORMAT_REWARD" \
        bash scripts/run_d24_policy.sh "$tag" "$STEPS" "$policy" 0.30 "$seed" "$train" \
            "actor_rollout_ref.model.path=$root/models/Qwen3-1.7B-70d244cc" \
            ++data.apply_chat_template_kwargs.enable_thinking=false data.shuffle=false \
            data.train_batch_size=8 actor_rollout_ref.actor.ppo_mini_batch_size=8 actor_rollout_ref.rollout.n=8 \
            ++algorithm.grpo_mask_only_zero_loss_mask=true \
            "++ray_kwargs.ray_init.runtime_env.env_vars.AGENTENV_FORMAT_REWARD=\"$FORMAT_REWARD\"" \
            actor_rollout_ref.model.lora_rank=16 actor_rollout_ref.model.lora_alpha=32 \
            'actor_rollout_ref.model.target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]' \
            actor_rollout_ref.actor.optim.lr=1e-5 actor_rollout_ref.actor.use_kl_loss=false \
            actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 actor_rollout_ref.actor.fsdp_config.param_offload=true \
            actor_rollout_ref.rollout.load_format=safetensors actor_rollout_ref.rollout.layered_summon=false \
            actor_rollout_ref.rollout.multi_turn.format=hermes actor_rollout_ref.rollout.multi_turn.max_assistant_turns=6 \
            actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
            ++actor_rollout_ref.actor.checkpoint.save_lora_only=true trainer.save_freq=-1 \
            "trainer.val_before_train=$VAL_BEFORE" "trainer.test_freq=$TEST_FREQ" trainer.total_epochs=1 \
            "data.val_files=['$val']" data.val_max_samples=-1 data.val_batch_size=5 \
            "trainer.validation_data_dir=$run/validation" \
            actor_rollout_ref.rollout.val_kwargs.n=4 actor_rollout_ref.rollout.val_kwargs.do_sample=true \
            actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
            "data.max_prompt_length=$cap" "actor_rollout_ref.rollout.max_model_len=$((cap + 1024))" \
            "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$((cap + 1024))" \
            "reward.custom_reward_function.path=$root/rewards/r1_shaped.py" \
            trainer.resume_mode=resume_path "trainer.resume_from_path=$ckpt" \
            trainer.del_local_ckpt_after_load=false 'actor_rollout_ref.actor.checkpoint.load_contents=[model]' \
            > "$out/$tag.log" 2>&1 || true
        clean
    fi

    status "AUDITING $tag"
    "$py" scripts/audit_d25_layer.py "$run" direct "$STEPS" 30 "$out/$tag.log" > "$out/$tag.audit.json.tmp"
    mv "$out/$tag.audit.json.tmp" "$out/$tag.audit.json"
done < "$plan_file"

status "DONE"
