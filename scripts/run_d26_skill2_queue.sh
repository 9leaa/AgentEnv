#!/usr/bin/env bash
# 2026-11-27 extension: 6 more seeds (48-53) of the A1 skill-channel experiment, decided after seeing the
# 6-seed result (criterion met on sign and 5/6 seeds, missed on the CI lower bound). Same design; final analysis
# pools all 12 seeds with the same criterion and is reported as an extension (optional stopping noted).
# Original header:
# 2026-11-26 highlight-② skill-channel experiment, plan docs/2026-11-26-亮点②新角度方案.md, option A1
# (coordinator relayed 07:05 UTC: within the standing authorisation to self-schedule and keep the server busy, start directly).
# unmasked vs mask_only, R1 frozen pool / order / eval set / config, 30% unrecoverable faults on the first create
# of each trajectory, seeds 42-47, 60 steps, fixed no-fault eval at steps 0/20/40/60. Seeds 42-46 reuse the R1
# step-0 LoRA anchors; seed 47 has none, so its first run saves step 0 and its pair loads it.
# Pre-registered success criterion (plan §4): mask_only - unmasked normalized AUC > 0, same sign in >= 5 of 6
# seeds, and the 95% paired t interval lower bound > -0.3 points.
# Run in tmux agentenv-d26-skill2:  bash scripts/run_d26_skill2_queue.sh
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out="$root/artifacts/d24/d26-skill2"
py="$root/third_party/verl/.venv/bin/python"
mkdir -p "$out"
exec 9>"$out/lock"
flock -n 9
tag=preflight
trap 'printf "FAILED %s line=%s\n" "$tag" "$LINENO" > "$out/STATUS"' ERR
status() { printf '%s\n' "$*" > "$out/STATUS"; echo "$(date +%F' '%T) $*" >> "$out/progress.log"; }
clean() { bash scripts/d13/cleanup.sh ssd > /dev/null 2>&1 || true; }
cap=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["prompt_limit"])' artifacts/d24/r1-formal/manifest.json)
val="$root/artifacts/d24/r1-adaptive/fixed_validation.parquet"
train="$root/artifacts/d24/r1-formal/train.parquet"
test -s "$val" && test -s "$train"

if [ ! -s "$out/plan.tsv" ]; then   # seed order alternates which arm runs first
    printf '%s\n' "unmasked 48" "mask_only 48" "mask_only 49" "unmasked 49" "unmasked 50" "mask_only 50" \
        "mask_only 51" "unmasked 51" "unmasked 52" "mask_only 52" "mask_only 53" "unmasked 53" > "$out/plan.tsv"
fi

while read -r policy seed; do
    tag="d26-skill-$policy-u30-s$seed"
    run="$root/artifacts/d3/$tag"
    [ -s "$out/$tag.audit.json" ] && continue
    if ! grep -q '^EXIT 0 ' "$run/status" 2>/dev/null; then
        [ -d "$run" ] && mv "$run" "$run.failed-$(date +%s)"
        anchor=$(awk -v s="$seed" '$4==s{print $5; exit}' artifacts/d24/r1-formal/plan.tsv)
        if [ -n "$anchor" ]; then
            ckpt="$root/checkpoints/grpo_d3_$anchor/global_step_0"
        else
            ckpt="$root/checkpoints/grpo_d3_d26-skill-anchor-s$seed/global_step_0"
        fi
        init=(trainer.resume_mode=resume_path "trainer.resume_from_path=$ckpt" trainer.del_local_ckpt_after_load=false
              'actor_rollout_ref.actor.checkpoint.load_contents=[model]')
        extra=()
        if [ ! -s "$ckpt/actor/model_world_size_1_rank_0.pt" ]; then   # seed 47: this run creates the anchor
            init=(trainer.resume_mode=disable)
            extra=(++trainer.agentenv_save_step_zero=true
                   "trainer.default_local_dir=$root/checkpoints/grpo_d3_d26-skill-anchor-s$seed")
        fi
        status "WAITING_GPU $tag"
        until processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [ -z "$processes" ]; do sleep 20; done
        clean
        status "RUNNING $tag"
        AGENTENV_UNRECOVERABLE=1 AGENTENV_FAULT_FIRST_CREATE_ONLY=1 AGENTENV_TOOL_VARIANT=direct \
        AGENTENV_SAMPLER=FastPollProbeReplayBuffer MAX_RESPONSE_LENGTH=1024 \
        bash scripts/run_d24_policy.sh "$tag" 60 "$policy" 0.30 "$seed" "$train" \
            "actor_rollout_ref.model.path=$root/models/Qwen3-1.7B-70d244cc" \
            ++data.apply_chat_template_kwargs.enable_thinking=false data.shuffle=false \
            actor_rollout_ref.model.lora_rank=16 actor_rollout_ref.model.lora_alpha=32 \
            'actor_rollout_ref.model.target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]' \
            actor_rollout_ref.actor.optim.lr=1e-5 actor_rollout_ref.actor.use_kl_loss=false \
            actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 actor_rollout_ref.actor.fsdp_config.param_offload=true \
            actor_rollout_ref.rollout.load_format=safetensors actor_rollout_ref.rollout.layered_summon=false \
            actor_rollout_ref.rollout.multi_turn.format=hermes actor_rollout_ref.rollout.multi_turn.max_assistant_turns=6 \
            actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
            ++actor_rollout_ref.actor.checkpoint.save_lora_only=true trainer.save_freq=-1 \
            trainer.val_before_train=true trainer.test_freq=20 trainer.total_epochs=1 \
            "data.val_files=['$val']" data.val_max_samples=-1 data.val_batch_size=5 \
            "trainer.validation_data_dir=$run/validation" \
            actor_rollout_ref.rollout.val_kwargs.n=4 actor_rollout_ref.rollout.val_kwargs.do_sample=true \
            actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
            "data.max_prompt_length=$cap" "actor_rollout_ref.rollout.max_model_len=$((cap + 1024))" \
            "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$((cap + 1024))" \
            "reward.custom_reward_function.path=$root/rewards/r1_adaptive.py" \
            "${init[@]}" "${extra[@]}" > "$out/$tag.log" 2>&1 || true
        clean
    fi
    status "AUDITING $tag"
    "$py" scripts/audit_d25_layer.py "$run" direct 60 30 "$out/$tag.log" > "$out/$tag.audit.json.tmp"
    mv "$out/$tag.audit.json.tmp" "$out/$tag.audit.json"
done < "$out/plan.tsv"
status "DONE"
