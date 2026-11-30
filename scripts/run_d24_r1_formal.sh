#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export PYTHONPATH="$root"
out="$root/artifacts/d24/r1-formal"
py="$root/third_party/verl/.venv/bin/python"
mkdir -p "$out"
exec 9>"$out/lock"
flock -n 9
accepted=0
tag=preflight
trap 'printf "FAILED %s/13 %s line=%s\n" "$accepted" "$tag" "$LINENO" > "$out/STATUS"' ERR
status() { printf '%s\n' "$*" > "$out/STATUS"; }

status PREFLIGHT
"$py" scripts/audit_d24_r1_formal.py preflight
cap=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["prompt_limit"])' "$out/manifest.json")
val="$root/artifacts/d24/r1-adaptive/fixed_validation.parquet"
while IFS=$'\t' read -r tag policy rate seed anchor; do
    run="$root/artifacts/d3/$tag"
    if ! grep -q '^EXIT 0 ' "$run/status" 2>/dev/null; then
        init=()
        ckpt="$root/checkpoints/grpo_d3_$anchor/global_step_0"
        if [ "$anchor" = "$tag" ]; then
            ckpt="$root/checkpoints/grpo_d3_$tag-judge-error/global_step_0"
        fi
        if [ "$anchor" != "$tag" ] || [ -d "$ckpt" ]; then
            test -s "$ckpt/actor/model_world_size_1_rank_0.pt"
            init=(trainer.resume_mode=resume_path "trainer.resume_from_path=$ckpt"
                  trainer.del_local_ckpt_after_load=false 'actor_rollout_ref.actor.checkpoint.load_contents=[model]')
        fi
        status "WAITING_GPU $accepted/13 $tag"
        until processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [ -z "$processes" ]; do
            sleep 20
        done
        status "RUNNING $accepted/13 $tag"
        fraction=0
        if [ "$rate" = 20 ]; then fraction=0.20; fi
        MAX_RESPONSE_LENGTH=1024 bash scripts/run_d24_policy.sh "$tag" 60 "$policy" "$fraction" "$seed" "$out/train.parquet" \
            "actor_rollout_ref.model.path=$root/models/Qwen3-1.7B-70d244cc" \
            ++data.apply_chat_template_kwargs.enable_thinking=false data.shuffle=false \
            actor_rollout_ref.model.lora_rank=16 actor_rollout_ref.model.lora_alpha=32 \
            'actor_rollout_ref.model.target_modules=[q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj]' \
            actor_rollout_ref.actor.optim.lr=1e-5 actor_rollout_ref.actor.use_kl_loss=false \
            actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16 actor_rollout_ref.actor.fsdp_config.param_offload=true \
            actor_rollout_ref.rollout.load_format=safetensors actor_rollout_ref.rollout.layered_summon=false \
            actor_rollout_ref.rollout.multi_turn.format=hermes actor_rollout_ref.rollout.multi_turn.max_assistant_turns=6 \
            actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1 \
            ++actor_rollout_ref.actor.checkpoint.save_lora_only=true ++trainer.agentenv_save_step_zero=true \
            trainer.save_freq=20 trainer.test_freq=20 trainer.total_epochs=1 \
            "data.val_files=['$val']" data.val_max_samples=-1 data.val_batch_size=5 \
            actor_rollout_ref.rollout.val_kwargs.n=4 actor_rollout_ref.rollout.val_kwargs.do_sample=true \
            actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
            "data.max_prompt_length=$cap" "actor_rollout_ref.rollout.max_model_len=$((cap + 1024))" \
            "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$((cap + 1024))" \
            "reward.custom_reward_function.path=$root/rewards/r1_adaptive.py" \
            "${init[@]}" > "$out/$tag.log" 2>&1
    fi
    status "AUDITING $accepted/13 $tag"
    "$py" scripts/audit_d24_r1_formal.py accept "$tag"
    accepted=$((accepted + 1))
done < "$out/plan.tsv"
test "$accepted" -eq 13
status "SUMMARIZING 13/13"
"$py" scripts/audit_d24_r1_formal.py report
status "DONE 13/13"
