#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export PYTHONPATH="$root"
out="$root/artifacts/d24/r1-formal"
py="$root/third_party/verl/.venv/bin/python"
exec 9>"$out/lock"
flock -n 9
tag=preflight
trap 'printf "FAILED %s line=%s\n" "$tag" "$LINENO" > "$out/UNMASKED_STATUS"' ERR
status() { printf '%s\n' "$*" > "$out/UNMASKED_STATUS"; }
grep -qx 'DONE 13/13' "$out/STATUS"
"$py" scripts/audit_d24_r1_formal.py preflight
cap=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["prompt_limit"])' "$out/manifest.json")
val="$root/artifacts/d24/r1-adaptive/fixed_validation.parquet"

train() {
    local steps=$1 seed=$2 ckpt
    shift 2
    if grep -q '^EXIT 0 ' "$root/artifacts/d3/$tag/status" 2>/dev/null; then return; fi
    ckpt="$root/checkpoints/grpo_d3_d24-r1-formal-mask_only-r20-s$seed/global_step_0"
    test -s "$ckpt/actor/model_world_size_1_rank_0.pt"
    status "WAITING_GPU $tag"
    until processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [ -z "$processes" ]; do sleep 20; done
    status "RUNNING $tag"
    MAX_RESPONSE_LENGTH=1024 bash scripts/run_d24_policy.sh "$tag" "$steps" unmasked 0.20 "$seed" "$out/train.parquet" \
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
        "data.max_prompt_length=$cap" "actor_rollout_ref.rollout.max_model_len=$((cap+1024))" \
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$((cap+1024))" \
        "reward.custom_reward_function.path=$root/rewards/r1_adaptive.py" \
        trainer.resume_mode=resume_path "trainer.resume_from_path=$ckpt" trainer.del_local_ckpt_after_load=false \
        'actor_rollout_ref.actor.checkpoint.load_contents=[model]' "$@" > "$out/$tag.log" 2>&1
}

tag=d24-r1-unmasked-smoke
train 2 42 ++algorithm.grpo_verify_reference=true trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=-1
status "AUDITING $tag"
"$py" scripts/audit_d24_r1_unmasked.py smoke "$tag"
for seed in 42 43 44 45 46; do
    tag=d24-r1-formal-unmasked-r20-s$seed
    train 60 "$seed"
    status "AUDITING $tag"
    "$py" scripts/audit_d24_r1_formal.py accept "$tag"
done
status "SUMMARIZING 5/5"
"$py" scripts/audit_d24_r1_unmasked.py report
status "DONE 5/5"
