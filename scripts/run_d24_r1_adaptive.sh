#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export PYTHONPATH="$root"
out="$root/artifacts/d24/r1-adaptive"
py="$root/third_party/verl/.venv/bin/python"
exec 9>"$out/lock"
flock -n 9
stage=preflight
trap 'printf "FAILED %s line=%s\n" "$stage" "$LINENO" > "$out/STATUS"' ERR
status() { printf '%s\n' "$*" > "$out/STATUS"; }

cap=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["prompt_limit"])' "$out/manifest.json")
base_tag=d24-r1-adaptive-reference
train() {
    local name=$1 end=$2 val=$3
    shift 3
    local tag="$base_tag-$name"
    if grep -q '^EXIT 0 ' "artifacts/d3/$tag/status" 2>/dev/null; then return; fi
    status "WAITING_GPU $name"
    while :; do
        if processes=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) && [ -z "$processes" ]; then
            break
        fi
        sleep 20
    done
    status "RUNNING $name"
    MAX_RESPONSE_LENGTH=1024 bash scripts/run_d24_policy.sh "$tag" "$end" exclude_min_k 0 42 "$out/$name.parquet" \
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
        trainer.save_freq=20 trainer.test_freq=20 trainer.total_epochs=3 \
        "data.val_files=['$out/$val.parquet']" data.val_max_samples=-1 data.val_batch_size=5 \
        actor_rollout_ref.rollout.val_kwargs.n=4 actor_rollout_ref.rollout.val_kwargs.do_sample=true \
        actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
        "data.max_prompt_length=$cap" "actor_rollout_ref.rollout.max_model_len=$((cap + 1024))" \
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$((cap + 1024))" \
        "reward.custom_reward_function.path=$root/rewards/r1_adaptive.py" \
        "$@" > "$out/$name.log" 2>&1
}

stage=stage1
train stage1 60 validation
status "AUDITING stage1"
decision=$("$py" scripts/audit_d24_r1_adaptive.py stage1 "$base_tag-stage1")
if [ "$decision" = STOP_AT_60 ]; then
    status STOPPED_AT_60
    exit 0
fi
test "$decision" = CONTINUE
stage=stage2
saved="$root/checkpoints/grpo_d3_$base_tag-stage1/global_step_60"
resume="$out/resume/global_step_60"
mkdir -p "$resume"
test -s "$saved/actor/optim_world_size_1_rank_0.pt"
ln -sfn "$saved/actor" "$resume/actor"
# Resume model and optimizer at global step 60 with a new prompt stream.
train stage2 120 fixed_validation trainer.resume_mode=resume_path "trainer.resume_from_path=$resume" \
    trainer.del_local_ckpt_after_load=false trainer.val_before_train=false ++trainer.agentenv_save_step_zero=false
status "AUDITING stage2"
"$py" scripts/audit_d24_r1_adaptive.py stage2 "$base_tag-stage2"
status DONE_AT_120
