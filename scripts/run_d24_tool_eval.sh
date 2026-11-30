#!/usr/bin/env bash
set -euo pipefail

tag=${1:?Evaluation tag}
seed=${2:?Training seed}
checkpoint=${3:-}
shift "$(( $# < 3 ? $# : 3 ))"
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out="$root/artifacts/d3/$tag"
mkdir "$out"
set -a
source "$root/.env.osb"
set +a
export PYTHONPATH="$root" VERL_USE_EXTERNAL_MODULES=agentenv_adv.trainer

"$root/third_party/verl/.venv/bin/python" - "$root" "$out" <<'PY'
from pathlib import Path
import sys
import yaml

root, out = map(Path, sys.argv[1:])
tool_config = yaml.safe_load((root / "configs/tools/opensandbox_code_tool.yaml").read_text())
tool = tool_config["tools"][0]
tool["class_name"] = "agentenv_tools.d24_fault_loop.D24FaultTool"
tool["config"].update(domain="127.0.0.1:18091", log_dir=str(out / "tool_calls"), fault_seed=42,
                      create_fail_rate=0.0, infra_retries=1)
import os
if os.environ.get("AGENTENV_EVAL_NO_TOOLS", "0") == "1":  # 2026-11-25 calibration: no tool block in the prompt
    tool_config["tools"] = []
(out / "tool_config.yaml").write_text(yaml.safe_dump(tool_config, sort_keys=False))
(out / "agent_loop.yaml").write_text(yaml.safe_dump([
    {"name": "d24_tool_agent", "_target_": "agentenv_tools.d24_fault_loop.D24FaultLoop"}
]))
PY

resume=(trainer.resume_mode=disable)
if [ -n "$checkpoint" ]; then
    test -s "$checkpoint/actor/model_world_size_1_rank_0.pt"
    resume=(trainer.resume_mode=resume_path "trainer.resume_from_path=$checkpoint" trainer.del_local_ckpt_after_load=false)
fi

bash scripts/run_d3.sh "$tag" 60 \
    trainer.use_v1=true trainer.v1.trainer_mode=agentenv_sync trainer.val_only=true trainer.val_before_train=true \
    algorithm.adv_estimator=grpo_valid_only \
    "data.train_files=['$root/artifacts/d24/gsm8k_tool_modular_1024.parquet']" \
    "data.val_files=['$root/artifacts/d24/modular_eval_128.parquet']" data.val_max_samples=-1 data.val_batch_size=16 \
    "data.seed=$seed" "actor_rollout_ref.rollout.seed=$seed" "actor_rollout_ref.actor.data_loader_seed=$seed" \
    actor_rollout_ref.rollout.val_kwargs.do_sample=false \
    actor_rollout_ref.rollout.multi_turn.enable=True \
    "actor_rollout_ref.rollout.multi_turn.tool_config_path=$out/tool_config.yaml" \
    actor_rollout_ref.rollout.multi_turn.max_assistant_turns=3 \
    "actor_rollout_ref.rollout.agent.agent_loop_config_path=$out/agent_loop.yaml" \
    ++actor_rollout_ref.rollout.agent.agent_loop_manager_class=agentenv_tools.d24_fault_loop.D24AgentLoopManager \
    actor_rollout_ref.rollout.agent.default_agent_loop=d24_tool_agent \
    "trainer.validation_data_dir=$out/validation" \
    "trainer.v1.sampler.custom_sampler.path=$root/agentenv_tools/tq_probe_sampler.py" \
    trainer.v1.sampler.custom_sampler.name=ToolCallProbeReplayBuffer \
    "++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH=$root" \
    ++ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES=agentenv_adv.trainer \
    "++ray_kwargs.ray_init.runtime_env.env_vars.AGENTENV_TQ_PROBE_OUT=$out/tq_probe.jsonl" \
    '++ray_kwargs.ray_init.runtime_env.env_vars.AGENTENV_TQ_PROBE_ALL_ROWS="1"' \
    "${resume[@]}" "$@"

read -r marker exit_code _ < "$out/status"
test "$marker" = EXIT
exit "$exit_code"
