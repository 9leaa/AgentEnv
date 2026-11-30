#!/usr/bin/env bash
cd ~/AgentEnv
source .env.osb
export PYTHONPATH=$HOME/AgentEnv AGENTENV_TQ_PROBE_OUT=$HOME/AgentEnv/artifacts/d10/tq_probe.jsonl
bash scripts/run_d3.sh d10_osb_smoke 1 \
  actor_rollout_ref.rollout.multi_turn.enable=True \
  actor_rollout_ref.rollout.multi_turn.tool_config_path=$HOME/AgentEnv/configs/tools/opensandbox_code_tool.yaml \
  actor_rollout_ref.rollout.multi_turn.max_assistant_turns=3 \
  actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent \
  trainer.v1.sampler.custom_sampler.path=$HOME/AgentEnv/agentenv_tools/tq_probe_sampler.py \
  trainer.v1.sampler.custom_sampler.name=ToolCallProbeReplayBuffer
