import asyncio
import logging
import os

from redis.exceptions import RedisError
from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop
from verl.tools.schemas import ToolResponse

from agentenv_tools import hang_dump
from agentenv_tools.opensandbox_code_tool import INFRA_TEXT
from agentenv_tools.stateful_code_tool import TRAJECTORY, Trajectory

LOGGER = logging.getLogger(__name__)

# 12-10: three end-to-end runs stalled with a verl agent loop that never finished while every tool call of the
# step was done (scheduler idle, GPU idle). AGENTENV_GENERATE_TIMEOUT (seconds, 0 = off) bounds each model
# turn: on expiry the stacks are dumped (agentenv_tools/hang_dump.py), the turn is cancelled and the
# trajectory ends as an infra failure, which grpo_valid_only leaves out of training.
GENERATE_TIMEOUT = float(os.getenv("AGENTENV_GENERATE_TIMEOUT", "0"))
# AGENTENV_TOOL_TIMEOUT (seconds, 0 = off) does the same for one tool call, waiting for the trajectory's lock
# included. Run B-s43 stalled 35 min in StatefulAgentLoop._call_tool although the scheduler client gives up
# after its own timeout (300 s in these runs).
TOOL_TIMEOUT = float(os.getenv("AGENTENV_TOOL_TIMEOUT", "0"))
CLOSE_TIMEOUT = 30.0


class StatefulAgentLoop(ToolAgentLoop):
    async def run(self, sampling_params, **kwargs):
        trajectory = Trajectory()
        token = TRAJECTORY.set(trajectory)
        try:
            output = await super().run(sampling_params, **kwargs)
            output.extra_fields["agentenv_sched_recovery"] = trajectory.recovery or None
            output.extra_fields["agentenv_sched_failed"] = trajectory.failed
            return output
        finally:
            try:
                if trajectory.close:
                    await asyncio.wait_for(trajectory.close(trajectory.traj_id), CLOSE_TIMEOUT)
            except (RedisError, TimeoutError):
                LOGGER.exception("Could not request cleanup for %s", trajectory.traj_id)
            finally:
                TRAJECTORY.reset(token)

    async def _handle_generating_state(self, agent_data, sampling_params, *args, **kwargs):
        if GENERATE_TIMEOUT <= 0:
            return await super()._handle_generating_state(agent_data, sampling_params, *args, **kwargs)
        hang_dump.note_loop()
        turn = asyncio.ensure_future(super()._handle_generating_state(agent_data, sampling_params, *args, **kwargs))
        done, _ = await asyncio.wait({turn}, timeout=GENERATE_TIMEOUT)
        if done:
            return turn.result()
        LOGGER.warning("Generation for %s gave no answer in %.0f s; ending it as an infra failure",
                       agent_data.request_id, GENERATE_TIMEOUT)
        try:
            hang_dump.dump(reason=f"generate timeout {agent_data.request_id}")  # stacks while it still waits
        except Exception:
            LOGGER.exception("Could not dump stacks")
        turn.cancel()
        try:
            await asyncio.wait_for(turn, 10)
        except (asyncio.CancelledError, TimeoutError, Exception):
            pass
        self._end_as_infra_failure(agent_data, "generate_timeout")
        return AgentState.TERMINATED

    def _end_as_infra_failure(self, agent_data, reason):
        TRAJECTORY.get().failed = True
        agent_data.extra_fields.setdefault("agentenv_tool_calls", []).append(
            {"status": "infra_error", "scheduler_status": reason})
        if not agent_data.response_mask:  # no response yet: one masked EOS keeps the output well formed
            agent_data.prompt_ids = list(agent_data.prompt_ids) + [self.tokenizer.eos_token_id]
            agent_data.response_mask = [0]
            agent_data.response_logprobs = [0.0]  # rollout logprobs are on (calculate_log_probs) in these runs

    async def _call_tool(self, tool_call, tools_kwargs, agent_data):
        if TOOL_TIMEOUT <= 0:
            return await self._call_tool_locked(tool_call, tools_kwargs, agent_data)
        hang_dump.note_loop()
        call = asyncio.ensure_future(self._call_tool_locked(tool_call, tools_kwargs, agent_data))
        done, _ = await asyncio.wait({call}, timeout=TOOL_TIMEOUT)
        if done:
            return call.result()
        LOGGER.warning("Tool call for %s gave no answer in %.0f s; ending it as an infra failure",
                       agent_data.request_id, TOOL_TIMEOUT)
        try:
            hang_dump.dump(reason=f"tool timeout {agent_data.request_id}")
        except Exception:
            LOGGER.exception("Could not dump stacks")
        call.cancel()
        try:
            await asyncio.wait_for(call, 10)
        except (asyncio.CancelledError, TimeoutError, Exception):
            pass
        TRAJECTORY.get().failed = True
        record = {"status": "infra_error", "scheduler_status": "tool_timeout"}
        agent_data.extra_fields.setdefault("agentenv_tool_calls", []).append(record)
        return ToolResponse(text=INFRA_TEXT), 0.0, record

    async def _call_tool_locked(self, tool_call, tools_kwargs, agent_data):
        async with TRAJECTORY.get().lock:
            return await super()._call_tool(tool_call, tools_kwargs, agent_data)

    async def _handle_processing_tools_state(self, agent_data):
        state = await super()._handle_processing_tools_state(agent_data)
        return AgentState.TERMINATED if TRAJECTORY.get().failed else state
