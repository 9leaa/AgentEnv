import logging

from redis.exceptions import RedisError
from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop

from agentenv_tools.stateful_code_tool import TRAJECTORY, Trajectory

LOGGER = logging.getLogger(__name__)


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
                    await trajectory.close(trajectory.traj_id)
            except RedisError:
                LOGGER.exception("Could not request cleanup for %s", trajectory.traj_id)
            finally:
                TRAJECTORY.reset(token)

    async def _call_tool(self, tool_call, tools_kwargs, agent_data):
        async with TRAJECTORY.get().lock:
            return await super()._call_tool(tool_call, tools_kwargs, agent_data)

    async def _handle_processing_tools_state(self, agent_data):
        state = await super()._handle_processing_tools_state(agent_data)
        return AgentState.TERMINATED if TRAJECTORY.get().failed else state
