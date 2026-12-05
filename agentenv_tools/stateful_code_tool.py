import asyncio
from contextvars import ContextVar
from dataclasses import dataclass, field
import os
from uuid import uuid4

from redis.asyncio import Redis
from verl.tools.base_tool import BaseTool
from verl.tools.schemas import ToolResponse

from agentenv_sched.client import Call, Client, now_ms
from agentenv_sched.keys import Keys
from agentenv_sched.ring import HashRing
from agentenv_sched.sessions import Sessions
from agentenv_tools.opensandbox_code_tool import BAD_ARGS_TEXT, INFRA_TEXT


@dataclass
class Trajectory:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    traj_id: str = ""
    next_turn: int = 1
    close: object = None
    recovery: str = ""
    failed: bool = False


TRAJECTORY = ContextVar("agentenv_sched_trajectory", default=None)


class StatefulCodeTool(BaseTool):
    def __init__(self, config, tool_schema):
        super().__init__(config, tool_schema)
        url = config.get("redis_url") or os.getenv("AGENTENV_SCHED_REDIS_URL", "redis://127.0.0.1:6390/0")
        keys = Keys(config.get("prefix") or os.getenv("AGENTENV_SCHED_PREFIX", "agentenv:sched"))
        self.redis = Redis.from_url(url, decode_responses=True)
        self.waiter = Redis.from_url(url, decode_responses=True, socket_timeout=None)
        self.client = Client(self.redis, self.waiter, keys, config.get("backlog_limit", 32))
        self.sessions = Sessions(self.redis, keys, HashRing([]))
        self.timeout = float(config.get("timeout", 120))

    async def create(self, instance_id=None, **kwargs):
        return instance_id or uuid4().hex, ToolResponse()

    async def release(self, instance_id, **kwargs):
        return None

    async def close_trajectory(self, traj_id):
        await self.sessions.transition(traj_id, "close")

    async def execute(self, instance_id, parameters, **kwargs):
        trajectory = TRAJECTORY.get()
        agent_data = kwargs.get("agent_data")
        if trajectory is None or agent_data is None:
            raise RuntimeError("use StatefulCodeTool with StatefulAgentLoop")
        code = parameters.get("code") if isinstance(parameters, dict) else None
        if not isinstance(code, str):
            return ToolResponse(text=BAD_ARGS_TEXT), 0.0, {"status": "bad_args"}
        if trajectory.failed:
            return ToolResponse(text=INFRA_TEXT), 0.0, {"status": "infra_error"}
        trajectory.traj_id = str(agent_data.request_id)
        trajectory.close = self.close_trajectory
        call = Call(trajectory.traj_id, trajectory.next_turn, code, now_ms() + int(self.timeout * 1000))
        result = await self.client.submit(call)
        status = result["status"]
        recovered = result.get("recovered")
        if recovered and trajectory.recovery != "divergent":
            trajectory.recovery = recovered
        trajectory.failed = status not in ("ok", "code_error") or recovered == "divergent"
        trajectory.next_turn += 1
        record = {**result, "status": "infra_error" if trajectory.failed else status, "scheduler_status": status}
        agent_data.extra_fields.setdefault("agentenv_tool_calls", []).append(record)
        output = result.get("stdout") or result.get("stderr") or str(result.get("error") or "")
        return ToolResponse(text=INFRA_TEXT if trajectory.failed else output), 0.0, record
