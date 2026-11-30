from hashlib import sha256

from agentenv_bench.faults import FaultConfig, FaultHooks, _CUR
from agentenv_tools.opensandbox_code_tool import OpenSandboxCodeTool


class D20FaultTool(OpenSandboxCodeTool):
    """Inject sandbox creation failures for a fraction of D20 trajectories."""

    def __init__(self, config, tool_schema):
        super().__init__(config, tool_schema)
        self.fault_rate = float(config.get("create_fail_rate", 0))
        self.hooks = FaultHooks(FaultConfig(create_fail_attempts=int(config.get("create_fail_attempts", 2))))

    async def execute(self, instance_id, parameters, **kwargs):
        agent_data = kwargs.get("agent_data")
        request_id = getattr(agent_data, "request_id", None) or instance_id
        bucket = int.from_bytes(sha256(str(request_id).encode()).digest()[:8], "big") / (1 << 64)
        kinds = ["create_fail"] if bucket < self.fault_rate else []
        state = {"kinds": kinds, "create_failed": 0, "slowed": False}
        token = _CUR.set(state)
        try:
            response, reward, record = await super().execute(instance_id, parameters, **kwargs)
        finally:
            _CUR.reset(token)
        if kinds:
            record["injected"] = kinds
            record["create_failed_attempts"] = state["create_failed"]
        return response, reward, record
