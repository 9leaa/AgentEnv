from contextvars import ContextVar
from hashlib import sha256
import json

from tensordict.tensorclass import NonTensorData
from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopManagerTQ

from agentenv_bench.faults import FaultConfig, FaultHooks, _CUR
from agentenv_bench.tool_b import PoolCodeTool
from agentenv_layer.layer import LayerCodeTool
from agentenv_tools.opensandbox_code_tool import OpenSandboxCodeTool


_SESSION = ContextVar("agentenv_d24_fault_session", default=None)


def fault_bucket(seed, step, dataset_index, slot, prompt, call_number=None):
    parts = [seed, step, dataset_index, slot, prompt]
    if call_number is not None:
        parts.append(call_number)
    identity = json.dumps(parts, sort_keys=True, ensure_ascii=False)
    digest = sha256(identity.encode()).hexdigest()
    return digest, int(digest[:16], 16) / (1 << 64)


class D24AgentLoopManager(AgentLoopManagerTQ):
    def generate_sequences(self, prompts):
        validate = prompts["validate"] if "validate" in prompts else False
        prompts["d24_training"] = NonTensorData(not validate)
        return super().generate_sequences(prompts)


class D24FaultLoop(ToolAgentLoop):
    async def run(self, sampling_params, **kwargs):
        session = None
        if kwargs["d24_training"]:
            session = {
                "step": int(kwargs["global_steps"]),
                "index": int(kwargs["index"]),
                "slot": int(kwargs["session_id"]),
                "prompt": kwargs["raw_prompt"],
                "eligible": False,
                "injected": False,
                "create_opportunities": 0,
            }
        context = _SESSION.set(session)
        try:
            output = await super().run(sampling_params, **kwargs)
        finally:
            _SESSION.reset(context)
        if session is not None:
            tool = self.tools["run_python"]
            digest, bucket = fault_bucket(tool.fault_seed, session["step"], session["index"], session["slot"], session["prompt"])
            if tool.every_create:
                _, bucket = fault_bucket(
                    tool.fault_seed, session["step"], session["index"], session["slot"], session["prompt"], 1
                )
            prompt_key = sha256(json.dumps(session["prompt"], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            output.extra_fields["d24_fault_assignment"] = {
                "key": digest, "prompt_key": prompt_key, "targeted": bucket < tool.fault_rate,
                "eligible": session["eligible"], "injected": session["injected"],
            }
        return output

    async def _handle_processing_tools_state(self, agent_data):
        """Unrecoverable mode (training sessions only): once a tool call this turn ends in infra_error/backpressure,
        end the trajectory right after the error text, so the model never gets another turn. With no final
        <<<answer>>> after that point, the strict reward is 0."""
        calls = agent_data.extra_fields.get("agentenv_tool_calls", [])
        before = len(calls)
        state = await super()._handle_processing_tools_state(agent_data)
        tool = self.tools.get("run_python")
        if _SESSION.get() is None or not getattr(tool, "unrecoverable", False):
            return state
        new = agent_data.extra_fields.get("agentenv_tool_calls", [])[before:]
        if any(call["status"] in ("infra_error", "backpressure") for call in new):
            return AgentState.TERMINATED
        return state


class D24FaultTool(OpenSandboxCodeTool):
    def __init__(self, config, tool_schema):
        super().__init__(config, tool_schema)
        self.fault_seed = int(config["fault_seed"])
        self.fault_rate = float(config["create_fail_rate"])
        self.every_create = config.get("fault_per_create", False)
        # 2026-11-25: unrecoverable faults. Default off = the R1 behaviour (the model sees the error text and continues).
        self.unrecoverable = bool(config.get("unrecoverable", False))
        self.hooks = FaultHooks(FaultConfig(create_fail_attempts=2))

    async def execute(self, instance_id, parameters, **kwargs):
        session = _SESSION.get()
        inject = False
        assignment = None
        if session is not None and isinstance(parameters, dict) and isinstance(parameters.get("code"), str) and (
            self.every_create or not session["eligible"]
        ):
            session["eligible"] = True
            session["create_opportunities"] += 1
            call_number = session["create_opportunities"] if self.every_create else None
            digest, bucket = fault_bucket(
                self.fault_seed, session["step"], session["index"], session["slot"], session["prompt"], call_number
            )
            inject = bucket < self.fault_rate
            if self.every_create:
                assignment = {"key": digest, "ordinal": call_number, "targeted": inject}
        if not inject:
            response, reward, record = await super().execute(instance_id, parameters, **kwargs)
            if assignment is not None:
                record["create_assignment"] = assignment
            return response, reward, record

        fault = {"kinds": ["create_fail"], "create_failed": 0, "slowed": False}
        context = _CUR.set(fault)
        try:
            response, reward, record = await super().execute(instance_id, parameters, **kwargs)
        finally:
            _CUR.reset(context)
        session["injected"] = True
        record.update(injected=["create_fail"], create_failed_attempts=fault["create_failed"])
        if assignment is not None:
            record["create_assignment"] = assignment
        return response, reward, record


class D24PoolFaultTool(D24FaultTool, PoolCodeTool):
    """Pool-only arm (PLAN group B, 2026-11-25): same fault assignment as D24FaultTool plus the OpenSandbox SDK warm
    pool, without the AgentEnv layer (no global tokens, deadline or backoff). Separates the SDK pool's effect from
    the layer's. Pool started lazily in the worker's event loop, as in D24LayerFaultTool."""

    async def execute(self, instance_id, parameters, **kwargs):
        await self.pool.start()
        return await super().execute(instance_id, parameters, **kwargs)


class D24LayerFaultTool(D24FaultTool, LayerCodeTool):
    """Execution-layer arm (2026-11-25): same fault assignment as D24FaultTool, plus the SDK warm pool and the
    AgentEnv layer (Redis global create tokens, per-call deadline, jittered backoff before the infra retry).
    MRO: D24FaultTool.execute -> LayerCodeTool.execute -> OpenSandboxCodeTool.execute -> PoolCodeTool/LayerCodeTool
    _attempt/_new_sandbox. The pool is started lazily inside the worker's own event loop; start() is idempotent."""

    async def execute(self, instance_id, parameters, **kwargs):
        if self.use_pool:
            await self.pool.start()
        return await super().execute(instance_id, parameters, **kwargs)
