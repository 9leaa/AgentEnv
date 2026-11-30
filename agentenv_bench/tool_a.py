"""A 组：每次工具调用 create → run → destroy，直接复用 D10 的 OpenSandboxCodeTool（verl BaseTool）。
需要用 verl 的 venv 运行（third_party/verl/.venv），PYTHONPATH=~/AgentEnv。"""
from verl.tools.schemas import OpenAIFunctionToolSchema

from agentenv_tools.opensandbox_code_tool import OpenSandboxCodeTool

SCHEMA = OpenAIFunctionToolSchema.model_validate({
    "type": "function",
    "function": {"name": "run_python", "description": "执行 Python 代码",
                 "parameters": {"type": "object", "properties": {"code": {"type": "string"}},
                                "required": ["code"]}}})


def make_a_tool(domain, grace="50ms", timeout=5.0, resource=None, **extra):
    tool = OpenSandboxCodeTool({"domain": domain, "timeout": timeout, "sandbox_ttl": 300,
                                "sandbox_env": {"EXECD_API_GRACE_SHUTDOWN": grace},
                                "resource": resource, **extra}, SCHEMA)  # D13：resource 给 OOM 故障用；extra 如 request_timeout / infra_retries

    async def call(traj_id, turn, code, fault):
        iid, _ = await tool.create()
        try:
            _, _, rec = await tool.execute(iid, {"code": code})
        finally:
            await tool.release(iid)                 # release 里做 destroy，并补上 destroy_s
        return dict(rec)

    call.tool = tool                                # D13：故障层要给它挂 hooks
    return call
