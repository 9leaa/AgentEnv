import asyncio
from types import SimpleNamespace
from verl.tools.schemas import OpenAIFunctionToolSchema
from agentenv_tools.subprocess_code_tool import SubprocessCodeTool

schema = OpenAIFunctionToolSchema.model_validate({
    "type": "function",
    "function": {"name": "run_python", "description": "执行 Python 代码，返回 stdout",
                 "parameters": {"type": "object",
                                "properties": {"code": {"type": "string", "description": "Python 代码"}},
                                "required": ["code"]}}})

async def main():
    tool = SubprocessCodeTool({"timeout": 2.0, "log_dir": "/tmp/agentenv_calls"}, schema)
    agent_data = SimpleNamespace(request_id="traj-1", extra_fields={})
    for params in [{"code": "print(1)"}, {}, {"code": "1/0"},
                   {"code": "import subprocess; subprocess.Popen(['sleep','300'], "
                            "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)"}]:
        iid, _ = await tool.create()
        resp, reward, _ = await tool.execute(iid, params, agent_data=agent_data)
        await tool.release(iid)
        print(repr(resp.text))
    for r in agent_data.extra_fields["agentenv_tool_calls"]:
        print(r["status"], r["leftover"])

asyncio.run(main())