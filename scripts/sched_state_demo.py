"""Exercise the actual verl tool class with deterministic cross-call tasks."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.tools.schemas import OpenAIFunctionToolSchema
import yaml

from agentenv_tools.stateful_code_tool import TRAJECTORY, StatefulCodeTool, Trajectory
from agentenv_tools.stateful_loop import StatefulAgentLoop

CASES = [
    ("value = 20", "print(value * 2 + 2)", "42"),
    ("values = [1, 2]", "values.append(3); print(sum(values))", "6"),
    ("from pathlib import Path\nPath('/tmp/s7-demo').write_text('persisted')",
     "from pathlib import Path\nprint(Path('/tmp/s7-demo').read_text())", "persisted"),
]


async def main():
    definition = yaml.safe_load(Path("configs/tools/stateful_code_tool.yaml").read_text())["tools"][0]
    tool = StatefulCodeTool(definition["config"], OpenAIFunctionToolSchema.model_validate(definition["tool_schema"]))
    loop = object.__new__(StatefulAgentLoop)
    try:
        for first, second, expected in CASES:
            data = SimpleNamespace(request_id=uuid4().hex, extra_fields={})
            trajectory = Trajectory()
            token = TRAJECTORY.set(trajectory)
            async def fake_parent(self, code, kwargs, agent_data):
                instance, _ = await tool.create()
                try:
                    return await tool.execute(instance, {"code": code}, agent_data=agent_data)
                finally:
                    await tool.release(instance)
            try:
                with patch.object(ToolAgentLoop, "_call_tool", fake_parent):
                    first_result, second_result = await asyncio.gather(
                        loop._call_tool(first, {}, data), loop._call_tool(second, {}, data),
                    )
                assert first_result[2]["status"] == "ok", first_result[2]
                assert second_result[2]["status"] == "ok", second_result[2]
                assert second_result[0].text.strip() == expected
                print(f"Cross-call result: {expected}")
            finally:
                if trajectory.close:
                    await trajectory.close(trajectory.traj_id)
                TRAJECTORY.reset(token)
    finally:
        await tool.redis.aclose()
        await tool.waiter.aclose()


if __name__ == "__main__":
    asyncio.run(main())
