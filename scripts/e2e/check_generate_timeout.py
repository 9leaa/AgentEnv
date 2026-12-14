# On 406 with real verl: a model turn or a tool call that never returns ends the trajectory as an infra failure.
import asyncio, glob, os, sys, tempfile, time
from types import SimpleNamespace
sys.path.insert(0, os.getcwd())
d = tempfile.mkdtemp(); os.environ["AGENTENV_HANG_DIR"] = d
from verl.experimental.agent_loop.tool_agent_loop import AgentState, ToolAgentLoop
from agentenv_tools import stateful_loop
from agentenv_tools.stateful_code_tool import TRAJECTORY, Trajectory

async def never(self, agent_data, sampling_params, *a, **k):
    await asyncio.Event().wait()  # the stall: an await that never returns
ToolAgentLoop._handle_generating_state = never
stateful_loop.GENERATE_TIMEOUT = 2.0

async def main():
    loop = stateful_loop.StatefulAgentLoop.__new__(stateful_loop.StatefulAgentLoop)
    loop.tokenizer = SimpleNamespace(eos_token_id=151645)
    agent = SimpleNamespace(request_id="r1", prompt_ids=[1, 2, 3], response_mask=[], response_logprobs=[],
                            extra_fields={})
    TRAJECTORY.set(Trajectory())
    t = time.monotonic()
    state = await loop._handle_generating_state(agent, {})
    took = time.monotonic() - t
    dumps = glob.glob(d + "/agentenv-hang-*.txt")
    text = open(dumps[0]).read() if dumps else ""
    print(state == AgentState.TERMINATED, round(took, 1), TRAJECTORY.get().failed,
          agent.extra_fields["agentenv_tool_calls"], agent.prompt_ids, agent.response_mask,
          agent.response_logprobs, "never" in text, "generate timeout r1" in text)
asyncio.run(main())


# The same for a tool call that never returns.
async def never_tool(self, tool_call, tools_kwargs, agent_data):
    await asyncio.Event().wait()
ToolAgentLoop._call_tool = never_tool
stateful_loop.TOOL_TIMEOUT = 2.0


async def tool_main():
    loop = stateful_loop.StatefulAgentLoop.__new__(stateful_loop.StatefulAgentLoop)
    agent = SimpleNamespace(request_id="r2", extra_fields={})
    TRAJECTORY.set(Trajectory())
    t = time.monotonic()
    response, reward, record = await loop._call_tool(None, {}, agent)
    took = time.monotonic() - t
    text = "".join(open(f).read() for f in glob.glob(d + "/agentenv-hang-*.txt"))
    print("tool:", round(took, 1), TRAJECTORY.get().failed, record, response.text[:20], "tool timeout r2" in text,
          "never_tool" in text, not TRAJECTORY.get().lock.locked())
asyncio.run(tool_main())
