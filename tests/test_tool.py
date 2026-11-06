import unittest
from types import SimpleNamespace

from verl.tools.schemas import OpenAIFunctionToolSchema
from agentenv_tools.subprocess_code_tool import SubprocessCodeTool

SCHEMA = OpenAIFunctionToolSchema.model_validate({
    "type": "function",
    "function": {"name": "run_python", "description": "执行 Python 代码",
                 "parameters": {"type": "object",
                                "properties": {"code": {"type": "string"}},
                                "required": ["code"]}}})

SPAWN_BG = "import subprocess; subprocess.Popen(['sleep', '300']{})"
QUIET = ", stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL"


class TestSubprocessCodeTool(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        # 超时设成 1 秒，测试跑得快一点
        self.tool = SubprocessCodeTool({"timeout": 1.0}, SCHEMA)
        self.agent_data = SimpleNamespace(request_id="traj-test", extra_fields={})

    async def call(self, params):
        """走一遍 verl 的调用顺序：create → execute → release"""
        iid, _ = await self.tool.create()
        resp, reward, rec = await self.tool.execute(iid, params, agent_data=self.agent_data)
        await self.tool.release(iid)
        self.assertEqual(reward, 0.0)                                         # 工具一律不给奖励
        self.assertIs(self.agent_data.extra_fields["agentenv_tool_calls"][-1], rec)  # 记录进了 extra_fields
        self.assertEqual(rec["leftover"], 0)                                  # 每个用例都要求残留为 0
        return resp.text, rec

    async def test_1_ok(self):
        text, rec = await self.call({"code": "print(1)"})
        self.assertEqual(rec["status"], "ok")
        self.assertEqual(text, "1\n")

    async def test_2_bad_args(self):
        text, rec = await self.call({})
        self.assertEqual(rec["status"], "bad_args")
        self.assertIn("参数错误", text)

    async def test_3_code_error(self):
        text, rec = await self.call({"code": "1/0"})
        self.assertEqual(rec["status"], "code_error")
        self.assertIn("ZeroDivisionError", text)

    async def test_4_code_error_empty_stderr(self):
        text, rec = await self.call({"code": "import sys; sys.exit(3)"})
        self.assertEqual(rec["status"], "code_error")
        self.assertEqual(text, "exit code 3")

    async def test_5_timeout(self):
        text, rec = await self.call({"code": "import time; time.sleep(60)"})
        self.assertEqual(rec["status"], "timeout")
        self.assertFalse(rec["retried"])                    # 超时不重试
        self.assertLess(rec["exec_s"], 1.5)                 # 1 秒就被杀了，没等满 60 秒

    async def test_6_infra_self_kill(self):
        text, rec = await self.call({"code": "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"})
        self.assertEqual(rec["status"], "infra_error")
        self.assertTrue(rec["retried"])                     # infra_error 重试了 1 次
        self.assertEqual(text, "工具执行环境异常")

    async def test_7_grandchild_then_timeout(self):
        text, rec = await self.call({"code": SPAWN_BG.format("") + "; import time; time.sleep(60)"})
        self.assertEqual(rec["status"], "timeout")          # 孙进程在 call() 里已经验证 leftover == 0

    async def test_8_normal_exit_leaves_background(self):
        text, rec = await self.call({"code": SPAWN_BG.format(QUIET)})
        self.assertEqual(rec["status"], "ok")               # 正常退出，但留了后台进程，release 要把它杀掉


if __name__ == "__main__":
    unittest.main()