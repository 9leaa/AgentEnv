"""OpenSandboxCodeTool 单测：需要 127.0.0.1:18090 上的 server 在运行，并先 source .env.osb"""
import subprocess
import time
import unittest
from types import SimpleNamespace

from verl.tools.schemas import OpenAIFunctionToolSchema
from agentenv_tools.opensandbox_code_tool import OpenSandboxCodeTool

SCHEMA = OpenAIFunctionToolSchema.model_validate({
    "type": "function",
    "function": {"name": "run_python", "description": "执行 Python 代码",
                 "parameters": {"type": "object",
                                "properties": {"code": {"type": "string"}},
                                "required": ["code"]}}})


def leftover_sandboxes():
    """按 label 查我们自己的沙箱容器，返回名字列表"""
    out = subprocess.run(["docker", "ps", "-a", "--filter", "label=owner=agentenv",
                          "--format", "{{.Names}}"], capture_output=True, text=True, check=True)
    return out.stdout.split()


class TestOpenSandboxCodeTool(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tool = OpenSandboxCodeTool({"timeout": 2.0}, SCHEMA)   # 超时 2 秒，测试快一点
        self.agent_data = SimpleNamespace(request_id="traj-test", extra_fields={})

    async def call(self, params, tool=None):
        """走一遍 verl 的调用顺序：create → execute → release"""
        tool = tool or self.tool
        iid, _ = await tool.create()
        resp, reward, rec = await tool.execute(iid, params, agent_data=self.agent_data)
        await tool.release(iid)
        self.assertEqual(reward, 0.0)
        self.assertIs(self.agent_data.extra_fields["agentenv_tool_calls"][-1], rec)
        return resp.text, rec

    async def test_1_ok(self):
        text, rec = await self.call({"code": 'print(1)\nprint()\nprint("中文 \\"q\\"")'})
        self.assertEqual(rec["status"], "ok")
        self.assertEqual(text, '1\n\n中文 "q"')                  # 多行、空行、中文、双引号都原样返回
        for k in ("sandbox_create_s", "run_s", "destroy_s"):
            self.assertIsNotNone(rec[k], k)
        self.assertFalse(rec["retried"])

    async def test_2_bad_args(self):
        for params in ({}, {"code": 123}, "print(1)"):
            text, rec = await self.call(params)
            self.assertEqual(rec["status"], "bad_args")
            self.assertIsNone(rec["sandbox_create_s"])          # 参数不对，根本不建沙箱

    async def test_3_code_error(self):
        text, rec = await self.call({"code": "1/0"})
        self.assertEqual(rec["status"], "code_error")
        self.assertEqual(rec["exit_code"], 1)
        self.assertIn("ZeroDivisionError", text)
        self.assertFalse(rec["retried"])                        # 模型的错不重试

    async def test_4_timeout(self):
        text, rec = await self.call({"code": "while True: pass"})
        self.assertEqual(rec["status"], "timeout")
        self.assertEqual(rec["exit_code"], -1)
        self.assertGreaterEqual(rec["run_s"], 2.0)
        self.assertLess(rec["run_s"], 6.0)                      # 到点就被 execd 杀掉，不会一直跑
        self.assertFalse(rec["retried"])

    async def test_5_infra_error(self):
        bad = OpenSandboxCodeTool({"domain": "127.0.0.1:18081"}, SCHEMA)   # 没有 server 的端口
        t0 = time.monotonic()
        text, rec = await self.call({"code": "print(1)"}, tool=bad)
        self.assertEqual(rec["status"], "infra_error")
        self.assertTrue(rec["retried"])                         # 重试了 1 次
        self.assertTrue(rec["first_error"].startswith("create:"))
        self.assertIsNone(rec["destroy_s"])                     # 沙箱没建出来，没东西可删
        self.assertLess(time.monotonic() - t0, 30)              # SDK 重试 3 次 × 我们 2 次，几秒内结束

    async def test_9_no_leftover(self):
        # 放在最后跑（unittest 按名字排序）；destroy 返回后容器清理可能还要一会儿，最多等 15 秒
        deadline = time.monotonic() + 15
        while leftover_sandboxes() and time.monotonic() < deadline:
            time.sleep(1)
        self.assertEqual(leftover_sandboxes(), [])


if __name__ == "__main__":
    unittest.main()