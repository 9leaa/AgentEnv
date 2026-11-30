"""故障注入层单测（D13）。
- Offline*：不需要 server，验证计划生成的确定性、比例、burst 改调度表、钩子会触发。
- Live*：真跑 A 组工具，确认四种故障在真实沙箱上的表现。需要 SSD server 127.0.0.1:18091，先 source .env.osb；
  设 AGENTENV_LIVE=0 可跳过。
运行：PYTHONPATH=. third_party/verl/.venv/bin/python tests/test_faults.py"""
import asyncio
import os
import time
import unittest

from agentenv_bench import faults
from agentenv_bench.fake_llm import make_schedule


class OfflinePlan(unittest.TestCase):
    def test_deterministic_and_rate(self):
        sched = make_schedule(200, 0)
        cfg = faults.FaultConfig(enabled=True, seed=7, create_fail_rate=0.1, slow_rate=0.1, oom_rate=0.1)
        _, p1 = faults.make_plan(sched, cfg)
        _, p2 = faults.make_plan(sched, cfg)
        self.assertEqual(p1, p2)                                   # 同一种子 → 同一份计划
        n = sum(len(t["turns"]) for t in sched)
        for k in ("create_fail", "slow", "oom"):
            r = sum(1 for v in p1.values() if k in v) / n
            self.assertTrue(0.06 < r < 0.14, (k, r))               # 约 10%
        self.assertTrue(all(len(v) == 1 for v in p1.values()))     # 每次调用最多一种调用级故障

    def test_disabled(self):
        sched = make_schedule(10, 0)
        s2, plan = faults.make_plan(sched, faults.FaultConfig(enabled=False, slow_rate=1.0))
        self.assertEqual(plan, {})
        self.assertEqual(s2, sched)

    def test_burst_changes_schedule_copy(self):
        sched = make_schedule(20, 0)
        cfg = faults.FaultConfig(enabled=True, seed=1, burst_frac=0.25, burst_at_s=8.0)
        s2, plan = faults.make_plan(sched, cfg)
        burst = [t for (t, n), k in plan.items() if "burst" in k]
        self.assertEqual(len(burst), 5)
        for tr in s2:
            if tr["traj_id"] in burst:
                self.assertEqual(tr["turns"][0]["gen_s"], 8.0)
        self.assertNotEqual(s2, sched)                             # 原调度表没被改
        self.assertTrue(all(t["turns"][0]["gen_s"] != 8.0 for t in sched))


class OfflineParse(unittest.TestCase):
    def test_parse_oom_kill(self):
        from agentenv_tools.opensandbox_code_tool import parse_oom_kill
        self.assertEqual(parse_oom_kill("low 0\nhigh 0\nmax 3\noom 1\noom_kill 1\noom_group_kill 0"), 1)
        self.assertEqual(parse_oom_kill("oom 0\noom_kill 0\n"), 0)
        self.assertIsNone(parse_oom_kill("cat: no such file"))
        self.assertIsNone(parse_oom_kill(""))


class OfflineHooks(unittest.IsolatedAsyncioTestCase):
    async def test_hooks_fire_only_inside_marked_call(self):
        cfg = faults.FaultConfig(enabled=True, slow_s=0.2, oom_alloc_mb=64)
        hooks = faults.FaultHooks(cfg)
        seen = {}

        async def fake_tool(traj_id, turn, code, fault):          # 模拟工具：create 前、run 前各调一次钩子
            try:
                await hooks.before_create()
                seen[traj_id] = "created"
            except Exception as e:
                seen[traj_id] = type(e).__name__
                await hooks.before_create()                        # 重试：第 2 次不再失败
            t0 = time.monotonic()
            await hooks.before_run()
            return {"status": "ok", "run_s": time.monotonic() - t0, "code": code}

        plan = {("c", 0): ["create_fail"], ("s", 0): ["slow"], ("o", 0): ["oom"]}
        call = faults.wrap(fake_tool, plan, cfg)
        rc = await call("c", 0, "print(1)", None)
        rs = await call("s", 0, "print(1)", None)
        ro = await call("o", 0, "print(1)", None)
        rn = await call("n", 0, "print(1)", None)
        self.assertEqual(seen["c"], "SandboxApiException")
        self.assertEqual(rc["injected"], ["create_fail"])
        self.assertGreaterEqual(rs["run_s"], 0.2)
        self.assertIn("<< 20", ro["code"])
        self.assertIsNone(rn["injected"])
        self.assertLess(rn["run_s"], 0.05)
        await hooks.before_create()                                # 不在任何调用里：什么都不做
        await hooks.before_run()


@unittest.skipIf(os.environ.get("AGENTENV_LIVE", "1") == "0", "live tests disabled")
class LiveA(unittest.IsolatedAsyncioTestCase):
    """真沙箱（SSD 18091）。每种故障注入一次，看工具记录"""
    DOMAIN = os.environ.get("AGENTENV_DOMAIN", "127.0.0.1:18091")

    async def run_one(self, kinds, cfg, code="print(1+1)"):
        from agentenv_bench.tool_a import make_a_tool
        call = make_a_tool(self.DOMAIN, resource=faults.sandbox_resource(cfg))
        call.tool.hooks = faults.FaultHooks(cfg)
        call = faults.wrap(call, {("t", 0): kinds}, cfg)
        return await call("t", 0, code, None)

    async def test_create_fail_then_retry_ok(self):
        r = await self.run_one(["create_fail"], faults.FaultConfig(enabled=True))
        self.assertEqual(r["status"], "ok"); self.assertTrue(r["retried"])
        self.assertIn("injected", r["first_error"])

    async def test_create_fail_twice_infra(self):
        r = await self.run_one(["create_fail"], faults.FaultConfig(enabled=True, create_fail_attempts=2))
        self.assertEqual(r["status"], "infra_error"); self.assertEqual(r["error_chain"][0], "SandboxApiException")

    async def test_slow(self):
        r = await self.run_one(["slow"], faults.FaultConfig(enabled=True, slow_s=3.0))
        self.assertEqual(r["status"], "ok"); self.assertGreaterEqual(r["run_s"], 3.0)

    async def test_oom(self):
        cfg = faults.FaultConfig(enabled=True, oom_rate=0.1, memory_limit="128Mi", oom_alloc_mb=512)
        r = await self.run_one(["oom"], cfg)
        print("\n[oom record]", {k: r.get(k) for k in ("status", "exit_code", "error", "run_s", "retried", "oom_kill", "oom_check_s")})
        self.assertEqual(r["status"], "oom")                      # D13：读 memory.events 判定为 OOM
        self.assertFalse(r["retried"])                            # 模型行为，不重试
        self.assertGreaterEqual(r["oom_kill"], 1)
        normal = await self.run_one([], cfg)                       # 同样 128Mi 上限，普通代码不受影响
        self.assertEqual(normal["status"], "ok")
        self.assertNotIn("oom_kill", normal)                       # exit 0 时不做 OOM 检查

    async def test_oom_text_to_model(self):
        from agentenv_bench.tool_a import make_a_tool
        call = make_a_tool(self.DOMAIN, resource={"cpu": "1", "memory": "128Mi"})
        iid, _ = await call.tool.create()
        resp, _, rec = await call.tool.execute(iid, {"code": faults.oom_code(512)})
        await call.tool.release(iid)
        self.assertEqual(rec["status"], "oom")
        self.assertEqual(resp.text, "内存超限（>128Mi），进程被杀")

    async def test_sigkill_not_oom_keeps_old_rule(self):
        # 自己给自己发 SIGKILL：exit -1、没到超时、oom_kill=0 → 仍按 D10 规则归 infra_error 并重试
        code = "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"
        r = await self.run_one([], faults.FaultConfig(enabled=True), code=code)
        self.assertEqual(r["exit_code"], -1)
        self.assertEqual(r["oom_kill"], 0)
        self.assertEqual(r["status"], "infra_error")
        self.assertTrue(r["retried"])

    async def test_timeout_keeps_old_rule(self):
        from agentenv_bench.tool_a import make_a_tool
        call = make_a_tool(self.DOMAIN, timeout=2.0)
        iid, _ = await call.tool.create()
        _, _, r = await call.tool.execute(iid, {"code": "while True: pass"})
        await call.tool.release(iid)
        self.assertEqual(r["status"], "timeout")
        self.assertEqual(r["oom_kill"], 0)
        self.assertFalse(r["retried"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
