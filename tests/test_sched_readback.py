"""Unacknowledged executions: read the result back from the same kernel before migrating the trajectory."""

import unittest

from agentenv_sched.sandbox import MARK, ExecutionUnconfirmed, Sandboxes

ACK = {"name": "KernelAcknowledgmentTimeout", "value": "lost", "traceback": []}
BUSY = {"name": "RUNTIME_ERROR", "value": "error running codes session is busy", "traceback": []}


class FakeKernel(Sandboxes):
    """Sandboxes whose execute() talks to an in-memory kernel instead of execd.

    `plan` says what happens to each marked cell in turn: "ok" (runs, reply arrives), "lost" (runs,
    reply lost), "dropped" (never reaches the kernel, reply lost). Readbacks fail while `readback_lost`
    is positive, then report what the kernel recorded.
    """

    def __init__(self, plan, readback_lost=0, recorder=True, still_running=0):
        super().__init__({"1": "127.0.0.1:1"}, None, "test")
        self.plan, self.readback_lost, self.recorder = list(plan), readback_lost, recorder
        self.still_running = still_running  # readbacks that see the lost cell still running
        self.readback_s = 0.05
        self.records, self.ran = {}, 0

    async def execute(self, backend, ctx_id, code, call_id, endpoint):
        if MARK not in code:  # a readback
            if self.readback_lost:
                self.readback_lost -= 1
                return {"status": "code_error", "stdout": "", "stderr": "", "error": ACK}
            if not self.recorder:
                return {"status": "ok", "stdout": '"no-recorder"\n', "stderr": "", "error": None}
            import json
            record = self.records.get(call_id, "absent")
            if self.still_running and isinstance(record, dict):
                self.still_running -= 1
                record = {**record, "done": False}
            return {"status": "ok", "stdout": json.dumps(record) + "\n", "stderr": "", "error": None}
        outcome = self.plan.pop(0)
        if outcome == "busy":  # execd refused it before the kernel saw it
            return {"status": "code_error", "stdout": "", "stderr": "", "error": BUSY}
        if outcome != "dropped":
            self.ran += 1
            self.records[call_id] = {"stdout": [f"{self.ran}\n"], "stderr": [], "done": True, "error": None}
        if outcome == "ok":
            return {"status": "ok", "stdout": f"{self.ran}\n", "stderr": "", "error": None}
        return {"status": "code_error", "stdout": "", "stderr": "", "error": ACK}

    async def run_once(self):
        return await self.run("1", "sandbox", "ctx", "acc += 1\nprint(acc)", "t:1", "{}")


class ReadbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_lost_reply_is_read_back_without_running_again(self):
        kernel = FakeKernel(["lost"], readback_lost=1)
        result = await kernel.run_once()
        self.assertEqual((result["status"], result["stdout"], result["readback"]), ("ok", "1\n", "recorded"))
        self.assertEqual(kernel.ran, 1)

    async def test_cell_the_kernel_never_got_is_retried_in_place_once(self):
        kernel = FakeKernel(["dropped", "ok"])
        result = await kernel.run_once()
        self.assertEqual((result["status"], result["stdout"]), ("ok", "1\n"))
        self.assertEqual(kernel.ran, 1)

    async def test_readback_waits_for_a_cell_still_running(self):
        kernel = FakeKernel(["lost"], still_running=2)
        kernel.readback_s = 10
        result = await kernel.run_once()
        self.assertEqual((result["status"], result["readback"]), ("ok", "recorded"))
        self.assertEqual(kernel.ran, 1)

    async def test_readback_keeps_trying_until_its_budget(self):
        kernel = FakeKernel(["lost"], readback_lost=5)
        kernel.readback_s = 10
        result = await kernel.run_once()
        self.assertEqual(result["readback"], "recorded")

    async def test_cell_refused_as_busy_is_sent_again(self):
        kernel = FakeKernel(["busy", "busy", "ok"])
        result = await kernel.run_once()
        self.assertEqual((result["status"], result["stdout"]), ("ok", "1\n"))
        self.assertEqual(kernel.ran, 1)

    async def test_unreadable_kernel_falls_back_to_migration(self):
        for kernel in (FakeKernel(["lost"], readback_lost=10**6), FakeKernel(["lost"], recorder=False),
                       FakeKernel(["dropped", "dropped"])):
            with self.assertRaises(ExecutionUnconfirmed):
                await kernel.run_once()
            self.assertLessEqual(kernel.ran, 1)



class ExecdEnvTests(unittest.TestCase):
    def test_sandboxes_shorten_the_execd_ack_timeout_by_default(self):
        self.assertEqual(Sandboxes({}, None, "t").execd_env["EXECD_JUPYTER_EXECUTE_ACKNOWLEDGMENT_TIMEOUT"], "1s")
        self.assertEqual(Sandboxes({}, None, "t", execd_env={}).execd_env, {})

if __name__ == "__main__":
    unittest.main()
