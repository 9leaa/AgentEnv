"""C 组第 3 步验收：令牌占满时，调用在截止时间附近返回 backpressure，不挂起、不重试；
令牌释放后能正常执行；跑完 Redis 里不剩令牌。
用法：cd ~/AgentEnv && source .env.osb && PYTHONPATH=. third_party/verl/.venv/bin/python tests/test_layer_deadline.py"""
import asyncio
import time
from uuid import uuid4

from agentenv_layer.layer import make_c_tool

DOMAIN = "127.0.0.1:18091"
DEADLINE = 2.0


async def main():
    call = make_c_tool(DOMAIN, max_idle=0, tokens=1, deadline=DEADLINE,
                       token_key=f"agentenv:test:{uuid4().hex}")
    tool = call.tool
    await tool.start()
    tk = tool.tokens
    try:
        assert await tk.try_acquire("blocker")                # ① 手动把唯一的名额占住
        t0 = time.monotonic()
        rec = await call("t00", 0, "print(1)", None)         # ② 这次一定拿不到
        el = time.monotonic() - t0
        print(f"占满时：status={rec['status']} 用时 {el:.2f}s "
              f"token_wait_s={rec.get('token_wait_s')} retried={rec['retried']}")
        assert rec["status"] == "backpressure", rec
        assert DEADLINE <= el < DEADLINE + 1.0, f"没在截止时间附近返回：{el:.2f}s"
        assert rec["retried"] is False, "backpressure 不应该重试"

        await tk.release("blocker")                           # ③ 放开名额
        rec2 = await call("t01", 0, "print(1)", None)        # ④ 这次应该正常
        print(f"释放后：status={rec2['status']} token_wait_s={rec2.get('token_wait_s')}")
        assert rec2["status"] == "ok", rec2
        left = await tk.count()                               # ⑤ 名额都还了吗
        assert left == 0, f"令牌没还干净：剩 {left}"
    finally:
        await tk.release("blocker")                           # 中途断言失败了也要清理
        await tool.close()
    print("ALL PASS")

asyncio.run(main())
