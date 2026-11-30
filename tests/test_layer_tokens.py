"""C 组令牌单测（D14 第 2 步）：20 个调用并发，令牌上限 3，池子 max_idle=0（每次都现建，都要过令牌）。
每 10 ms 读一次 Redis 里的持有数，取峰值；断言峰值 <= 3 且 == 3（上限被用满），跑完持有数为 0，所有调用 ok。
需要 SSD server 127.0.0.1:18091 和 agentenv-redis（6390）。
运行：cd ~/AgentEnv && source .env.osb && PYTHONPATH=. third_party/verl/.venv/bin/python tests/test_layer_tokens.py"""
import asyncio
import os
import sys
from uuid import uuid4

from agentenv_layer.layer import make_c_tool

DOMAIN = os.environ.get("AGENTENV_DOMAIN", "127.0.0.1:18091")
N, LIMIT = 20, 3


async def main():
    key = f"agentenv:test:{uuid4().hex}"
    call = make_c_tool(DOMAIN, max_idle=0, tokens=LIMIT, token_key=key)
    tool = call.tool
    await tool.start()
    peak, stop = 0, asyncio.Event()

    async def sampler():
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, await tool.tokens.count())
            await asyncio.sleep(0.01)

    try:
        s = asyncio.create_task(sampler())
        recs = await asyncio.gather(*(call(f"t{i:02d}", 0, "print(1+1)", None) for i in range(N)))
        stop.set(); await s
        left = await tool.tokens.count()
    finally:
        await tool.close()

    waits = sorted(r.get("token_wait_s", 0) for r in recs)
    statuses = [r["status"] for r in recs]
    print(f"N={N} LIMIT={LIMIT} peak={peak} left_after={left}")
    print(f"statuses={ {k: statuses.count(k) for k in set(statuses)} }")
    print(f"token_wait_s sorted={waits}")
    print(f"token_wait_s min={waits[0]} p50={waits[len(waits) // 2]} max={waits[-1]}")
    ok = True
    for cond, msg in ((peak <= LIMIT, f"超发：peak {peak} > {LIMIT}"),
                      (peak == LIMIT, f"没用满上限：peak {peak} != {LIMIT}"),
                      (left == 0, f"令牌没还完：left {left}"),
                      (all(x == "ok" for x in statuses), f"有调用不是 ok：{statuses}")):
        print(("PASS " if cond else "FAIL ") + ("" if cond else msg))
        ok &= cond
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)

asyncio.run(main())
