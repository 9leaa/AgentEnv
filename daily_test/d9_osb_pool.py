import asyncio, statistics, sys, time
from datetime import timedelta

from opensandbox import (AcquirePolicy, InMemoryAsyncPoolStateStore, PoolCreationSpec, SandboxPoolAsync)
from opensandbox.config import ConnectionConfig
from opensandbox.models.execd import RunCommandOpts

CONFIG = ConnectionConfig(domain="127.0.0.1:18090", protocol="http")
IMAGE = "python:3.12-slim"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10

from opensandbox.exceptions import PoolEmptyException

def make_pool(max_idle):
    return SandboxPoolAsync(
        pool_name="agentenv-d9",
        owner_id="d9-worker",
        max_idle=max_idle,
        state_store=InMemoryAsyncPoolStateStore(),
        connection_config=CONFIG,
        creation_spec=PoolCreationSpec(image=IMAGE, metadata={"owner": "agentenv"}),
        idle_timeout=timedelta(minutes=10),
     )

async def wait_full(pool, target, limit_s = 120):
    t0 = time.monotonic()
    while True:
        snap = await pool.snapshot()
        if snap.idle_count >= target:
            return time.monotonic() - t0
        if time.monotonic() - t0 > limit_s:
            raise TimeoutError(f"预热超时：idle={snap.idle_count}, last_error={snap.last_error}")
        await asyncio.sleep(0.2)

def ms(t0):
    return round((time.monotonic() - t0) * 1000, 1)

async def one_round(pool, policy):
    """acquire - run - destroy  返回（ok  各步耗时）"""
    marks, sb, ok = {}, None, False
    try:
        t0 = time.monotonic()
        sb = await pool.acquire(sandbox_timeout=timedelta(minutes=5), policy=policy)
        marks["acquire"] = ms(t0)
        t0 = time.monotonic()
        ex = await sb.commands.run("python3 -c 'print(1+1)'", opts=RunCommandOpts(timeout=timedelta(seconds=10)))
        marks["run"] = ms(t0)

        ok = ex.exit_code == 0 and "".join(m.text for m in ex.logs.stdout).strip() == "2"
        if not ok:
            print("  run 失败: exit_code=", ex.exit_code, "stderr=", repr("".join(m.text for m in ex.logs.stderr))[:200])

    finally:
        if sb is not None:
            t0 = time.monotonic()
            await sb.destroy()
            marks["destroy"] = ms(t0)

    return ok, marks

async def safe_close(pool):
    """先停后台补货，再清 idle；清 idle 最多等 60 秒，防止再次卡死"""
    await pool.shutdown(graceful=False)
    n = await asyncio.wait_for(pool.release_all_idle(), timeout=60)
    print("收尾释放 idle:", n)


async def main():
    # 1) 池里有货：预热 N 个，再连续 acquire N 次
    pool = make_pool(N)
    await pool.start()
    try:
        print(f"预热 {N} 个用时 {await wait_full(pool, N):.1f} s")
        results = []
        for i in range(N):
            ok, marks = await one_round(pool, AcquirePolicy.FAIL_FAST)
            results.append((ok, marks))
            print(f"[{i + 1}/{N}] ok={ok} {marks}")
    finally:
        await safe_close(pool)
    good = [m for ok, m in results if ok]
    print(f"\n成功 {len(good)}/{N}")
    for key in ("acquire", "run", "destroy"):
        vals = [m[key] for m in good]
        print(f"{key:8s} p50={statistics.median(vals):8.1f} ms  max={max(vals):8.1f} ms")

    # 2) 池子是空的：单独建一个 max_idle=0 的池
    empty = make_pool(0)
    await empty.start()
    try:
        try:
            await one_round(empty, AcquirePolicy.FAIL_FAST)
            print("FAIL_FAST：意外拿到了沙箱")
        except PoolEmptyException as e:
            print("FAIL_FAST 池空 ->", type(e).__name__)
        print("DIRECT_CREATE 池空 ->", await one_round(empty, AcquirePolicy.DIRECT_CREATE))
    finally:
        await safe_close(empty)


if __name__ == "__main__":
    asyncio.run(main())
