"""D12 全局并发令牌验收。用法：python d12_check_tokens.py <模块名>
模块里要有 GlobalTokens(r, key, limit, lease_s)，方法：try_acquire / acquire / renew / release / count / slot
Redis：127.0.0.1:6390（agentenv-redis 容器）"""
import asyncio, importlib, multiprocessing as mp, os, sys, time, uuid
import redis.asyncio as redis
MOD = sys.argv[1]
URL = "redis://127.0.0.1:6390/0"

def tokens(key, limit, lease_s):
    mod = importlib.import_module(MOD)
    return mod.GlobalTokens(redis.from_url(URL), key, limit, lease_s)

# ---------- 1. 多进程 × 多协程，任何时刻持有数不超过上限 ----------
def worker(key, n, q):
    async def run():
        tk = tokens(key, 5, 10)
        async def one(i):
            h = f"{os.getpid()}-{i}"
            async with tk.slot(h, timeout=30):
                t0 = time.time(); await asyncio.sleep(0.03); q.put((t0, time.time()))
        async with asyncio.TaskGroup() as tg:
            for i in range(n): tg.create_task(one(i))
        await tk.r.aclose()
    asyncio.run(run())

def test_no_overissue():
    key = f"agentenv:test:{uuid.uuid4().hex}"
    q = mp.Queue(); ps = [mp.Process(target=worker, args=(key, 20, q)) for _ in range(4)]
    t0 = time.time(); [p.start() for p in ps]; [p.join() for p in ps]
    iv = [q.get() for _ in range(80)]
    ev = sorted([(a, 1) for a, _ in iv] + [(b, -1) for _, b in iv], key=lambda x: (x[0], x[1]))
    cur = peak = 0
    for _, d in ev: cur += d; peak = max(peak, cur)
    print(f"  4 进程 × 20 任务，上限 5：峰值持有={peak}，墙钟={time.time()-t0:.2f}s")
    assert peak <= 5, f"超发了：峰值 {peak} > 5"
    assert peak == 5, f"峰值应达到 5（没用满上限？），实际 {peak}"
    print("  test_no_overissue 通过")

# ---------- 2. 持有者崩溃，令牌靠租约过期收回 ----------
def crasher(key):
    async def run():
        tk = tokens(key, 3, 1.0)
        for i in range(3): assert await tk.try_acquire(f"crash-{i}")
        os._exit(1)                      # 模拟 worker 崩溃：不 release
    asyncio.run(run())

async def test_crash_reclaim():
    key = f"agentenv:test:{uuid.uuid4().hex}"
    p = mp.Process(target=crasher, args=(key,)); p.start(); p.join()
    tk = tokens(key, 3, 1.0)
    assert await tk.try_acquire("me") is False, "崩溃者的 3 个令牌还没过期，不应该拿到"
    t0 = time.monotonic(); await tk.acquire("me", timeout=3)
    waited = time.monotonic() - t0
    print(f"  崩溃后等 {waited:.2f}s 拿到令牌（租约 1 s）")
    assert waited < 1.5
    await tk.release("me"); await tk.r.aclose()
    print("  test_crash_reclaim 通过")

# ---------- 3. 长时间持有：slot 自动续租，不会被别人抢走 ----------
async def test_renew():
    key = f"agentenv:test:{uuid.uuid4().hex}"
    tk = tokens(key, 1, 0.6)
    async with tk.slot("long", timeout=1):
        await asyncio.sleep(2.0)                       # 远超租约 0.6 s
        assert await tk.try_acquire("other") is False, "续租失效：别人拿到了令牌"
        assert await tk.count() == 1
    assert await tk.count() == 0, "退出 slot 后应该释放"
    await tk.r.aclose()
    print("  test_renew 通过：持有 2 s（租约 0.6 s）未被抢，退出后已释放")

# ---------- 4. 取消安全 ----------
async def test_cancel():
    key = f"agentenv:test:{uuid.uuid4().hex}"
    tk = tokens(key, 1, 5)
    async def hold(h, d):
        async with tk.slot(h, timeout=10): await asyncio.sleep(d)
    a = asyncio.create_task(hold("a", 10)); await asyncio.sleep(0.1)
    b = asyncio.create_task(hold("b", 1)); await asyncio.sleep(0.1)    # b 在排队
    b.cancel()
    try: await b; raise AssertionError("排队中的取消没有传出来")
    except asyncio.CancelledError: pass
    a.cancel()                                                          # a 持有中被取消
    try: await a; raise AssertionError("持有中的取消没有传出来")
    except asyncio.CancelledError: pass
    assert await tk.count() == 0, f"取消后令牌没还：count={await tk.count()}"
    await tk.r.aclose()
    print("  test_cancel 通过：排队中和持有中被取消，令牌都没泄漏")

# ---------- 5. 租约过期后，原持有者能发现自己已经丢了令牌 ----------
async def test_lost_lease():
    key = f"agentenv:test:{uuid.uuid4().hex}"
    tk = tokens(key, 1, 0.3)
    assert await tk.try_acquire("slow")
    await asyncio.sleep(0.5)                     # 模拟 GC 停顿 / 卡住，没续租
    assert await tk.try_acquire("fast"), "过期后别人应该能拿到"
    assert await tk.renew("slow") is False, "slow 的租约已经过期，renew 应返回 False"
    assert await tk.release("slow") is False, "slow 已不持有，release 应返回 False"
    assert await tk.count() == 1
    await tk.release("fast"); await tk.r.aclose()
    print("  test_lost_lease 通过：过期持有者 renew/release 都返回 False")

if __name__ == "__main__":
    mp.set_start_method("spawn")
    test_no_overissue()
    for t in (test_crash_reclaim, test_renew, test_cancel, test_lost_lease):
        asyncio.run(t())
