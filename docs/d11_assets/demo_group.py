import asyncio, sys, time
T0 = time.monotonic()
def log(*a): print(f"  [{time.monotonic()-T0:4.2f}s]", *a)

async def job(name, delay, fail=False, cleanup=0.0):
    """睡 delay 秒后返回或抛错；被取消时 finally 里清理 cleanup 秒"""
    try:
        await asyncio.sleep(delay)
        if fail:
            log(f"{name}: 抛出 ValueError"); raise ValueError(name)
        log(f"{name}: 完成"); return name
    except asyncio.CancelledError:
        log(f"{name}: 被取消"); raise
    finally:
        if cleanup:
            await asyncio.sleep(cleanup); log(f"{name}: 清理完")

# ---------- gather ----------
async def g1():
    """默认 return_exceptions=False：第一个异常立刻抛给调用方，其他子任务不取消、继续跑"""
    ts = [asyncio.create_task(job("A", 0.1, fail=True)), asyncio.create_task(job("B", 0.5))]
    try:
        await asyncio.gather(*ts)
    except ValueError as e:
        log("调用方收到", repr(e), "| B 此时 done =", ts[1].done())
    await asyncio.sleep(0.6)
    log("B 最后 cancelled =", ts[1].cancelled(), "result =", ts[1].result())

async def g2():
    """return_exceptions=True：全部跑完，异常当结果放进列表，顺序与传入一致"""
    r = await asyncio.gather(job("A", 0.3), job("B", 0.1, fail=True), job("C", 0.2), return_exceptions=True)
    log("结果:", r)

async def g3():
    """外层 gather 被取消 → 没完成的子任务全部被取消"""
    async def main_part():
        await asyncio.gather(job("A", 1), job("B", 1))
    t = asyncio.create_task(main_part()); await asyncio.sleep(0.1); t.cancel()
    try: await t
    except asyncio.CancelledError: log("外层 CancelledError")

async def g4():
    """某个子任务被单独取消：gather 不会取消其他子任务"""
    a = asyncio.create_task(job("A", 1)); b = asyncio.create_task(job("B", 0.3))
    asyncio.get_running_loop().call_later(0.1, a.cancel)
    r = await asyncio.gather(a, b, return_exceptions=True)
    log("return_exceptions=True 结果:", r)
    a = asyncio.create_task(job("A2", 1)); b = asyncio.create_task(job("B2", 0.3))
    asyncio.get_running_loop().call_later(0.1, a.cancel)
    try: await asyncio.gather(a, b)
    except asyncio.CancelledError: log("return_exceptions=False：调用方收到 CancelledError，B2 done =", b.done())
    await asyncio.sleep(0.3)

# ---------- TaskGroup ----------
async def t1():
    """一个子任务失败 → 其余子任务被取消 → 等它们全部结束（含清理）→ 抛 ExceptionGroup"""
    try:
        async with asyncio.TaskGroup() as tg:
            tg.create_task(job("A", 0.1, fail=True))
            tg.create_task(job("B", 1, cleanup=0.3))
            tg.create_task(job("C", 1))
        log("（不会到这）")
    except* ValueError as eg:
        log("except* ValueError 收到:", eg.exceptions)

async def t2():
    """多个子任务同时失败：都收进同一个 ExceptionGroup；不同类型用多个 except* 分别处理"""
    async def bad_type():
        await asyncio.sleep(0.1); raise TypeError("T")
    try:
        async with asyncio.TaskGroup() as tg:
            tg.create_task(job("A", 0.1, fail=True)); tg.create_task(bad_type())
    except* ValueError as eg: log("ValueError 组:", eg.exceptions)
    except* TypeError as eg: log("TypeError 组:", eg.exceptions)

async def t3():
    """async with 块本身抛异常 → 子任务也被取消"""
    try:
        async with asyncio.TaskGroup() as tg:
            tg.create_task(job("A", 1))
            await asyncio.sleep(0.1); raise KeyError("块里出错")
    except* KeyError as eg: log("收到", eg.exceptions)

async def t4():
    """外部取消包着 TaskGroup 的 task → 子任务被取消，向外抛的是 CancelledError（不是 ExceptionGroup）"""
    async def main_part():
        async with asyncio.TaskGroup() as tg:
            tg.create_task(job("A", 1)); tg.create_task(job("B", 1))
    t = asyncio.create_task(main_part()); await asyncio.sleep(0.1); t.cancel()
    try: await t
    except asyncio.CancelledError: log("外层 CancelledError")

async def t5():
    """子任务吞掉取消 → TaskGroup 要一直等它自己结束"""
    async def stubborn():
        try: await asyncio.sleep(10)
        except asyncio.CancelledError:
            log("stubborn: 吞掉取消，再睡 1s"); await asyncio.sleep(1); return "stubborn"
    try:
        async with asyncio.TaskGroup() as tg:
            tg.create_task(job("A", 0.1, fail=True)); tg.create_task(stubborn())
    except* ValueError: log("ExceptionGroup 到这时才抛出")

async def t6():
    """项目里常用写法：每个子任务自己兜住业务异常，变成结果对象，一个失败不拖垮整批"""
    async def safe(name, delay, fail=False):
        try: return ("ok", await job(name, delay, fail))
        except Exception as e: return ("error", repr(e))   # 只兜 Exception；CancelledError 照常传播
    async with asyncio.TaskGroup() as tg:
        ts = [tg.create_task(safe("A", 0.2)), tg.create_task(safe("B", 0.1, fail=True)), tg.create_task(safe("C", 0.3))]
    log("结果:", [t.result() for t in ts])

CASES = dict(g1=g1, g2=g2, g3=g3, g4=g4, t1=t1, t2=t2, t3=t3, t4=t4, t5=t5, t6=t6)
for name in sys.argv[1:] or CASES:
    print("==", name, "—", CASES[name].__doc__.strip()); T0 = time.monotonic()
    try: asyncio.run(CASES[name]())
    except BaseException as e: log("asyncio.run 抛出", repr(e))
