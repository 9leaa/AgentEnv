import asyncio, sys, time, gc
T0 = time.monotonic()
def log(*a): print(f"  [{time.monotonic()-T0:4.2f}s]", *a)

# A1 await 协程本身不让出控制权；只有 await 一个没完成的 Future 才让出
async def noop(): return 1
async def a1():
    order = []
    async def other(): order.append("other 跑了")
    t = asyncio.create_task(other())
    for _ in range(3): await noop()           # await 协程：不让出
    order.append("await noop x3 之后")
    await asyncio.sleep(0)                    # 让出一次
    order.append("sleep(0) 之后")
    log(order)

# A2 create_task 后马上 cancel：协程体一行都没执行，finally 也不执行
async def a2():
    async def body():
        try: log("body 开始")
        finally: log("body finally")
    t = asyncio.create_task(body()); t.cancel()
    try: await t
    except asyncio.CancelledError: log("cancelled =", t.cancelled())

# A3 同步代码里取消进不去；协程没再 await 就 return，task 仍记为 cancelled
async def a3():
    async def body():
        await asyncio.sleep(0)
        log("body: 进入同步忙等 0.3s")
        t_end = time.monotonic() + 0.3
        while time.monotonic() < t_end: pass
        log("body: 忙等结束, 直接 return（中间没有 await）")
        return "结果"
    t = asyncio.create_task(body())
    await asyncio.sleep(0)            # 让 body 先跑到第一个 await
    asyncio.get_running_loop().call_later(0.1, t.cancel)   # 0.1s 时取消（此时 body 在忙等，回调要等它让出才能执行）
    await asyncio.sleep(0.01)
    try: log("await t ->", await t, "（取消回调来晚了，task 已正常结束）")
    except asyncio.CancelledError: log("await t -> CancelledError, cancelled =", t.cancelled())
    async def self_cancel():
        asyncio.current_task().cancel()       # 运行中收到取消请求
        log("self_cancel: 请求已登记，但没有 await，继续执行到 return")
        return "结果"
    t2 = asyncio.create_task(self_cancel())
    try: log("await t2 ->", await t2)
    except asyncio.CancelledError: log("await t2 -> CancelledError：return 了也记为 cancelled =", t2.cancelled())

# A4 cancel 返回值、cancelling() 计数、uncancel()
async def a4():
    async def body():
        try: await asyncio.sleep(10)
        except asyncio.CancelledError:
            me = asyncio.current_task()
            log("body 收到取消, cancelling() =", me.cancelling()); raise
    t = asyncio.create_task(body()); await asyncio.sleep(0)
    log("第1次 cancel() ->", t.cancel(), "| 第2次 cancel() ->", t.cancel(), "| cancelling() =", t.cancelling())
    try: await t
    except asyncio.CancelledError: pass
    log("已结束再 cancel() ->", t.cancel())

# A5 取消沿 await 链向下传：外层 task 在 await 内层 task，取消外层 → 内层也被取消
async def a5():
    async def inner():
        try: await asyncio.sleep(10)
        except asyncio.CancelledError: log("inner 也被取消了"); raise
    inner_t = None
    async def outer():
        nonlocal inner_t
        inner_t = asyncio.create_task(inner()); await inner_t
    t = asyncio.create_task(outer()); await asyncio.sleep(0.05); t.cancel()
    try: await t
    except asyncio.CancelledError: log("outer cancelled =", t.cancelled(), "| inner cancelled =", inner_t.cancelled())

# A6 shield：外层被取消，被 shield 的内层继续跑完
async def a6():
    done = []
    async def cleanup():
        await asyncio.sleep(0.3); done.append("cleanup 跑完"); log("cleanup 跑完")
    async def outer():
        try: await asyncio.shield(cleanup())
        except asyncio.CancelledError: log("outer 仍然收到 CancelledError"); raise
    t = asyncio.create_task(outer()); await asyncio.sleep(0.05); t.cancel()
    try: await t
    except asyncio.CancelledError: pass
    await asyncio.sleep(0.4); log("结果:", done)

# B1 timeout 的耗时 = 超时 + 清理时间；expired()、reschedule()
async def b1():
    try:
        async with asyncio.timeout(0.2) as cm:
            try: await asyncio.sleep(10)
            finally: await asyncio.sleep(0.5)
    except TimeoutError: log("TimeoutError, expired() =", cm.expired())
    loop = asyncio.get_running_loop()
    try:
        async with asyncio.timeout(None) as cm:
            cm.reschedule(loop.time() + 0.1)
            await asyncio.sleep(1)
    except TimeoutError: log("timeout(None) + reschedule(0.1s 后) -> TimeoutError")
B1_WRAP = True

# B2 嵌套 timeout：内层先到期 → 内层抛 TimeoutError；外层先到期 → 内层不吞，外层抛
async def b2():
    try:
        async with asyncio.timeout(1):
            async with asyncio.timeout(0.1):
                await asyncio.sleep(10)
    except TimeoutError: log("内层 0.1 先到期，TimeoutError 从内层来")
    try:
        async with asyncio.timeout(0.1):
            try:
                async with asyncio.timeout(1):
                    await asyncio.sleep(10)
            except TimeoutError: log("内层捕获到 TimeoutError（不该出现）")
    except TimeoutError: log("外层 0.1 先到期，内层原样放行 CancelledError，外层转成 TimeoutError")

# B3 超时同时外部也取消：保持 CancelledError，不变成 TimeoutError
async def b3():
    async def body():
        async with asyncio.timeout(0.1):
            try: await asyncio.sleep(10)
            finally: await asyncio.sleep(0.2)   # 清理期间外部再取消
    t = asyncio.create_task(body()); await asyncio.sleep(0.15); t.cancel()
    try: await t
    except TimeoutError: log("TimeoutError")
    except asyncio.CancelledError: log("CancelledError（外部取消优先）")

# B4 wait_for 等价 timeout；asyncio.wait(timeout=) 不取消
async def b4():
    try: await asyncio.wait_for(asyncio.sleep(10), 0.1)
    except TimeoutError: log("wait_for -> TimeoutError")
    t = asyncio.create_task(asyncio.sleep(0.3, result="r"))
    done, pending = await asyncio.wait({t}, timeout=0.1)
    log("asyncio.wait 0.1s 后: done", len(done), "pending", len(pending), "| t.cancelled() =", t.cancelled())
    log("t 继续跑，结果 =", await t)

# C1 asyncio.run 退出：剩下的 task 被取消一次，finally 能跑完
async def c1():
    async def bg():
        try: await asyncio.sleep(10)
        finally:
            log("bg finally 开始清理"); await asyncio.sleep(0.3); log("bg finally 清理完")
    asyncio.create_task(bg()); await asyncio.sleep(0.05)
    log("main 返回")

# C2 task 没被引用 + 异常无人取回
async def c2():
    async def boom(): raise ValueError("没人看见我")
    asyncio.create_task(boom()); await asyncio.sleep(0.05); gc.collect(); await asyncio.sleep(0.05)
    log("main 结束")

CASES = dict(a1=a1, a2=a2, a3=a3, a4=a4, a5=a5, a6=a6, b1=b1, b2=b2, b3=b3, b4=b4, c1=c1, c2=c2)
for name in sys.argv[1:] or CASES:
    print("==", name); T0 = time.monotonic()
    try: asyncio.run(CASES[name]())
    except BaseException as e: log("asyncio.run 抛出", type(e).__name__)
