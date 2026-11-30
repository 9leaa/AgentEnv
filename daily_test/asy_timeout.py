import asyncio
import time


async def b1():

    # 第一部分：超时后执行清理
    start = time.monotonic()

    try:
        async with asyncio.timeout(0.2) as cm:

            try:
                await asyncio.sleep(10)

            finally:
                await asyncio.sleep(0.5)

    except TimeoutError:
        print("TimeoutError, expired() =", cm.expired())
        print("实际耗时 =", round(time.monotonic() - start, 2), "秒")


    # 第二部分：动态修改超时时间
    loop = asyncio.get_running_loop()

    try:
        async with asyncio.timeout(None) as cm:

            cm.reschedule(loop.time() + 0.1)

            await asyncio.sleep(1)

    except TimeoutError:
        print("timeout(None) + reschedule(0.1s 后) -> TimeoutError")


asyncio.run(b1())