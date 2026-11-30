import asyncio
import time


T0 = time.monotonic()


def log(*args):
    elapsed = time.monotonic() - T0
    print(f"[{elapsed:.2f}s]", *args)


async def c1():

    async def bg():
        try:
            await asyncio.sleep(10)

        finally:
            log("bg finally 开始清理")

            await asyncio.sleep(0.3)

            log("bg finally 清理完")

    # 创建后台 Task，但不等待它
    asyncio.create_task(bg())

    # main 主动让出控制权 0.05 秒
    await asyncio.sleep(0.05)

    log("main 返回")


asyncio.run(c1())
async def c1():

    async def bg():
        try:
            print("bg 开始")
            await asyncio.sleep(10)

        finally:
            print("bg finally 清理")

    asyncio.create_task(bg())

    print("main 返回")