import asyncio
import gc
import time


T0 = time.monotonic()


def log(*args):
    elapsed = time.monotonic() - T0
    print(f"[{elapsed:.2f}s]", *args)


async def c2():

    async def boom():
        raise ValueError("没人看见我")

    # 创建 Task，但是没有保存引用
    asyncio.create_task(boom())

    # 等待 Task 执行
    await asyncio.sleep(0.05)

    # 主动触发垃圾回收
    gc.collect()

    await asyncio.sleep(0.05)

    log("main 结束")


asyncio.run(c2())