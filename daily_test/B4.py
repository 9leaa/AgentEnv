import asyncio


async def b4():

    # 第一部分：wait_for
    try:
        await asyncio.wait_for(
            asyncio.sleep(10),
            timeout=0.1
        )

    except TimeoutError:
        print("wait_for -> TimeoutError")


    # 第二部分：wait
    t = asyncio.create_task(
        asyncio.sleep(0.3, result="r")
    )

    done, pending = await asyncio.wait(
        {t},
        timeout=0.1
    )

    print(
        "asyncio.wait 0.1s 后:",
        "done", len(done),
        "pending", len(pending),
        "| t.cancelled() =", t.cancelled()
    )

    # 第三部分：继续等待原来的 Task
    print("t 继续跑，结果 =", await t)


asyncio.run(b4())


import asyncio


async def main():

    t = asyncio.create_task(
        asyncio.sleep(1, result="完成")
    )

    done, pending = await asyncio.wait(
        {t},
        timeout=0.2
    )

    print("done:", len(done))
    print("pending:", len(pending))
    print("cancelled:", t.cancelled())

    t.cancel()

    print("cancelled:", t.cancelled())


asyncio.run(main())