import asyncio


async def b2():

    # 情况一：内层先超时
    try:
        async with asyncio.timeout(1):

            async with asyncio.timeout(0.1):
                await asyncio.sleep(10)

    except TimeoutError:
        print("内层 0.1 先到期，TimeoutError 从内层来")


    # 情况二：外层先超时
    try:
        async with asyncio.timeout(0.1):

            try:
                async with asyncio.timeout(1):
                    await asyncio.sleep(10)

            except TimeoutError:
                print("内层捕获到 TimeoutError（不该出现）")

    except TimeoutError:
        print("外层 0.1 先到期，内层放行 CancelledError，外层转成 TimeoutError")


asyncio.run(b2())