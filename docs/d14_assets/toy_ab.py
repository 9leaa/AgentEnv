import asyncio, random

# ---- 假沙箱：代替 OpenSandbox ----
class FakeSandbox:
    async def run(self, code):
        await asyncio.sleep(0.1)                 # 假装执行代码
        return 0 if "error" not in code else 1   # 退出码

async def make_sandbox():                        # 代替 Sandbox.create()
    await asyncio.sleep(0.5)                     # 现建要 0.5 秒
    return FakeSandbox()

# ---- A 组工具 ----
class ToolA:
    async def new_sandbox(self):                 # 「怎么拿到一个沙箱」，子类可以改
        return await make_sandbox()

    async def execute(self, code):
        rec = {}                                 # 记录本：一路往里写
        sb = await self.new_sandbox()
        rc = await sb.run(code)
        rec["status"] = "ok" if rc == 0 else "code_error"
        return rec

# ---- B 组工具：只改「怎么拿沙箱」 ----
class ToolB(ToolA):
    def __init__(self):
        self.pool = []                           # 预热池
    async def warmup(self, n):
        self.pool = [await make_sandbox() for _ in range(n)]
    async def new_sandbox(self):
        if self.pool:
            return self.pool.pop()               # 池里有：直接拿，几乎不花时间
        return await make_sandbox()              # 池空了：现建

# ---- 负载器：并发跑几条「轨迹」 ----
async def run(tool, n):
    loop = asyncio.get_running_loop(); t0 = loop.time()
    recs = await asyncio.gather(*(tool.execute("print(1)") for _ in range(n)))
    print(f"{type(tool).__name__}: {recs[0]}  {n} 个调用用时 {loop.time()-t0:.2f}s")

async def main():
    await run(ToolA(), 3)
    b = ToolB(); await b.warmup(3)
    await run(b, 3)
    print(await ToolA().execute("error"))
asyncio.run(main())
