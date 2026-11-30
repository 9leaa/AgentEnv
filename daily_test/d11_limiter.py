import asyncio
import time
import collections

class ResizeableSemaphore:
    """能修改信号量的上限，接口和asyncio.Semaphore一样"""
    def __init__(self, n):
        """sem上限、已经被占的数量、排队的人（每人一个future）"""
        self._limit = n
        self._held = 0
        self._waiters = collections.deque()

    def _wake(self):
        """有空位就按顺序叫醒，名额给他"""
        while self._waiters and self._held < self._limit:
            fut = self._waiters.popleft()
            if not fut.done():
                self._held += 1
                fut.set_result(None)

    async def acquire(self):
        #有空位，也没人在他前面排队，直接获得信号量
        if self._held < self._limit and not self._waiters:
            self._held += 1
            return

        fut = asyncio.get_running_loop().create_future()
        self._waiters.append(fut)
        try:
            await fut
        except asyncio.CancelledError:
            if fut.done() and not fut.cancelled():
                #名额已经给我了，但我被取消了:则名额还回，并叫醒下一个
                self._held -= 1
                self._wake()
            else:
                #还没轮到我就被取消了：从队伍中出来
                try:
                    self._waiters.remove(fut)
                except ValueError:
                    pass
            raise

    def release(self):
        if self._held <= 0:
            raise ValueError("release() 次数多于 acquire()")
        self._held -= 1
        self._wake()

    def resize(self, n):
        #调大时直接调用wake， 调小时，等待占着的人自然release
        self._limit = n
        self._wake()

class Limiter:
    def __init__(self, max_concurrency, timeout, queue_timeout=None):
        self.sem = ResizeableSemaphore(max_concurrency)
        self.timeout = timeout
        self.running = 0
        self.peak = 0
        self.queue_timeout = queue_timeout

    def resize(self, n):
        self.sem.resize(n)
        
    async def run(self, name, fn, *args):
        rec = {"name": name, "status": None, "wait_s": None, "run_s": None, "result": None, "error": None}
        t0 = time.monotonic()

        #等待获取信号量
        try:
            async with asyncio.timeout(self.queue_timeout):
                await self.sem.acquire()
        except TimeoutError:
            rec["status"] = "rejected"
            rec["error"] = f"queue>{self.queue_timeout}s"
            rec["wait_s"] = round(time.monotonic() - t0, 3)
            return rec

        #拿到信号量，准备运行，且任何情况下都要还
        try:
            t1 = time.monotonic()
            rec["wait_s"] = round(t1 - t0, 3)
            self.running += 1
            self.peak = max(self.peak, self.running)

            try:
                async with asyncio.timeout(self.timeout):
                    rec["result"] = await fn(*args)
                rec["status"] = "ok"
            except TimeoutError:
                rec["status"] = "timeout"
                rec["error"] = f">{self.timeout}s"
            except Exception as e:
                rec["status"] = "error"
                rec["error"] = repr(e)
            finally:
                self.running -= 1
                rec["run_s"] = round(time.monotonic() - t1, 3)
        finally:
            self.sem.release()

        return rec

_bg_tasks = set()

async def use_sandbox(pool, d):
    sb = await pool.acquire()
    try:
        await asyncio.sleep(d)
        return f"{sb} done"
    finally:
        t = asyncio.create_task(pool.release(sb))
        _bg_tasks.add(t)
        t.add_done_callback(_bg_tasks.discard)
        await asyncio.shield(t)



if __name__ == "__main__":
    async def fake_tool(d, fail=False):
        await asyncio.sleep(d)
        if fail:
            raise ValueError("tool failed")
        return f"slept {d}"

    async def main():
        lim = Limiter(max_concurrency=3, timeout=0.5)
        t0 = time.monotonic()
        jobs = [(0.2, False), (0.2, False), (1.0, False), (0.2, True), (0.2, False),
                (0.2, False), (1.0, False), (0.2, False), (0.2, True), (0.2, False)]
        recs = await asyncio.gather(*[lim.run(f"j{i}", fake_tool, d, f) for i, (d, f) in enumerate(jobs)])

        for r in recs:
            print(r)
        print(f"wall={time.monotonic() - t0:0.2f}s peak={lim.peak} running={lim.running}")

    asyncio.run(main())
