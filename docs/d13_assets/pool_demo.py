import asyncio, time, httpx
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import threading

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def do_GET(self):
        time.sleep(1.0)                      # 假装 server 处理 1 秒
        body = b"ok"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass

srv = ThreadingHTTPServer(("127.0.0.1", 18999), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()

async def run(max_conn, pool_timeout, n=6):
    limits = httpx.Limits(max_connections=max_conn, max_keepalive_connections=max_conn)
    timeout = httpx.Timeout(10.0, pool=pool_timeout)
    async with httpx.AsyncClient(limits=limits, timeout=timeout) as c:
        t0 = time.monotonic()
        async def one(i):
            try:
                await c.get("http://127.0.0.1:18999/")
                return f"{i}:{time.monotonic()-t0:.1f}s"
            except httpx.PoolTimeout:
                return f"{i}:PoolTimeout@{time.monotonic()-t0:.1f}s"
        r = await asyncio.gather(*(one(i) for i in range(n)))
        print(f"max_connections={max_conn}, pool={pool_timeout}: {r}")

async def main():
    await run(10, 5.0)
    await run(2, 5.0)
    await run(2, 1.5)
    await run(2, 0.5)
asyncio.run(main())
