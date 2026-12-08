"""TCP forwarder for the Mac E4 containers: inside their shared network namespace, 127.0.0.1:<port>
for the 406 master and Sentinels leads to host.docker.internal:<port>, where the Mac tunnel's -L
forwards continue to 406. Usage: python e4_forward.py 6394 26391 26392
"""

import asyncio
import sys

UPSTREAM = "host.docker.internal"


async def pipe(reader, writer):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except ConnectionError:
        pass
    finally:
        writer.close()


async def serve(port):
    async def handle(reader, writer):
        try:
            upstream_reader, upstream_writer = await asyncio.open_connection(UPSTREAM, port)
        except OSError:
            writer.close()
            return
        await asyncio.gather(pipe(reader, upstream_writer), pipe(upstream_reader, writer))

    server = await asyncio.start_server(handle, "127.0.0.1", port)
    async with server:
        await server.serve_forever()


async def main(ports):
    await asyncio.gather(*(serve(int(port)) for port in ports))


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
