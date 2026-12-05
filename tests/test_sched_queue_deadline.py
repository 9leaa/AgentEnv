"""Real Redis regression for a result delayed beyond the default socket timeout."""

import asyncio
import json
import os
from uuid import uuid4

import redis.asyncio as redis

from agentenv_sched.client import Call, Client, now_ms
from agentenv_sched.keys import Keys
from agentenv_sched.worker import ensure_group


async def main() -> None:
    url = os.getenv("AGENTENV_SCHED_REDIS_URL", "redis://127.0.0.1:6390/0")
    keys = Keys(f"agentenv:sched:test:{uuid4().hex}")
    delayed = Call("delayed", 1, "", now_ms() + 9000)
    wait_key = keys.wait(delayed.call_id)
    expected = {"call_id": delayed.call_id, "status": "ok", "stdout": "42"}
    async with (
        redis.from_url(url, decode_responses=True) as connection,
        redis.from_url(url, decode_responses=True, socket_timeout=None) as waiter,
    ):
        client = Client(connection, waiter, keys)
        await ensure_group(connection, keys)

        async def deliver_result() -> None:
            await asyncio.sleep(5.5)
            async with connection.pipeline(transaction=True) as transaction:
                transaction.set(keys.result(delayed.call_id), json.dumps(expected))
                transaction.hset(keys.request(delayed.call_id), "state", "done")
                transaction.lpush(wait_key, "ready")
                await transaction.execute()

        try:
            async with asyncio.TaskGroup() as group:
                result = group.create_task(client.submit(delayed))
                group.create_task(deliver_result())
            assert result.result() == expected

            missing = Call("missing", 1, "", now_ms() + 400)
            result = await asyncio.wait_for(client.submit(missing), timeout=2)
            assert result == {"call_id": missing.call_id, "status": "deadline_exceeded"}
            print("Delayed result at 5.5 s received; missing result stopped at the task deadline.")
        finally:
            await connection.unlink(*[key async for key in connection.scan_iter(match=f"{keys.prefix}:*")])


if __name__ == "__main__":
    asyncio.run(main())
