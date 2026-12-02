import asyncio
import os
from uuid import uuid4

import redis.asyncio as redis

from agentenv_sched.keys import Keys
from agentenv_sched.ring import HashRing
from agentenv_sched.sessions import Sessions


async def main():
    backends = {"1", "2", "3"}
    keys = Keys(f"agentenv:sched:test:{uuid4().hex}")
    traj_ids = [f"trajectory-{i}" for i in range(17)]
    url = os.getenv("AGENTENV_SCHED_REDIS_URL", "redis://127.0.0.1:6390/0")
    async with redis.from_url(url, decode_responses=True) as client:
        store = Sessions(client, keys, HashRing(backends))
        try:
            reservations = await asyncio.gather(*(store.reserve(traj_ids[0], backends) for _ in range(24)))
            winners = [backend for backend in reservations if backend is not None]
            assert len(winners) == 1, reservations
            backend = winners[0]
            assert await client.hgetall(keys.loads) == {backend: "1"}
            assert await store.get(traj_ids[0]) == {"backend": backend, "state": "Creating", "epoch": "1"}
            await store.activate(traj_ids[0], "sandbox", "context")
            assert (await store.get(traj_ids[0]))["state"] == "Active"

            await asyncio.gather(*(store.reserve(traj, backends) for traj in traj_ids[1:]))
            loads = {name: int(load) for name, load in (await client.hgetall(keys.loads)).items()}
            assert set(loads) == backends and sum(loads.values()) == 17 and max(loads.values()) <= 8, loads
            print(f"24 concurrent reservations of one trajectory: 1 winner; 17 total reservations: {loads}")
        finally:
            await asyncio.gather(*(store.release(traj) for traj in traj_ids))
            assert not await client.exists(keys.loads)


if __name__ == "__main__":
    asyncio.run(main())
