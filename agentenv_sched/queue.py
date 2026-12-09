import hashlib
import json
from pathlib import Path

GROUP = "workers"
LUA = Path(__file__).with_name("lua")


class Queue:
    def __init__(self, redis, keys):
        self.keys = keys
        self.submit_script = self.script(redis, "submit")
        self.claim_script = self.script(redis, "claim")
        self.own_script = self.script(redis, "own")
        self.commit_script = self.script(redis, "commit")

    @staticmethod
    def script(redis, name):
        return redis.register_script((LUA / f"{name}.lua").read_text())

    async def submit(self, call, limit):
        fingerprint = hashlib.sha256(call.code.encode()).hexdigest()
        return await self.submit_script(
            keys=[self.keys.calls_for(call.pool), self.keys.request(call.call_id), self.keys.trajectory(call.traj_id),
                  self.keys.requests(call.traj_id)],
            args=[GROUP, limit, fingerprint, call.traj_id, call.turn, call.code, call.deadline_ms, call.call_id,
                  int(call.expect_stdout), call.req],
        )

    def claim_keys(self, call):
        return [
            self.keys.calls_for(call.pool), self.keys.request(call.call_id), self.keys.inflight(call.call_id),
            self.keys.trajectory(call.traj_id), self.keys.session(call.traj_id), self.keys.result(call.call_id),
        ]

    async def claim(self, call, message, owner, lease):
        return await self.claim_script(keys=self.claim_keys(call), args=[GROUP, message, owner, lease])

    async def own(self, call, owner, action, value):
        return await self.own_script(
            keys=[self.keys.request(call.call_id), self.keys.inflight(call.call_id), self.keys.session(call.traj_id)],
            args=[owner, action, value],
        )

    async def commit(self, call, message, owner, result, *, journal="", dead_letter="", blocked=""):
        return await self.commit_script(
            keys=[*self.claim_keys(call), self.keys.wait(call.call_id), self.keys.journal(call.traj_id), self.keys.dlq],
            args=[GROUP, message, owner, call.turn, json.dumps(result), journal, dead_letter, blocked],
        )
