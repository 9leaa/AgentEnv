from dataclasses import dataclass


@dataclass(frozen=True)
class Keys:
    prefix: str = "agentenv:sched"

    @property
    def calls(self) -> str:
        return f"{self.prefix}:calls"

    def calls_for(self, pool: str) -> str:
        """Stream of one isolation pool; the default pool keeps the original key."""
        return self.calls if pool in ("", "runc") else f"{self.calls}:{pool}"

    @property
    def loads(self) -> str:
        return f"{self.prefix}:backend:load"

    @property
    def dlq(self) -> str:
        return f"{self.calls}:dlq"

    def trajectory(self, traj_id: str) -> str:
        return f"{self.prefix}:trajectory:{traj_id}"

    def requests(self, traj_id: str) -> str:
        return f"{self.trajectory(traj_id)}:requests"

    def request(self, call_id: str) -> str:
        return f"{self.prefix}:req:{call_id}"

    def inflight(self, call_id: str) -> str:
        return f"{self.prefix}:inflight:{call_id}"

    def journal(self, traj_id: str) -> str:
        return f"{self.session(traj_id)}:log"

    def health(self, backend: str) -> str:
        return f"{self.prefix}:backend:{backend}:alive"

    def tokens(self, backend: str) -> str:
        return f"{self.prefix}:tokens:{backend}"

    @property
    def token_fence(self) -> str:
        return f"{self.prefix}:tokens:fence"

    def spares(self, backend: str) -> str:
        return f"{self.prefix}:spares:{backend}"

    def live(self, backend: str) -> str:
        """ZSET of sandboxes that exist on backend (agentenv_sched.live): holder -> expiry ms."""
        return f"{self.prefix}:live:{backend}"

    def creating(self, backend: str) -> str:
        """ZSET of session creates in flight on backend: owner -> expiry ms (a crashed creator ages out)."""
        return f"{self.prefix}:creating:{backend}"

    @property
    def orphans(self) -> str:
        return f"{self.prefix}:sandbox:orphans"

    def session(self, traj_id: str) -> str:
        return f"{self.prefix}:sess:{traj_id}"

    def result(self, call_id: str) -> str:
        return f"{self.prefix}:res:{call_id}"

    def wait(self, call_id: str) -> str:
        return f"{self.prefix}:wait:{call_id}"
