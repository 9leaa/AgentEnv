from dataclasses import dataclass


@dataclass(frozen=True)
class Keys:
    prefix: str = "agentenv:sched"

    @property
    def calls(self) -> str:
        return f"{self.prefix}:calls"

    @property
    def loads(self) -> str:
        return f"{self.prefix}:backend:load"

    def session(self, traj_id: str) -> str:
        return f"{self.prefix}:sess:{traj_id}"

    def result(self, call_id: str) -> str:
        return f"{self.prefix}:res:{call_id}"

    def wait(self, call_id: str) -> str:
        return f"{self.prefix}:wait:{call_id}"
