"""Isolation tiers: backends declare what they can do, trajectories declare what they need.

A pool is the set of backends whose tier equals the trajectory's tier and whose capabilities cover
its flags. Placement and recovery stay inside the pool; a trajectory that allows it may move to a
stronger tier when its own pool has no eligible backend, never to a weaker one. With no capability
declared, every backend is plain runc and every trajectory needs runc, so single-pool runs behave
as before. Design: docs/2026-12-09-多隔离等级后端设计.md.
"""

from dataclasses import dataclass

TIERS = ("runc", "gvisor", "microvm")
RANK = {tier: rank for rank, tier in enumerate(TIERS)}
DEFAULT_POOL = "runc"


def _flag(value: str) -> bool:
    if value not in ("0", "1"):
        raise ValueError(f"expected 0 or 1, got {value!r}")
    return value == "1"


@dataclass(frozen=True)
class Capability:
    isolation: str = "runc"
    platform: str = ""  # gVisor platform (systrap, kvm): recorded, not used for routing
    network_policy: bool = False
    limits: bool = False

    def __post_init__(self):
        if self.isolation not in RANK:
            raise ValueError(f"unknown isolation tier {self.isolation!r}")

    @classmethod
    def parse(cls, text: str) -> "Capability":
        """Parse 'iso=gvisor,platform=kvm,net=0,lim=0'; omitted fields keep their defaults."""
        fields = {}
        for item in filter(None, text.split(",")):
            key, _, value = item.partition("=")
            if key == "iso":
                fields["isolation"] = value
            elif key == "platform":
                fields["platform"] = value
            elif key == "net":
                fields["network_policy"] = _flag(value)
            elif key == "lim":
                fields["limits"] = _flag(value)
            else:
                raise ValueError(f"unknown capability field {key!r}")
        return cls(**fields)


@dataclass(frozen=True)
class Requirement:
    isolation: str = "runc"
    network_policy: bool = False
    limits: bool = False
    allow_upgrade: bool = False

    def __post_init__(self):
        if self.isolation not in RANK:
            raise ValueError(f"unknown isolation tier {self.isolation!r}")

    @property
    def pool(self) -> str:
        """Stream and metrics key: the tier plus the flags that narrow it."""
        return self.isolation + ("+net" if self.network_policy else "") + ("+lim" if self.limits else "")

    def encode(self) -> str:
        """Wire form carried by every call of a trajectory; '' is the default requirement."""
        text = self.pool + ("+up" if self.allow_upgrade else "")
        return "" if text == DEFAULT_POOL else text

    @classmethod
    def decode(cls, text: str) -> "Requirement":
        if not text:
            return cls()
        tier, *flags = text.split("+")
        unknown = set(flags) - {"net", "lim", "up"}
        if unknown:
            raise ValueError(f"unknown requirement flags {sorted(unknown)}")
        return cls(tier, "net" in flags, "lim" in flags, "up" in flags)

    def covered_by(self, capability: Capability) -> bool:
        return ((capability.network_policy or not self.network_policy)
                and (capability.limits or not self.limits))


class Placement:
    def __init__(self, capabilities: dict[str, Capability]):
        self.capabilities = capabilities

    def capability(self, backend: str) -> Capability:
        return self.capabilities.get(backend, Capability())

    def candidates(self, requirement: Requirement, eligible) -> tuple[list[str], bool]:
        """Backends this trajectory may use now, and whether they come from a stronger tier.

        Returns its own pool when any eligible backend is in it. Otherwise, if the trajectory allows
        an upgrade, the nearest stronger tier with an eligible backend that covers its flags.
        """
        covered = [b for b in eligible if requirement.covered_by(self.capability(b))]
        own = [b for b in covered if self.capability(b).isolation == requirement.isolation]
        if own or not requirement.allow_upgrade:
            return own, False
        for tier in TIERS[RANK[requirement.isolation] + 1:]:
            stronger = [b for b in covered if self.capability(b).isolation == tier]
            if stronger:
                return stronger, True
        return [], False
