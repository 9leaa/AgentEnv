from __future__ import annotations

from bisect import bisect_left
from collections.abc import Collection, Mapping
from hashlib import blake2b
from math import ceil


def hash_key(key: str) -> int:
    return int.from_bytes(blake2b(key.encode(), digest_size=8).digest(), "big")


class HashRing:
    def __init__(self, backends: Collection[str], virtual_nodes: int = 200, epsilon: float = 0.25):
        if virtual_nodes < 1 or epsilon < 0:
            raise ValueError("virtual_nodes must be positive and epsilon must be nonnegative")
        self.epsilon = epsilon
        self.nodes = sorted(
            (hash_key(f"{backend}:{replica}"), backend)
            for backend in set(backends)
            for replica in range(virtual_nodes)
        )
        self.positions = [position for position, _ in self.nodes]

    def order(self, traj_id: str, healthy: Collection[str]) -> list[str]:
        remaining = set(healthy)
        if not remaining:
            return []
        start = bisect_left(self.positions, hash_key(traj_id))
        ordered = []
        for offset in range(len(self.nodes)):
            backend = self.nodes[(start + offset) % len(self.nodes)][1]
            if backend in remaining:
                ordered.append(backend)
                remaining.remove(backend)
                if not remaining:
                    break
        return ordered

    def pick(self, traj_id: str, loads: Mapping[str, int], healthy: Collection[str]) -> str | None:
        candidates = self.order(traj_id, healthy)
        if not candidates:
            return None
        # Same rule as create_session.lua: only the candidates' load counts.
        capacity = ceil((1 + self.epsilon) * (sum(loads.get(b, 0) for b in candidates) + 1) / len(candidates))
        return next((backend for backend in candidates if loads.get(backend, 0) < capacity), None)
