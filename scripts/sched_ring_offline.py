"""Compare consistent hashing configurations on deterministic simulated trajectories."""

import argparse
from collections import Counter
import json
from pathlib import Path

from agentenv_sched.ring import HashRing, hash_key


def compare(n_keys: int) -> dict:
    three = ("1", "2", "3")
    four = (*three, "4")
    keys = [f"trajectory-{i}" for i in range(n_keys)]
    result = {"keys": n_keys, "backends": 3, "epsilon": 0.25, "rows": []}
    modulo_moves = sum(three[(h := hash_key(key)) % 3] != four[h % 4] for key in keys)
    result["modulo_move_pct"] = 100 * modulo_moves / n_keys
    for virtual_nodes in (10, 50, 100, 200):
        ring, expanded = HashRing(three, virtual_nodes), HashRing(four, virtual_nodes)
        unbounded, bounded = Counter(), Counter()
        moves = 0
        for key in keys:
            home = ring.order(key, three)[0]
            unbounded[home] += 1
            bounded[ring.pick(key, bounded, three)] += 1
            moves += home != expanded.order(key, four)[0]
        result["rows"].append({
            "virtual_nodes": virtual_nodes,
            "unbounded": dict(sorted(unbounded.items())),
            "bounded": dict(sorted(bounded.items())),
            "max_over_mean": max(unbounded.values()) / (n_keys / 3),
            "bounded_max_over_mean": max(bounded.values()) / (n_keys / 3),
            "move_pct": 100 * moves / n_keys,
        })
    return result


def plot(result: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = result["rows"]
    labels = [str(row["virtual_nodes"]) for row in rows]
    positions = range(len(labels))
    fig, (load, moves) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
    load.plot(positions, [row["max_over_mean"] for row in rows], "o-", label="Hash ring")
    load.plot(positions, [row["bounded_max_over_mean"] for row in rows], "s-", label="With load bound")
    load.set(ylabel="Maximum / mean load", xlabel="Virtual nodes per backend", xticks=positions, xticklabels=labels)
    load.legend(frameon=False)
    moves.plot(positions, [row["move_pct"] for row in rows], "o-", label="Hash ring")
    moves.axhline(result["modulo_move_pct"], linestyle="--", color="#666666", label="Modulo")
    moves.set(ylabel="Remapped keys (%)", xlabel="Virtual nodes per backend", ylim=(0, 85),
              xticks=positions, xticklabels=labels)
    moves.legend(frameon=False)
    for axis in (load, moves):
        axis.grid(alpha=0.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys", type=int, default=100_000)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    if args.keys < 1:
        parser.error("--keys must be positive")
    report = compare(args.keys)
    if args.plot:
        plot(report, args.plot)
    print(json.dumps(report, indent=2))
