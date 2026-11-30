"""Audit one execution-layer run (2026-11-25). Fails (non-zero exit) when the run cannot be used.
Usage: python scripts/audit_d25_layer.py <run dir> <direct|layer> <steps> <fault rate %> <driver log>
"""
from collections import Counter
import json
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean, median


def metric_series(log, name):
    return [float(x) for x in re.findall(rf"{re.escape(name)}:([0-9.]+)", log)]


def main(run, variant, steps, rate, log_path):
    run, steps, rate = Path(run), int(steps), float(rate)
    marker = (run / "status").read_text().split()
    assert marker[:2] == ["EXIT", "0"], f"run did not exit 0: {marker}"
    log = Path(log_path).read_text(errors="replace")

    rows = [json.loads(l) for l in (run / "tq_probe.jsonl").open()]
    train = [r for r in rows if r["partition"] == "train"]
    per_step = Counter(r["step"] for r in train)
    assert sorted(per_step) == list(range(1, steps + 1)) and set(per_step.values()) == {64}, dict(per_step)
    calls = [c for r in train for c in r["calls"]]
    status = Counter(c["status"] for c in calls)
    injected = sum("create_fail" in c.get("injected", ()) for c in calls)
    created = [c for c in calls if "t_create0" in c and not c.get("injected")]
    with_tokens = sum("token_wait_s" in c for c in created)
    from_pool = sum(bool(c.get("from_pool")) for c in created)
    backoff = sum("backoff_s" in c for c in calls)
    if variant == "layer":
        assert with_tokens == len(created) > 0, f"layer calls without token_wait_s: {with_tokens}/{len(created)}"
    elif variant == "pool":                       # SDK pool only: pool hits, but no layer fields
        assert from_pool > 0 and with_tokens == 0 and backoff == 0, "pool arm shows layer fields or no pool hits"
    else:
        assert with_tokens == 0 and from_pool == 0 and backoff == 0, "direct arm shows layer fields"
    if rate > 0:
        assert injected > 0, "no injected create failures"
    else:
        assert injected == 0, "injections in a 0% run"

    gen = metric_series(log, "timing_s/gen")
    step_t = metric_series(log, "timing_s/step")
    assert len(gen) == len(step_t) == steps, (len(gen), len(step_t))
    # 2 s polling would put every reading on one grid offset; with 0.05 s polling the offsets differ
    offsets = {round(g % 2.0, 1) for g in gen}
    if steps >= 3:
        assert len(offsets) > 1, f"timing_s/gen still on a 2 s grid: {gen}"

    docker = subprocess.run(["bash", "-c", "DOCKER_HOST=unix:///run/user/$(id -u)/docker.sock "
                             "docker ps -aq --filter label=owner=agentenv | wc -l"], capture_output=True, text=True)
    token_wait = sorted(c["token_wait_s"] for c in created if "token_wait_s" in c)
    run_s = sorted(c["run_s"] for c in calls if c.get("run_s") is not None)
    create_s = sorted(c["sandbox_create_s"] for c in calls if c.get("sandbox_create_s") is not None)
    print(json.dumps({
        "run": str(run), "variant": variant, "steps": steps, "fault_rate_pct": rate,
        "trajectories": len(train), "calls": len(calls), "status": dict(status), "injected_calls": injected,
        "invalid_trajectories": sum(any(c["status"] in ("infra_error", "backpressure") for c in r["calls"])
                                    for r in train),
        "layer": {"calls_with_token": with_tokens, "from_pool": from_pool, "backoff_calls": backoff,
                  "token_wait_p50": median(token_wait) if token_wait else None,
                  "token_wait_max": token_wait[-1] if token_wait else None},
        "sandbox_create_s_p50": median(create_s) if create_s else None, "run_s_p50": median(run_s) if run_s else None,
        "timing_s_gen": gen, "timing_s_step": step_t, "gen_mean": mean(gen), "step_mean": mean(step_t),
        "gen_offsets_mod_2s": sorted(offsets), "leftover_sandboxes": int(docker.stdout.strip() or -1),
    }, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:6])
