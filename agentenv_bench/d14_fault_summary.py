import json, math, collections


def pct(xs, p):
    xs = sorted(xs)
    return xs[max(1, math.ceil(p / 100 * len(xs))) - 1] if xs else None


for k in ["create_fail", "slow", "oom", "burst", "burst_tok2_dl1"]:
    d = f"artifacts/d14/C_fault_{k}"
    s = json.load(open(d + "/summary.json"))
    cs = [json.loads(l) for l in open(d + "/calls.jsonl")]
    inj = [c for c in cs if c.get("injected")]
    bo = [c["backoff_s"] for c in cs if "backoff_s" in c]
    print(f"== {k}: n_calls={s['n_calls']} wall={s['wall_s']} eff={s['effective_traj']}/{s['n_traj']} "
          f"status={s['status_ratio']} tokens={s.get('tokens')} deadline={s.get('deadline')} from_pool={s.get('from_pool_ratio')}")
    print(f"   token_wait p50/p99={s.get('token_wait_s_p50')}/{s.get('token_wait_s_p99')}  "
          f"retried={sum(1 for c in cs if c.get('retried'))}  backoff_s n={len(bo)} "
          f"min/max={min(bo) if bo else None}/{max(bo) if bo else None}")
    print(f"   injected={len(inj)} injected_status={dict(collections.Counter(c['status'] for c in inj))} "
          f"injected_run_s p50={pct([c['run_s'] for c in inj if c.get('run_s') is not None], 50)} "
          f"injected_retried={sum(1 for c in inj if c.get('retried'))}")
    if k.startswith("burst"):
        bp = [c for c in cs if c["status"] == "backpressure"]
        tws = sorted(c.get("token_wait_s") for c in bp)
        print(f"   backpressure n={len(bp)} retried={sum(1 for c in bp if c.get('retried'))} "
              f"token_wait min/max={tws[0] if tws else None}/{tws[-1] if tws else None} "
              f"call_s max={max([c['call_s'] for c in bp], default=None)} injected_in_bp={sum(1 for c in bp if c.get('injected'))}")
    if k == "oom":
        print("   oom calls:", sorted((c["status"], c.get("oom_kill"), c.get("run_s")) for c in inj))
    if k == "create_fail":
        print("   first_error sample:", next((c.get("first_error") for c in inj if c.get("first_error")), None))
    print(f"   leftover={s['leftover_containers']} cleaned={s.get('leftover_cleaned')}")
