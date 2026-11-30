"""一批负载 + 一组工具 → calls.jsonl / summary.json。
例：PYTHONPATH=. third_party/verl/.venv/bin/python agentenv_bench/run_bench.py --group A --domain 127.0.0.1:18091 --n 4 --out artifacts/d12/A_ssd_n4
D13：加了 B 组（--group B --max-idle 8）和故障注入（--faults cfg.json）；负载器 fake_llm.py 没改。"""
import argparse, asyncio, json, os, subprocess, time
import urllib.request
from agentenv_bench.fake_llm import make_schedule, run_batch, summarize, pct

ROOTLESS = "unix:///run/user/%d/docker.sock" % os.getuid()


def _ids(rootless):
    env = dict(os.environ, DOCKER_HOST=ROOTLESS) if rootless else None
    out = subprocess.run(["docker", "ps", "-a", "--filter", "label=owner=agentenv", "--format", '{{.Label "opensandbox.io/id"}}'],
                         capture_output=True, text=True, env=env).stdout
    return out.split()


def leftover():
    return len(_ids(False)) + len(_ids(True))


def cleanup(domain):
    """按 label 找到我们自己的沙箱，走 server 的 DELETE 接口删掉（不直接 docker rm，让 server 状态一致）"""
    ids = _ids(domain.endswith(":18091"))
    key = os.environ.get("OPEN_SANDBOX_API_KEY", "")
    n = 0
    for sid in ids:
        req = urllib.request.Request(f"http://{domain}/v1/sandboxes/{sid}", method="DELETE",
                                     headers={"OPEN-SANDBOX-API-KEY": key})
        try:
            urllib.request.urlopen(req, timeout=60); n += 1
        except Exception as e:
            print("cleanup failed", sid, e)
    return n


def lat_stats(calls):
    s = {}
    for k in ("sandbox_create_s", "run_s", "destroy_s", "token_wait_s"):
        xs = [c[k] for c in calls if c.get(k) is not None]
        s[f"{k}_p50"], s[f"{k}_p99"] = pct(xs, 50), pct(xs, 99)
    return s


def split_summary(calls, wall):
    """正常 / 故障分开：
    - 轨迹级：clean_traj = 一次注入都没有的轨迹；faulted_traj = 至少一次调用被注入
    - 调用级：normal_calls = injected 为空；按注入类型分别统计"""
    by_traj = {}
    for c in calls:
        by_traj.setdefault(c["traj_id"], []).append(c)
    clean = [c for cs in by_traj.values() if not any(x.get("injected") for x in cs) for c in cs]
    faulted = [c for cs in by_traj.values() if any(x.get("injected") for x in cs) for c in cs]
    out = {"clean_traj": summarize(clean, wall, len({c["traj_id"] for c in clean})) if clean else None,
           "faulted_traj": summarize(faulted, wall, len({c["traj_id"] for c in faulted})) if faulted else None}
    normal = [c for c in calls if not c.get("injected")]
    out["normal_calls"] = dict(summarize(normal, wall, 0), **lat_stats(normal)) if normal else None
    kinds = sorted({k for c in calls for k in (c.get("injected") or [])})
    out["by_kind"] = {}
    for k in kinds:
        cs = [c for c in calls if k in (c.get("injected") or [])]
        d = dict(summarize(cs, wall, 0), **lat_stats(cs))
        d["retried"] = sum(1 for c in cs if c.get("retried"))
        d["exit_codes"] = sorted({str(c.get("exit_code")) for c in cs})
        out["by_kind"][k] = d
    for d in [out["normal_calls"], *out["by_kind"].values()]:
        if d:                                     # 调用级统计里轨迹相关的字段没有意义，去掉
            for f in ("n_traj", "effective_traj", "effective_traj_per_s", "wall_s"):
                d.pop(f, None)
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="A"); ap.add_argument("--domain", default="127.0.0.1:18090")
    ap.add_argument("--n", type=int, default=4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=None, help="小规模试跑：每条轨迹最多几轮")
    ap.add_argument("--max-idle", type=int, default=8, help="B 组池子大小")
    ap.add_argument("--faults", default=None, help="故障配置 json（agentenv_bench/faults.py: FaultConfig）")
    ap.add_argument("--request-timeout", type=float, default=30.0, help="SDK 管理 API 的 HTTP 请求超时（默认 30 s = SDK 默认）")
    ap.add_argument("--infra-retries", type=int, default=1, help="infra_error 重试次数（0 = 不重试）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=0, help="C 组 create 令牌上限（0 = 不用令牌，直通）")
    ap.add_argument("--token-key", default="agentenv:c:create", help="C 组令牌在 Redis 里的 key（跨进程共用同一个才是全局）")
    ap.add_argument("--deadline", type=float, default=0, help="C 组每次调用的截止时间，秒（0 = 不设）")
    a = ap.parse_args()
    sched = make_schedule(a.n, a.seed)
    if a.max_turns:
        for tr in sched: tr["turns"] = tr["turns"][:a.max_turns]

    from agentenv_bench import faults
    fcfg = faults.FaultConfig.from_json(a.faults) if a.faults else faults.FaultConfig()
    sched, plan = faults.make_plan(sched, fcfg)
    resource = faults.sandbox_resource(fcfg)

    if a.group == "A":
        from agentenv_bench.tool_a import make_a_tool
        tool = make_a_tool(a.domain, resource=resource, request_timeout=a.request_timeout, infra_retries=a.infra_retries)
    elif a.group == "B":
        from agentenv_bench.tool_b import make_b_tool
        tool = make_b_tool(a.domain, max_idle=a.max_idle, resource=resource, request_timeout=a.request_timeout, infra_retries=a.infra_retries)
    elif a.group == "C":
        from agentenv_layer.layer import make_c_tool
        tool = make_c_tool(a.domain, max_idle=a.max_idle, resource=resource, request_timeout=a.request_timeout, infra_retries=a.infra_retries,
                           tokens=a.tokens, token_key=a.token_key, deadline=a.deadline)
    else:
        raise SystemExit(f"group {a.group} 还没实现")
    if fcfg.enabled:
        tool.tool.hooks = faults.FaultHooks(fcfg)
        tool = faults.wrap(tool, plan, fcfg)

    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/schedule.jsonl", "w") as f:
        for tr in sched: f.write(json.dumps(tr) + "\n")
    if fcfg.enabled:
        json.dump({"config": fcfg.to_dict(), "plan": [{"traj_id": t, "turn": n, "kinds": k} for (t, n), k in sorted(plan.items())]},
                  open(f"{a.out}/fault_plan.json", "w"), ensure_ascii=False, indent=1)

    extra = {}
    if a.group in ("B", "C"):
        extra["pool_warmup_s"] = await tool.tool.start()      # 预热单独报告，不算进墙钟
        extra["max_idle"] = a.max_idle
    load = os.getloadavg()[0]
    t_wall0 = time.time()
    try:
        calls, wall = await run_batch(sched, tool)
    finally:
        if a.group in ("B", "C"):
            t0 = time.monotonic()
            extra["pool_close_released_idle"] = await tool.tool.close()
            extra["pool_close_s"] = round(time.monotonic() - t0, 3)
    with open(f"{a.out}/calls.jsonl", "w") as f:
        for c in calls: f.write(json.dumps(c, ensure_ascii=False) + "\n")
    s = summarize(calls, wall, a.n)
    s.update(lat_stats(calls))
    if a.group in ("B", "C"):
        fp = [c.get("from_pool") for c in calls if c.get("from_pool") is not None]
        s["from_pool_ratio"] = round(sum(fp) / len(fp), 4) if fp else None
    s.update(extra)
    if fcfg.enabled:
        s["faults"] = fcfg.to_dict()
        s["n_injected_calls"] = sum(1 for c in calls if c.get("injected"))
        s["split"] = split_summary(calls, wall)
    await asyncio.sleep(3)                                     # 给 server 端收尾的 destroy 一点时间
    s.update(request_timeout=a.request_timeout, infra_retries=a.infra_retries, t_start_wall=t_wall0)
    if a.group == "C":
        s.update(tokens=a.tokens, token_key=a.token_key, deadline=a.deadline)
    s.update(group=a.group, domain=a.domain, seed=a.seed, loadavg_1m_before=round(load, 2),
             loadavg_1m_after=round(os.getloadavg()[0], 2), leftover_containers=leftover(),
             note="单次运行，不是最终结果")
    if s["leftover_containers"]:
        s["leftover_cleaned"] = cleanup(a.domain)
        s["leftover_after_cleanup"] = leftover()
    json.dump(s, open(f"{a.out}/summary.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(s, ensure_ascii=False))

asyncio.run(main())
