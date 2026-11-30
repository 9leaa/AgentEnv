"""D13 补实验分析。用法：python3 agentenv_bench/analyze_d13b.py artifacts/d13b [P1 P2 P3a P3b P3c P4]
结果打印并写 artifacts/d13b/analysis_<part>.json。只用标准库（统计检验另用 verl venv 的 scipy，如可用）。"""
import collections, glob, json, math, os, re, statistics, sys
from datetime import datetime, timezone

ROOT = sys.argv[1]
PARTS = sys.argv[2:] or ["P1", "P2", "P3a", "P3b", "P3c", "P4"]
SSD_LOG = "/data/agentenv-ssd/osb/server.log"
HDD_LOG = os.path.expanduser("~/AgentEnv/artifacts/osb/server.log")


def pct(xs, p):
    xs = sorted(xs)
    return xs[max(1, math.ceil(p / 100 * len(xs))) - 1] if xs else None


def load(d):
    s = json.load(open(f"{d}/summary.json"))
    cs = [json.loads(l) for l in open(f"{d}/calls.jsonl")]
    return s, cs


def msd(xs):
    return {"n": len(xs), "mean": round(statistics.mean(xs), 3), "sd": round(statistics.stdev(xs), 3) if len(xs) > 1 else None,
            "min": min(xs), "max": max(xs), "values": xs}


def _betacf(a, b, x):
    # Numerical Recipes 连分式，求正则化不完全 beta 函数用
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300); h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300; h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d; d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c if abs(1 + aa / c) > 1e-300 else 1e-300
        de = d * c; h *= de
        if abs(de - 1) < 1e-12:
            break
    return h


def _ibeta(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return bt * _betacf(a, b, x) / a
    return 1 - bt * _betacf(b, a, 1 - x) / b


def welch(a, b):
    """Welch t 检验（双侧），纯 Python；p = I_{df/(df+t^2)}(df/2, 1/2)"""
    va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
    t = (statistics.mean(a) - statistics.mean(b)) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    p = _ibeta(df / 2, 0.5, df / (df + t * t))
    return {"t": round(t, 3), "df": round(df, 2), "p_two_sided": round(p, 5)}


def dump(name, obj):
    json.dump(obj, open(f"{ROOT}/analysis_{name}.json", "w"), ensure_ascii=False, indent=1, default=str)
    print(f"===== {name}\n" + json.dumps(obj, ensure_ascii=False, indent=1, default=str))


# ---------- server 日志：每个沙箱的 create 区间（第一条动作开始 → start 结束）、remove 区间 ----------
TS = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\+0800 .*sandbox=([0-9a-f-]{36}) \| action=([a-z ]+?) \| duration=([\d.]+)")


def server_intervals(path, t0, t1):
    per = collections.defaultdict(list)
    with open(path, errors="replace") as f:
        for l in f:
            m = TS.search(l)
            if not m:
                continue
            end = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp() - 8 * 3600
            if end < t0 - 60 or end > t1 + 60:
                continue
            per[m.group(2)].append((end - float(m.group(4)) / 1000, end, m.group(3).strip()))
    out = {}
    for sid, ev in per.items():
        ev.sort()
        st = [e for e in ev if e[2] == "start sandbox container"]
        rm = [e for e in ev if e[2] in ("kill sandbox container", "remove sandbox container")]
        out[sid] = {"create": (ev[0][0], st[0][1]) if st else None,
                    "remove": (min(e[0] for e in rm), max(e[1] for e in rm)) if rm else None}
    return out


def timeline(d, log):
    """按秒统计在途操作数：warmup_create（池子补货）、direct_create（调用方现建 / A 组 create）、destroy（客户端 destroy）"""
    s, cs = load(d)
    t0 = s["t_start_wall"]; t1 = t0 + s["wall_s"]
    srv = server_intervals(log, t0, t1)
    direct_ids = {c["sandbox_id"] for c in cs if c.get("sandbox_id") and c.get("from_pool") is not True}
    iv = {"warmup_create": [], "direct_create": [], "destroy": []}
    for sid, x in srv.items():
        if x["create"] and x["create"][1] >= t0 and x["create"][0] <= t1:
            iv["direct_create" if sid in direct_ids else "warmup_create"].append(x["create"])
    for c in cs:
        if c.get("t_destroy0") and c.get("t_destroy1"):
            iv["destroy"].append((c["t_destroy0"], c["t_destroy1"]))
    secs = range(int(t0), int(t1) + 1)
    def inflight(lst, t):
        return sum(1 for a, b in lst if a <= t + 0.5 <= b)
    series = {k: [inflight(v, t) for t in secs] for k, v in iv.items()}
    # 每次现建：期间平均有多少个别的 Docker 操作在途
    conc = []
    for c in cs:
        if c.get("from_pool") is True or not c.get("t_create0"):
            continue
        a, b = c["t_create0"], c["t_create1"]
        ts = [t for t in secs if a <= t + 0.5 <= b]
        if ts:
            tot = [sum(series[k][t - int(t0)] for k in series) for t in ts]
            conc.append((round(statistics.mean(tot), 2), c["sandbox_create_s"]))
    xs = [x for x, _ in conc]; ys = [y for _, y in conc]
    corr = None
    if len(xs) > 2 and statistics.pstdev(xs) > 0 and statistics.pstdev(ys) > 0:
        corr = round(statistics.correlation(xs, ys), 3)
    return {"dir": d, "n_server_sandboxes": len(srv),
            "count": {k: len(v) for k, v in iv.items()},
            "inflight_mean": {k: round(statistics.mean(v), 2) for k, v in series.items()},
            "inflight_max": {k: max(v) for k, v in series.items()},
            "inflight_total_mean": round(statistics.mean([sum(series[k][i] for k in series) for i in range(len(secs))]), 2),
            "direct_create_s_p50": pct(ys, 50), "direct_create_ops_during_mean": round(statistics.mean(xs), 2) if xs else None,
            "corr_ops_during_vs_create_s": corr}


if "P1" in PARTS:
    res = {}
    for cfg in ("A_n16", "B_n16", "A_n64", "B_n64"):
        ds = sorted(glob.glob(f"{ROOT}/P1/{cfg}_r*"))
        S = [load(d)[0] for d in ds if os.path.exists(f"{d}/summary.json")]
        res[cfg] = {"wall_s": msd([s["wall_s"] for s in S]), "eff_per_s": msd([s["effective_traj_per_s"] for s in S]),
                    "create_p50": msd([s["sandbox_create_s_p50"] for s in S]), "call_p50": msd([s["call_s_p50"] for s in S]),
                    "ok_ratio": [s["status_ratio"].get("ok") for s in S], "loadavg_before": [s["loadavg_1m_before"] for s in S],
                    "leftover": [s["leftover_containers"] for s in S],
                    "from_pool": [s.get("from_pool_ratio") for s in S]}
    for n in ("16", "64"):
        a, b = res[f"A_n{n}"]["wall_s"]["values"], res[f"B_n{n}"]["wall_s"]["values"]
        res[f"welch_wall_A_vs_B_n{n}"] = welch(a, b)
        res[f"B_minus_A_mean_rel_n{n}"] = round((statistics.mean(b) - statistics.mean(a)) / statistics.mean(a), 4)
    dump("P1", res)

if "P2" in PARTS:
    res = {}
    for d in sorted(glob.glob(f"{ROOT}/P2/*_r*")):
        if not os.path.exists(f"{d}/summary.json"):
            continue
        s, cs = load(d)
        name = os.path.basename(d)
        k = next(iter(s["split"]["by_kind"]), None)
        bk = s["split"]["by_kind"].get(k, {})
        res[name] = {"wall_s": s["wall_s"], "eff": s["effective_traj"], "status": s["status_ratio"], "n_injected": s["n_injected_calls"],
                     "injected_status": bk.get("status_ratio"), "injected_call_p50_p99": [bk.get("call_s_p50"), bk.get("call_s_p99")],
                     "injected_run_p50_p99": [bk.get("run_s_p50"), bk.get("run_s_p99")], "injected_retried": bk.get("retried"),
                     "normal_call_p50_p99": [s["split"]["normal_calls"]["call_s_p50"], s["split"]["normal_calls"]["call_s_p99"]],
                     "normal_status": s["split"]["normal_calls"]["status_ratio"],
                     "from_pool": s.get("from_pool_ratio"), "loadavg_before": s["loadavg_1m_before"], "leftover": s["leftover_containers"]}
        if k == "burst" and "from_pool_ratio" in s:
            b = [c for c in cs if "burst" in (c.get("injected") or [])]
            res[name]["burst_from_pool"] = f"{sum(1 for c in b if c.get('from_pool'))}/{len(b)}"
    dump("P2", res)

if "P3a" in PARTS:
    res = {"B0": {}, "timeline": []}
    S = [load(d)[0] for d in sorted(glob.glob(f"{ROOT}/P3a/B0_n64_r*/"))]
    res["B0"] = {"wall_s": msd([s["wall_s"] for s in S]), "create_p50": msd([s["sandbox_create_s_p50"] for s in S]),
                 "destroy_p50": msd([s["destroy_s_p50"] for s in S]), "from_pool": [s.get("from_pool_ratio") for s in S]}
    for d in sorted(glob.glob(f"{ROOT}/P1/A_n64_r*/")) + sorted(glob.glob(f"{ROOT}/P1/B_n64_r*/")) + sorted(glob.glob(f"{ROOT}/P3a/B0_n64_r*/")):
        try:
            res["timeline"].append(timeline(d, SSD_LOG))
        except Exception as e:
            res["timeline"].append({"dir": d, "error": repr(e)[:200]})
    dump("P3a", res)

if "P3b" in PARTS:
    res = {}
    for f in ("P3b_swapctrl_idle.txt", "P3b_swapctrl_load.txt"):
        p = f"{ROOT}/{f}"
        if not os.path.exists(p):
            continue
        recs = [json.loads(l) for l in open(p) if l.startswith("{")]
        res[f] = {v: {"n": sum(1 for r in recs if r["variant"] == v),
                      "run_s": sorted(r.get("run_s") for r in recs if r["variant"] == v and r.get("run_s") is not None),
                      "oom_kill_pos": sum(1 for r in recs if r["variant"] == v and (r.get("oom_kill") or 0) > 0),
                      "swap_max": sorted({r.get("swap_max") for r in recs if r["variant"] == v}),
                      "swap_peak": sorted({r.get("swap_peak") for r in recs if r["variant"] == v}),
                      "errors": [r.get("error") for r in recs if r["variant"] == v and r.get("error")]} for v in ("on", "off")}
    # P2 oom-only 批次：OOM 调用期间 vs 其余时间的 vmstat so（swap-out，KiB/s）和 sda 写入
    for d in sorted(glob.glob(f"{ROOT}/P2/*_oom_r*")) + sorted(glob.glob(f"{ROOT}/P2/*_create_fail_r1")):
        if not os.path.exists(f"{d}/summary.json"):
            continue
        s, cs = load(d)
        win = [(c["t_run0"], c["t_run1"]) for c in cs if "oom" in (c.get("injected") or []) and c.get("t_run0")]
        vm = []
        for l in open(f"{d}/vmstat.txt"):
            p = l.split()
            if len(p) >= 19 and p[0].isdigit():
                t = datetime.strptime(p[-2] + " " + p[-1], "%Y-%m-%d %H:%M:%S").timestamp()
                vm.append((t, int(p[6]), int(p[7])))           # si, so
        io = []
        cur_t = None
        for l in open(f"{d}/iostat.txt"):
            m = re.match(r"(\d\d/\d\d/\d{4} \d\d:\d\d:\d\d [AP]M)", l.strip())
            if m:
                cur_t = datetime.strptime(m.group(1), "%m/%d/%Y %I:%M:%S %p").timestamp(); continue
            p = l.split()
            if p and p[0] == "sda" and cur_t:
                io.append((cur_t, float(p[8]), float(p[-1])))  # wkB/s 列位置见 header；%util 最后一列
        t0 = s["t_start_wall"]; t1 = t0 + s["wall_s"]
        def inwin(t):
            return any(a - 1 <= t <= b + 1 for a, b in win)
        so_in = [x[2] for x in vm if t0 <= x[0] <= t1 and inwin(x[0])]
        so_out = [x[2] for x in vm if t0 <= x[0] <= t1 and not inwin(x[0])]
        w_in = [x[1] for x in io if t0 <= x[0] <= t1 and inwin(x[0])]
        w_out = [x[1] for x in io if t0 <= x[0] <= t1 and not inwin(x[0])]
        res[os.path.basename(d)] = {"n_oom_calls": len(win), "secs_in_oom_windows": len(so_in), "secs_other": len(so_out),
                                    "so_kBps_mean_in": round(statistics.mean(so_in), 1) if so_in else None,
                                    "so_kBps_mean_other": round(statistics.mean(so_out), 1) if so_out else None,
                                    "sda_wkBps_mean_in": round(statistics.mean(w_in), 1) if w_in else None,
                                    "sda_wkBps_mean_other": round(statistics.mean(w_out), 1) if w_out else None,
                                    "so_total_kB": sum(x[2] for x in vm if t0 <= x[0] <= t1)}
    dump("P3b", res)

if "P3c" in PARTS:
    res = {}
    d = f"{ROOT}/P3c_hdd_A_n16_rt120_noretry"
    if os.path.exists(f"{d}/summary.json"):
        s, cs = load(d)
        res["summary"] = {k: s[k] for k in ("wall_s", "effective_traj", "status_ratio", "call_s_p50", "call_s_p99", "sandbox_create_s_p50",
                                             "sandbox_create_s_p99", "destroy_s_p50", "leftover_containers") if k in s}
        res["errors"] = collections.Counter((c.get("error") or "")[:80] for c in cs if c["status"] != "ok").most_common(5)
        ev = [l.split() for l in open(f"{ROOT}/P3c_docker_events.txt") if l.strip()]
        res["docker_events"] = collections.Counter(e[2] for e in ev if len(e) > 2).most_common()
        exp, kill = {}, {}
        for e in ev:
            if len(e) >= 5 and e[2] == "create": exp[e[3]] = e[4]
            if len(e) >= 4 and e[2] == "kill": kill.setdefault(e[3], int(e[0]) / 1e9)
        client_destroy_ids = {c.get("sandbox_id") for c in cs}
        diffs = []
        for sid, tk in kill.items():
            if sid in exp and exp[sid] not in ("<no", "<no value>"):
                try:
                    te = datetime.fromisoformat(exp[sid]).timestamp(); diffs.append((round(tk - te, 1), sid in client_destroy_ids))
                except Exception:
                    pass
        res["kill_minus_expires_s(client_destroyed?)"] = sorted(diffs)
        log = open(f"{ROOT}/P3c_server_log_slice.txt", errors="replace").read().splitlines()
        started = {m.group(2) for l in log for m in [TS.search(l)] if m and m.group(3).strip() == "start sandbox container"}
        res["server_started"] = len(started)
        res["client_attempts"] = len(cs)
        res["sda_util_mean"] = None
        u = [float(l.split()[-1]) for l in open(f"{d}/iostat.txt") if l.split() and l.split()[0] == "sda"][1:]
        if u: res["sda_util_mean"] = round(statistics.mean(u), 1)
    p = f"{ROOT}/P3c_ttl_ssd/ttl.jsonl"
    if os.path.exists(p):
        res["ttl_ssd"] = [json.loads(l) for l in open(p)]
    dump("P3c", res)

if "P4" in PARTS:
    d = f"{ROOT}/P4/B_hdd_n16"
    if os.path.exists(f"{d}/summary.json"):
        s, cs = load(d)
        dump("P4", {k: s.get(k) for k in ("wall_s", "effective_traj", "status_ratio", "call_s_p50", "call_s_p99", "sandbox_create_s_p50",
                                          "sandbox_create_s_p99", "destroy_s_p50", "destroy_s_p99", "from_pool_ratio", "pool_warmup_s",
                                          "leftover_containers", "leftover_cleaned", "loadavg_1m_before")}
             | {"errors": collections.Counter((c.get("error") or "")[:80] for c in cs if c["status"] != "ok").most_common(5)})
