"""D13 步骤 1 分析：机械盘 A 组 N=16 崩溃定位。
输入 artifacts/d13/step1_hdd_a_n16/{calls.jsonl, server_log_slice.txt, docker_events.txt, iostat.txt, loadavg.txt, meta.txt}
输出 analysis.json + 打印。用法：python3 agentenv_bench/analyze_step1.py artifacts/d13/step1_hdd_a_n16"""
import collections
import json
import re
import sys
from datetime import datetime

D = sys.argv[1]
calls = [json.loads(l) for l in open(f"{D}/calls.jsonl")]
out = {}

# 1) 客户端：按 status × 异常类链 × 抛出位置归类（首次尝试和重试分开）
def key(c, first):
    if first:
        if not c.get("retried"):
            return (c["status"] if c["status"] != "infra_error" else "infra_error", tuple(c.get("error_chain") or []), c.get("error_where"))
        return ("infra_error", tuple(c.get("first_error_chain") or []), c.get("first_error_where"))
    return (c["status"], tuple(c.get("error_chain") or []), c.get("error_where"))

out["attempt1"] = collections.Counter(str(key(c, True)) for c in calls).most_common()
out["final"] = collections.Counter(str(key(c, False)) for c in calls if True).most_common()
out["final_status"] = collections.Counter(c["status"] for c in calls)
fc = [c["first_create_s"] for c in calls if c.get("first_create_s") is not None]
out["first_attempt_create_s_minmax"] = [min(fc), max(fc)] if fc else None
out["destroy_errors"] = collections.Counter((c.get("destroy_error") or "")[:80] for c in calls if c.get("destroy_error")).most_common(5)
out["n_attempts_total"] = len(calls) + sum(1 for c in calls if c.get("retried"))

# 2) server 日志：HTTP 状态码、503 / limit、每个沙箱 server 端建容器总耗时
log = open(f"{D}/server_log_slice.txt", errors="replace").read().splitlines()
http = collections.Counter()
for l in log:
    m = re.search(r'"(GET|POST|DELETE) (/v1/sandboxes[^ ]*) HTTP/1.1" (\d+)', l)
    if m:
        path = re.sub(r"[0-9a-f-]{36}", "ID", m.group(2)).split("?")[0]
        path = re.sub(r"/endpoints/\d+", "/endpoints/PORT", path)
        http[f"{m.group(1)} {path} {m.group(3)}"] += 1
out["server_http"] = sorted(http.items())
out["server_503_or_limit_lines"] = [l[:300] for l in log if re.search(r'" 503|limit_concurrency|Too Many|429', l)][:10]
out["server_error_lines"] = [(i, l[:300]) for i, l in enumerate(log) if re.search(r"ERROR|Traceback|Exception", l)][:15]
# 每个 sandbox 的第一条和最后一条 docker_service 动作
TS = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\+0800 .*sandbox=([0-9a-f-]{36}) \| action=([a-z ]+?) \| duration=([\d.]+)")
per = collections.defaultdict(list)
for i, l in enumerate(log):
    m = TS.search(l)
    if m:
        per[m.group(2)].append((datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"), m.group(3).strip(), float(m.group(4)), i))
create_dur = {}
for sid, ev in per.items():
    acts = [e[1] for e in ev]
    if "create sandbox container" in acts and "start sandbox container" in acts:
        t_first = ev[0][0]; t_start = next(e[0] for e in ev if e[1] == "start sandbox container")
        create_dur[sid] = (t_start - t_first).total_seconds()
cd = sorted(create_dur.values())
out["server_sandboxes_started"] = len(cd)
out["server_create_to_start_s"] = {"p50": cd[len(cd) // 2] if cd else None, "max": cd[-1] if cd else None,
                                   "n_over_30s": sum(1 for x in cd if x > 30)}
dc = sorted(e[2] / 1000 for ev in per.values() for e in ev if e[1] == "create sandbox container")
ds = sorted(e[2] / 1000 for ev in per.values() for e in ev if e[1] == "start sandbox container")
out["docker_create_s"] = {"p50": dc[len(dc) // 2] if dc else None, "max": dc[-1] if dc else None}
out["docker_start_s"] = {"p50": ds[len(ds) // 2] if ds else None, "max": ds[-1] if ds else None}
killed = {sid for sid, ev in per.items() if any(e[1] == "remove sandbox container" for e in ev)}
out["server_sandboxes_removed"] = len(killed)

# 3) docker events
ev = [l.split() for l in open(f"{D}/docker_events.txt") if l.strip()]
out["docker_events"] = collections.Counter(f"{e[1]} {e[2]}" for e in ev if len(e) >= 3).most_common()
dies = collections.Counter(e[4] if len(e) > 4 else "?" for e in ev if len(e) >= 3 and e[2] == "die")
out["docker_die_exitcodes"] = dict(dies)

# 4) iostat sda %util 和负载
utils = []
for l in open(f"{D}/iostat.txt"):
    p = l.split()
    if p and p[0] == "sda":
        utils.append(float(p[-1]))
utils = utils[1:]                                           # 第一行是开机以来的平均
out["sda_util"] = {"mean": round(sum(utils) / len(utils), 1) if utils else None,
                   "frac_over_90": round(sum(1 for u in utils if u > 90) / len(utils), 2) if utils else None}
la = [float(l.split()[1]) for l in open(f"{D}/loadavg.txt") if len(l.split()) > 1]
out["loadavg_1m_max"] = max(la) if la else None
json.dump(out, open(f"{D}/analysis.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
