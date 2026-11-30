"""阶段 2：把每次 create 拆成 server 内部各步骤的耗时。
用法：python3 d11_phase.py <create.jsonl> <server.log>"""
import json
import re
import sys
from collections import defaultdict

recs = {}                                              # 沙箱 id -> 阶段 1 的记录
for line in open(sys.argv[1]):
    r = json.loads(line)
    recs[r["id"]] = r

# server 日志里每个步骤一行，形如：
# ... sandbox=<id> | action=create sandbox container | duration=6635.41   （单位 ms）
pat = re.compile(r"sandbox=([0-9a-f-]{36}) \| action=(.+?) \| duration=([\d.]+)")
steps = defaultdict(dict)                              # 沙箱 id -> {步骤名: 秒}
for line in open(sys.argv[2], errors="ignore"):
    m = pat.search(line)
    if m and m.group(1) in recs:
        sid, action, ms = m.group(1), m.group(2), float(m.group(3))
        steps[sid][action] = steps[sid].get(action, 0) + ms / 1000

CREATE_STEPS = ["create sandbox container", "start sandbox container"]   # 两个主要步骤
DELETE_STEPS = {"kill sandbox container", "remove sandbox container"}    # 删除阶段，不算进 create


def p50(xs):
    xs = sorted(xs)
    return xs[(len(xs) + 1) // 2 - 1]                  # nearest-rank 中位数


by_c = defaultdict(list)
for sid, r in recs.items():
    by_c[r["c"]].append(sid)

print(f"{'c':>2} {'n':>3} {'客户端create':>11} {'docker create':>13} {'docker start':>12} {'server其他':>9} {'server合计':>9} {'server之外':>9}")
for c in sorted(by_c):
    ids = by_c[c]
    total = [recs[i]["create_s"] for i in ids]
    dc = [steps[i].get(CREATE_STEPS[0], 0) for i in ids]
    ds = [steps[i].get(CREATE_STEPS[1], 0) for i in ids]
    srv = [sum(v for k, v in steps[i].items() if k not in DELETE_STEPS) for i in ids]
    other = [s - a - b for s, a, b in zip(srv, dc, ds)]
    outside = [t - s for t, s in zip(total, srv)]
    print(f"{c:>2} {len(ids):>3} {p50(total):>11.2f} {p50(dc):>13.2f} {p50(ds):>12.2f} {p50(other):>9.2f} {p50(srv):>9.2f} {p50(outside):>9.2f}")
