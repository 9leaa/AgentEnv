"""Summarise vLLM tuning runs: python3 scripts/vllm_tune_summary.py artifacts/vllm_tune [first_step=2]

Per run dir: mean/std of timing_s/gen and timing_s/step over steps >= first_step, gen share, peak GPU memory
(nvidia-smi, whole card), startup = arrival of the step-1 log line minus step-1 duration (Ray batches worker
logs, so +-~10 s), wall = whole script incl. config resolve and teardown, overhead = wall - sum(all step times), OOM flag.
"""
import csv, datetime as dt, glob, os, re, statistics as st, sys

root = sys.argv[1]
first = int(sys.argv[2]) if len(sys.argv) > 2 else 2
print("run\tsteps\tgen_mean\tgen_std\tstep_mean\tstep_std\tgen_share\tpeak_mem_MiB\tstartup_s\twall_s\toverhead_s\toom\texit")
for d in sorted(glob.glob(f"{root}/*/")):
    logs = glob.glob(d + "gpu-train-*.log")
    if not logs:
        continue
    text = open(logs[0], errors="ignore").read()
    rows = {}
    for m in re.finditer(r"step:(\d+) - (.*)", text):
        kv = dict(re.findall(r"(\S+):(-?[0-9.e+-]+)", m.group(2)))
        rows[int(m.group(1))] = kv
    sel = [rows[s] for s in sorted(rows) if s >= first]
    gen = [float(r["timing_s/gen"]) for r in sel]
    step = [float(r["timing_s/step"]) for r in sel]
    sd = lambda x: st.stdev(x) if len(x) > 1 else float("nan")
    mem = []
    for f in glob.glob(d + "nvsmi-*.csv"):
        for r in csv.reader(open(f)):
            m = re.match(r"\s*(\d+) MiB", r[2]) if len(r) > 2 else None
            if m:
                mem.append(int(m.group(1)))
    startup = float("nan")
    for f in glob.glob(d + "stamps-*.tsv"):
        for line in open(f):
            t, _, msg = line.partition("\t")
            if "step:1 " in msg and 1 in rows:
                startup = float(t) - float(rows[1]["timing_s/step"])
                break
    wall = float("nan")
    st_parts = open(d + "status").read().split() if os.path.exists(d + "status") else []
    if st_parts[:1] == ["EXIT"]:
        start = dt.datetime.strptime(st_parts[2][:16], "%Y%m%dT%H%M%SZ")
        end = dt.datetime.strptime(" ".join(st_parts[3:5]), "%Y-%m-%d %H:%M:%S") - dt.timedelta(hours=8)  # server is CST
        wall = (end - start).total_seconds()
    overhead = wall - sum(float(r["timing_s/step"]) for r in rows.values())
    oom = bool(re.search(r"OutOfMemoryError|CUDA out of memory", text))
    status = st_parts[1] if st_parts else "?"
    g, s = (st.mean(gen), st.mean(step)) if gen else (float("nan"), float("nan"))
    print(f"{os.path.basename(d.rstrip('/'))}\t{len(sel)}\t{g:.3f}\t{sd(gen):.3f}\t{s:.3f}\t{sd(step):.3f}\t"
          f"{g / s:.1%}\t{max(mem) if mem else 'nan'}\t{startup:.1f}\t{wall:.0f}\t{overhead:.0f}\t{oom}\t{status}")
