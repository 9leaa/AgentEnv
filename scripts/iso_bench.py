"""亮点④：runc / gVisor-systrap / gVisor-KVM（/ Kata）隔离开销对比（容器级）。

在 406 的测试用 rootless dockerd（docker-gv）上运行，三种 runtime 轮流交错执行，
避免时间漂移只落在某一组上。输出 JSONL（每次测量一行）和 p50 汇总。

用法：DOCKER_HOST=unix:///run/user/1003/docker-gv.sock python3 scripts/iso_bench.py --reps 20 --out artifacts/iso/run1
加 Kata（私有 rootful dockerd）：DOCKER_HOST=unix:///run/docker-agentenv.sock python3 scripts/iso_bench.py \
    --runtimes runc,runsc,runsc-kvm,kata --reps 20 --out artifacts/iso/run-kata
rootful 下进程属 root，PSS 和 KVM fd 读不到（记 0 / False），所以另记宿主 MemAvailable 的差值。
"""
import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

IMAGE = "python:3.12-slim"
RUNTIMES = ["runc", "runsc", "runsc-kvm"]

# 容器内基准：各自在容器里计时，只测执行本身，不含 docker exec 往返
CPU = "import time;t=time.perf_counter();s=0\nfor i in range(20_000_000): s+=i\nprint(time.perf_counter()-t)"
SYSCALL = ("import os,time;t=time.perf_counter()\n"
           "for _ in range(200_000): os.stat('/')\n"
           "print(time.perf_counter()-t)")
FILEIO = ("import os,time;os.makedirs('/tmp/b',exist_ok=True);d=b'x'*4096;t=time.perf_counter()\n"
          "for i in range(2000):\n"
          "  p=f'/tmp/b/{i}'\n"
          "  with open(p,'wb') as f: f.write(d)\n"
          "  with open(p,'rb') as f: f.read()\n"
          "  os.unlink(p)\n"
          "print(time.perf_counter()-t)")
IDLE = "import time; time.sleep(3600)"


def sh(*args, check=True):
    return subprocess.run(args, capture_output=True, text=True, check=check)


def timed(*args):
    t = time.perf_counter()
    sh(*args)
    return time.perf_counter() - t


def descendants(pid):
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        try:
            kids = Path(f"/proc/{p}/task/{p}/children").read_text().split()
        except OSError:
            continue
        for k in kids:
            out.append(int(k))
            todo.append(int(k))
    return out


def pss_kib(pid):
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Pss:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def shim_pid(cid):
    # containerd-shim 的命令行里带容器 id
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            cmd = (p / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        except OSError:
            continue
        if "containerd-shim" in cmd and cid in cmd:
            return int(p.name)
    return None


def uses_kvm(pids):
    for pid in pids:
        try:
            for fd in Path(f"/proc/{pid}/fd").iterdir():
                if "kvm" in os.readlink(fd):  # /dev/kvm 或 anon_inode:kvm-vm / kvm-vcpu
                    return True
        except OSError:
            continue
    return False


def memavail_kib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])
    return 0


def one_round(rt):
    rec = {"runtime": rt}
    rec["run_true_s"] = timed("docker", "run", "--rm", f"--runtime={rt}", IMAGE, "true")
    mem_before = memavail_kib()
    t = time.perf_counter()
    cid = sh("docker", "run", "-d", f"--runtime={rt}", IMAGE, "python3", "-c", IDLE).stdout.strip()
    rec["run_detached_s"] = time.perf_counter() - t
    try:
        time.sleep(1.0)  # 让 python 进入 sleep 后再量内存
        rec["memavail_delta_kib"] = mem_before - memavail_kib()
        shim = shim_pid(cid)
        procs = descendants(shim) if shim else []
        rec["pss_kib"] = sum(pss_kib(p) for p in procs)
        rec["nprocs"] = len(procs)
        rec["kvm_fd"] = uses_kvm(procs)
        rec["exec_true_s"] = statistics.median(timed("docker", "exec", cid, "true") for _ in range(5))
        for name, code in (("cpu_s", CPU), ("syscall_s", SYSCALL), ("fileio_s", FILEIO)):
            rec[name] = float(sh("docker", "exec", cid, "python3", "-c", code).stdout.strip())
    finally:
        sh("docker", "rm", "-f", cid, check=False)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runtimes", default=",".join(RUNTIMES))
    a = ap.parse_args()
    runtimes = a.runtimes.split(",")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with (out / "rounds.jsonl").open("w") as f:
        for i in range(a.reps):
            k = i % len(runtimes)
            order = runtimes[k:] + runtimes[:k]  # 轮换先后顺序
            for rt in order:
                r = one_round(rt)
                r["rep"] = i
                rows.append(r)
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(json.dumps(r), flush=True)
    keys = ["run_true_s", "run_detached_s", "exec_true_s", "cpu_s", "syscall_s", "fileio_s", "pss_kib",
            "memavail_delta_kib"]
    summary = {}
    for rt in runtimes:
        rs = [r for r in rows if r["runtime"] == rt]
        summary[rt] = {k: statistics.median(r[k] for r in rs) for k in keys}
        summary[rt]["kvm_fd_all"] = all(r["kvm_fd"] for r in rs)
        summary[rt]["n"] = len(rs)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
