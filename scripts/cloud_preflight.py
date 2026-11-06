#!/usr/bin/env python3
"""Read-only cloud inventory. A pass is preliminary, not workload acceptance."""
import argparse
import datetime
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess


def command(argv):
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=15)
        return {"ok": result.returncode == 0, "output": result.stdout.strip(),
                "error": result.stderr.strip(), "exit_code": result.returncode}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["gpu", "sandbox"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    probes = {"linux": {"ok": platform.system() == "Linux"},
              "git": command(["git", "--version"]),
              "uv": command(["uv", "--version"])}
    if args.profile == "gpu":
        probes["gpu"] = command([
            "nvidia-smi", "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader,nounits"])
        rows = probes["gpu"].get("output", "").splitlines()
        # The selected upstream lock uses CUDA 13. Driver R580+ is a preliminary gate.
        probes["driver_r580_or_newer"] = {"ok": bool(rows) and all(
            int(row.split(",")[1].strip().split(".")[0]) >= 580 for row in rows
        )}
    else:
        probes["docker"] = command(["docker", "info", "--format",
            '{{json .SecurityOptions}} {{.CgroupVersion}} {{.Driver}}'])
    memory = Path("/proc/meminfo")
    report = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "profile": args.profile,
        "system": platform.system(), "architecture": platform.machine(),
        "kernel": platform.release(), "cpu_count": os.cpu_count(),
        "disk_free_gib": round(shutil.disk_usage(Path.cwd()).free / 2**30, 1),
        "memory": memory.read_text().splitlines()[:3] if memory.exists() else [],
        "inside_docker_hint": Path("/.dockerenv").exists(),
        "checks": probes,
        "preliminary_pass": all(value["ok"] for value in probes.values()),
        "not_verified": ["dependency downloads", "GPU kernels / training",
                         "Docker container launch / isolation", "host administration rights"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["preliminary_pass"] else 1)


if __name__ == "__main__":
    main()
