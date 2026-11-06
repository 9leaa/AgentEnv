#!/usr/bin/env python3
"""Fetch the reviewed verl commit on Linux, or check an existing checkout."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def git(target, *args):
    return subprocess.check_output(
        ["git", "-C", str(target), *args], text=True
    ).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Read-only version check")
    args = parser.parse_args()
    source = json.loads((ROOT / "configs/verl-source.json").read_text())
    target = ROOT / "third_party/verl"
    if not target.exists():
        if args.check:
            raise SystemExit("verl checkout missing; run prepare_verl.py on the cloud host")
        if platform.system() != "Linux":
            raise SystemExit("Source preparation is intended for the Linux cloud host")
        target.mkdir(parents=True)
        git(target, "init")
        git(target, "remote", "add", "origin", source["repository"])
        git(target, "fetch", "--depth", "1", "origin", source["commit"])
        git(target, "checkout", "--detach", "FETCH_HEAD")
    if git(target, "rev-parse", "HEAD") != source["commit"]:
        raise SystemExit("verl commit differs from manifest; existing files were not changed")
    if git(target, "status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("verl has tracked modifications; inspect them before proceeding")
    for filename, expected in source["sha256"].items():
        actual = hashlib.sha256((target / filename).read_bytes()).hexdigest()
        if actual != expected:
            raise SystemExit(f"Checksum mismatch: {filename}")
    print(f"Verified source and lock: {source['commit']}")


if __name__ == "__main__":
    main()
