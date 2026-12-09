#!/bin/bash
# 亮点④ 加 Kata：在私有 rootful dockerd（docker-agentenv）上依次跑
#   1) 容器级 iso_bench.py：runc / runsc / runsc-kvm / kata 轮换先后，每种 --reps 轮
#   2) OSB 级 iso_osb_bench.py：分池 server r1(runc) g1(runsc) g2(runsc-kvm) k1(kata) 各跑一遍
# 两段串行，避免互相抢 CPU。用法（406，tmux 里）：bash scripts/pools/iso_kata_run.sh [输出目录] [reps]
set -uo pipefail
cd ~/AgentEnv
out=${1:-artifacts/iso/kata-$(date +%m%d-%H%M)}
reps=${2:-20}
mkdir -p "$out"
export DOCKER_HOST=unix:///run/docker-agentenv.sock
echo "start $(date -u +%FT%TZ) out=$out reps=$reps" | tee "$out/run.log"
python3 -u scripts/iso_bench.py --runtimes runc,runsc,runsc-kvm,kata --reps "$reps" --out "$out/container" \
  >>"$out/run.log" 2>&1
echo "container done $(date -u +%FT%TZ) rc=$?" | tee -a "$out/run.log"
for t in r1:18101:runc g1:18103:runsc g2:18104:runsc-kvm k1:18105:kata; do
  IFS=: read -r id port label <<<"$t"
  bash scripts/pools/osb.sh status "$id" 2>/dev/null | grep -q "^$id up" || bash scripts/pools/osb.sh start "$id" >>"$out/run.log" 2>&1
  .venv-osb/bin/python -u scripts/iso_osb_bench.py --port "$port" --label "$label" --out "$out/osb" \
    --reps "$reps" --burst 8 --bursts 3 >>"$out/run.log" 2>&1
  echo "osb $label done $(date -u +%FT%TZ) rc=$?" | tee -a "$out/run.log"
done
docker ps -a --format '{{.Names}} {{.Status}}' >"$out/leftover.txt"
echo "all done $(date -u +%FT%TZ)" | tee -a "$out/run.log"
