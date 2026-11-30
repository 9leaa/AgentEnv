#!/usr/bin/env bash
# D13 补实验主脚本。用法：bash scripts/d13/run_d13b.sh P1 P2 P3 P4 P2more
# 结果在 artifacts/d13b/；进度在 artifacts/d13b/progress.txt
set -u
cd ~/AgentEnv && source .env.osb
source scripts/d13/lib.sh
SSD="--domain 127.0.0.1:18091 --seed 0"
HDD="--domain 127.0.0.1:18090 --seed 0"

BASE=$(cut -d' ' -f1 /proc/loadavg)
THR=$(awk "BEGIN{print $BASE + 0.5}")
log "=== run_d13b phases=$* baseline_load=$BASE thr=$THR"
dd if=/dev/zero of=/data/agentenv-ssd/warm.bin bs=1M count=51200 oflag=direct status=none; rm -f /data/agentenv-ssd/warm.bin
log "ssd warmed (50G dd)"

for phase in "$@"; do
case $phase in
P1)  # 正式规模重复：A/B × N16/N64 × 5 批，交替
  for r in 1 2 3 4 5; do
    for spec in "A 16 8" "B 16 8" "A 64 16" "B 64 16"; do
      set -- $spec
      wait_load $THR
      batch $OUTROOT/P1/${1}_n${2}_r$r $SSD --group $1 --n $2 --max-idle $3
    done
  done ;;
P2)  # 单故障分开注入：N=64，A/B × 4 种，第 1 轮
  for k in create_fail slow oom burst; do for g in A B; do
    wait_load $THR
    batch $OUTROOT/P2/${g}_${k}_r1 $SSD --group $g --n 64 --max-idle 16 --faults configs/faults/d13_only_$k.json
  done; done ;;
P2more)  # 单故障第 2、3 轮
  for r in 2 3; do for k in create_fail slow oom burst; do for g in A B; do
    wait_load $THR
    batch $OUTROOT/P2/${g}_${k}_r$r $SSD --group $g --n 64 --max-idle 16 --faults configs/faults/d13_only_$k.json
  done; done; done ;;
P3)  # (a) B max_idle=0 对照 ×3；(b) OOM swap 开/关对照（空闲 + 负载下）；(c) HDD 不重试 + 120 s 超时，TTL 核对
  for r in 1 2 3; do
    wait_load $THR
    batch $OUTROOT/P3a/B0_n64_r$r $SSD --group B --n 64 --max-idle 0
  done
  wait_load $THR
  $PY daily_test/d13_oom_swap_ctrl.py 127.0.0.1:18091 8 > $OUTROOT/P3b_swapctrl_idle.txt 2>&1
  log "P3b idle probe done"
  wait_load $THR
  vmstat -t 1 > $OUTROOT/P3b_load_vmstat.txt 2>&1 & VM=$!
  ( sleep 3; $PY daily_test/d13_oom_swap_ctrl.py 127.0.0.1:18091 8 > $OUTROOT/P3b_swapctrl_load.txt 2>&1 ) & PR=$!
  batch $OUTROOT/P3b_bgload_A_n64 $SSD --group A --n 64
  wait $PR; kill $VM; wait $VM 2>/dev/null
  log "P3b load probe done"
  bash scripts/d13/ttl_check.sh $OUTROOT/P3c_ttl_ssd
  wait_load $THR
  SLOG=artifacts/osb/server.log; O=$OUTROOT/P3c_hdd_A_n16_rt120_noretry
  echo "server_log_start_line=$(( $(wc -l < $SLOG) + 1 ))" > $OUTROOT/P3c_meta.txt
  docker events --filter label=owner=agentenv --format '{{.TimeNano}} {{.Type}} {{.Action}} {{index .Actor.Attributes "opensandbox.io/id"}} {{index .Actor.Attributes "opensandbox.io/expires-at"}} {{.Actor.Attributes.exitCode}}' > $OUTROOT/P3c_docker_events.txt 2>&1 & EV=$!
  batch $O $HDD --group A --n 16 --request-timeout 120 --infra-retries 0
  sleep 60
  kill $EV; wait $EV 2>/dev/null
  sed -n "$(cut -d= -f2 $OUTROOT/P3c_meta.txt),\$p" $SLOG > $OUTROOT/P3c_server_log_slice.txt
  log "P3c done" ;;
P4)  # 机械盘 B 组 N=16 一批；先看 sda 是否被别人占用
  U=$(iostat -x -y sda 10 1 | awk '$1=="sda"{print $NF}')
  log "P4 sda %util over 10s before run = $U"
  if awk "BEGIN{exit !($U > 30)}"; then log "P4 SKIPPED: sda busy ($U%)"; else
    wait_load $THR
    batch $OUTROOT/P4/B_hdd_n16 $HDD --group B --n 16 --max-idle 8
  fi ;;
esac
done
log "=== DONE $*"
