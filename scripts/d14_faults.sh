#!/usr/bin/env bash
# D14 第 4 步：C 组四种故障各一次 + burst 压力（tokens 2, deadline 1）。SSD，16 轨迹 × 3 轮
set -u
cd ~/AgentEnv && source .env.osb
export OUTROOT=artifacts/d14
source scripts/d13/lib.sh
C="--group C --domain 127.0.0.1:18091 --seed 0 --n 16 --max-turns 3 --max-idle 8"
for k in create_fail slow oom burst; do
  wait_load 1.5
  batch $OUTROOT/C_fault_$k $C --tokens 8 --deadline 10 --faults configs/faults/d13_only_$k.json
done
wait_load 1.5
batch $OUTROOT/C_fault_burst_tok2_dl1 $C --tokens 2 --deadline 1 --faults configs/faults/d13_only_burst.json
log "=== D14 faults DONE"
