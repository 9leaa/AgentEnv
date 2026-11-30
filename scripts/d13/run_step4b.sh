#!/usr/bin/env bash
# D13 步骤 4b（oom 新状态后重跑）：SSD 上 A/B 带故障各跑一次 N=64，同一份故障配置 configs/faults/d13_mixed.json（seed 1），调度表 seed 0
set -u
cd ~/AgentEnv && source .env.osb
export PYTHONPATH=.
B="third_party/verl/.venv/bin/python agentenv_bench/run_bench.py --domain 127.0.0.1:18091 --seed 0 --n 64 --max-idle 16 --faults configs/faults/d13_mixed.json"
O=artifacts/d13/step4_oom
mkdir -p $O
for g in A B; do
  echo "$(date -Is) start $g load=$(cut -d" " -f1 /proc/loadavg)" >> $O/progress.txt
  $B --group $g --out $O/${g}_ssd_n64_faults > $O/${g}_ssd_n64_faults.log 2>&1
  echo "$(date -Is) end $g exit=$?" >> $O/progress.txt
  sleep 30
done
echo DONE >> $O/progress.txt
