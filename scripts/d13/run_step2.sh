#!/usr/bin/env bash
# D13 步骤 2：SSD（18091）上 A/B 交替跑正式规模，正常场景，seed 0（和 D12 同一份调度表）
set -u
cd ~/AgentEnv && source .env.osb
export PYTHONPATH=.
B="third_party/verl/.venv/bin/python agentenv_bench/run_bench.py --domain 127.0.0.1:18091 --seed 0"
O=artifacts/d13/step2
mkdir -p $O
for spec in "A 16 8" "B 16 8" "A 64 16" "B 64 16"; do
  set -- $spec
  tag=${1}_ssd_n$2
  echo "$(date -Is) start $tag leftover=$(python3 -c 'print(0)')" >> $O/progress.txt
  $B --group $1 --n $2 --max-idle $3 --out $O/$tag > $O/$tag.log 2>&1
  echo "$(date -Is) end $tag exit=$?" >> $O/progress.txt
  sleep 10
done
echo DONE >> $O/progress.txt
