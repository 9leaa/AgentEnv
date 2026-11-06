#!/usr/bin/env bash
# 子进程参照批量：场景(normal/fault10) × 工具并发(4/16/64) × 种子，每次 1000 条 3 轮轨迹。
# CPU 实验，但先等指定 tmux 批次结束、GPU 空闲，避免与训练抢 CPU 影响计时。
# Usage: bash scripts/run_subproc_ref.sh ["42 43 44"] ["4 16 64"] [WAIT_LOG]
# Env: LLM_SLOTS（假 LLM 并发槽位，默认 64；非默认值时输出目录加 _l<N> 后缀）
set -uo pipefail
ROOT=~/AgentEnv
SEEDS=${1:-42 43 44}; CONCS=${2:-4 16 64}; WAIT_LOG=${3:-}
OUT=$ROOT/artifacts/subproc_ref
LLM_SLOTS=${LLM_SLOTS:-64}; SUF=""; [ $LLM_SLOTS != 64 ] && SUF=_l$LLM_SLOTS
PY=$ROOT/third_party/verl/.venv/bin/python
mkdir -p $OUT
if [ -n "$WAIT_LOG" ]; then
  until grep -q "ALL DONE" "$WAIT_LOG" 2>/dev/null; do sleep 30; done
fi
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do sleep 30; done
{ uname -a; lscpu | grep -E 'Model name|^CPU\(s\)'; free -g | head -2; $PY --version; } > $OUT/machine.txt
for SEED in $SEEDS; do
  for SC in normal fault10; do
    FR=0.0; [ $SC = fault10 ] && FR=0.1
    for C in $CONCS; do
      D=$OUT/${SC}_c${C}${SUF}_s$SEED
      echo "=== $SC c=$C llm=$LLM_SLOTS seed=$SEED $(date '+%F %T') load: $(cut -d' ' -f1-3 /proc/loadavg)"
      mkdir -p $D; cut -d' ' -f1-3 /proc/loadavg > $D/loadavg_start.txt
      $PY -I $ROOT/baselines/subprocess_ref.py --out $D --tasks 1000 --turns 3 \
        --tool-concurrency $C --llm-slots $LLM_SLOTS --timeout 2.0 --fault-rate $FR --seed $SEED
      sleep 3
    done
  done
done
echo "=== ALL DONE $(date '+%F %T')"
