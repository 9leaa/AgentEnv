#!/usr/bin/env bash
# D15 + D16 夜间批量（2026-11-15）。在 tmux agentenv-d15d16 里跑：bash scripts/run_d15_d16.sh
# D15：A/B/C × {nofault, mixed}，SSD N=64，seed 0 → 6 次
# D16：seed 0/1/2 × {nofault, mixed, create_fail, slow, oom, burst} × A/B/C，SSD N=64（seed 在最外层，A/B/C 交替）
#      然后 HDD N=16 对照：seed 0/1/2 × {nofault, mixed} × A/B/C
# 每次运行相互独立：失败只记录、继续；每次前后按 label owner=agentenv 走 server DELETE 清残留（lib.sh batch）。
# C 组：tokens SSD 8 / HDD 2；每次运行用独立的 token key，结束后只删我们自己的 key。
# 截止时间（C 组 --deadline，每次调用）= 2 × 同盘 A/B nofault seed0 墙钟中位数（未验证的取值，见 deadline_*.txt）
set -u
cd ~/AgentEnv && source .env.osb
export OUTROOT=artifacts/d15
source scripts/d13/lib.sh
mkdir -p artifacts/d15 artifacts/d16/faults
STATUS=artifacts/d16/STATUS
FAILS=artifacts/d16/failed_runs.txt
SKIPS=artifacts/d16/skipped_runs.txt
: > $FAILS; : > $SKIPS
echo RUNNING > $STATUS
FINISHED=0
trap '[ $FINISHED = 1 ] || echo "FAILED (driver exited early, see progress.txt)" > $STATUS' EXIT
T0=$(date +%s)
BUDGET_S=$((8*3600))
PYBIN=third_party/verl/.venv/bin/python
REDIS="docker exec agentenv-redis redis-cli -p 6379"

over_budget() { (( $(date +%s) - T0 > BUDGET_S )); }

# 一次运行：$1=输出目录 $2=超时秒，其余参数给 run_bench.py
run1() {
  local out=$1 to=$2; shift 2
  if over_budget; then echo "$out" >> $SKIPS; log "SKIP (over budget) $out"; return; fi
  if [ -f $out/summary.json ]; then log "exists, skip $out"; return; fi
  wait_load 1.5
  PY="timeout $to $PYBIN"
  batch $out "$@"
  if [ ! -f $out/summary.json ]; then echo "$out" >> $FAILS; log "FAILED $out (no summary.json, see $out.log)"; fi
}

# C 组一次运行结束后删掉自己的 token key（只删本次的）
drop_key() { $REDIS DEL "$1" >/dev/null 2>&1; }

# C 的 --deadline 是「每次调用」的截止时间（layer.execute 开始计时），所以从单次调用耗时算：
# deadline = 2 × p50(t_run1 − t_create0)，取同盘 B 组 nofault seed0 的 calls.jsonl（= 取沙箱 + 执行；C 组的令牌等待落在这段里），向上取到 0.1 s
# （2026-11-15 coordinator 修正：之前用 2 × 批墙钟 = 124.8 s 是错的；当时还没有任何 C 组 run 用过 124.8）
calc_deadline() {   # $1=A目录(不用，只记录) $2=B目录 $3=回退值 $4=记录文件
  python3 - "$1" "$2" "$3" "$4" <<'EOF'
import json, sys, math
a, b, fb, rec = sys.argv[1:]
xs = []
try:
    for l in open(f"{b}/calls.jsonl"):
        c = json.loads(l)
        if c.get("t_run1") and c.get("t_create0"):
            xs.append(c["t_run1"] - c["t_create0"])
except Exception:
    pass
xs.sort()
p50 = xs[max(1, math.ceil(0.5 * len(xs))) - 1] if xs else None
dl = math.ceil(2 * p50 * 10) / 10 if xs else float(fb)
open(rec, "w").write(json.dumps({"deadline_s": dl, "per_call_p50_s": p50, "n_calls": len(xs), "src": f"{b}/calls.jsonl",
    "fallback_used": not xs, "rule": "ceil0.1(2 x p50(t_run1 - t_create0)) of B nofault seed0, nearest-rank",
    "superseded": "2 x median batch wall = 124.8 s (错误口径，未被任何 C run 使用)",
    "note": "未验证的取值（设计文档 §6 [假设]）"}, ensure_ascii=False) + "\n")
print(dl)
EOF
}

# 按 seed 生成故障配置：fault seed = 调度 seed + 1（seed 0 与 configs/faults/d13_*.json 完全相同）
mkcfg() {   # $1=scenario $2=seed → 打印配置路径
  local src
  case $1 in mixed) src=configs/faults/d13_mixed.json ;; *) src=configs/faults/d13_only_$1.json ;; esac
  local dst=artifacts/d16/faults/$1_s$2.json
  python3 -c "import json;c=json.load(open('$src'));c['seed']=$2+1;json.dump(c,open('$dst','w'),indent=1)"
  echo $dst
}

# 截止时间扫描（2026-11-15 coordinator 转达的方案，用户尚未选择；可撤销）：
# C 组 nofault seed0 依次用候选 deadline 各跑一次（放在 deadline_sweep/，不进主矩阵），
# 选「backpressure 比例 = 0」的最小值；都不为 0 就用最大候选值。选中那次复制成主矩阵的 C nofault run。
# $1=盘 $2=N $3=tokens $4=记录文件 $5=主矩阵 C nofault 目录 $6=基础 deadline 记录(json) $7..=候选值；其余参数通过 SWEEP_ARGS
sweep_deadline() {
  local disk=$1 n=$2 tok=$3 rec=$4 main=$5 base=$6; shift 6
  local sw=artifacts/d15/deadline_sweep dl
  for dl in "$@"; do
    local K=agentenv:c:create:sweep_${disk}_dl$dl
    run1 $sw/C_${disk}_n${n}_nofault_s0_dl$dl 1800 --group C $SWEEP_ARGS --seed 0 --tokens $tok --deadline $dl --token-key $K >&2   # 日志走 stderr，stdout 只留选中的值
    drop_key $K
  done
  python3 - "$disk" "$n" "$rec" "$base" "$@" <<'EOF'
import json, sys, os
disk, n, rec, base, *cands = sys.argv[1:]
rows, chosen = [], None
for dl in cands:
    p = f"artifacts/d15/deadline_sweep/C_{disk}_n{n}_nofault_s0_dl{dl}/summary.json"
    if not os.path.exists(p):
        rows.append({"deadline_s": float(dl), "run": "FAILED(no summary)"}); continue
    s = json.load(open(p))
    bp = s["status_ratio"].get("backpressure", 0)
    rows.append({"deadline_s": float(dl), "wall_s": s["wall_s"], "effective_traj": s["effective_traj"],
                 "backpressure": bp, "status_ratio": s["status_ratio"], "dir": os.path.dirname(p)})
    if chosen is None and bp == 0:
        chosen = dl
fallback = chosen is None
if fallback:
    chosen = cands[-1]
b = json.loads(open(base).read()) if os.path.exists(base) else {}
json.dump({"deadline_s": float(chosen), "chosen_rule": "候选里 nofault backpressure=0 的最小值；都不为 0 则取最大候选值",
           "fallback_to_max": fallback, "sweep": rows, "base_2x_per_call_p50": b,
           "note": "未验证的取值；扫描用 seed0 单次运行，单次/非最终"},
          open(rec, "w"), ensure_ascii=False, indent=1)
print(chosen)
EOF
}

log "=== D15/D16 start, budget ${BUDGET_S}s"

# ---------- 预热 SSD thin 卷（D10/D11：首次写入慢） ----------
log "warm SSD thin volume (dd 50G)"
dd if=/dev/zero of=/data/agentenv-ssd/warm.bin bs=1M count=51200 oflag=direct status=none; rm -f /data/agentenv-ssd/warm.bin
log "warm done"

SSD="--domain 127.0.0.1:18091 --n 64 --max-idle 16"
HDD="--domain 127.0.0.1:18090 --n 16 --max-idle 8"

# ---------- D15 ----------
PROG=artifacts/d15/progress.txt
D=artifacts/d15
run1 $D/A_ssd_n64_nofault_s0 900 --group A $SSD --seed 0
run1 $D/B_ssd_n64_nofault_s0 900 --group B $SSD --seed 0
calc_deadline $D/A_ssd_n64_nofault_s0 $D/B_ssd_n64_nofault_s0 100 artifacts/d15/deadline_ssd_base.txt >/dev/null
SWEEP_ARGS="$SSD"
DL_SSD=$(sweep_deadline ssd 64 8 artifacts/d15/deadline_ssd.txt $D/C_ssd_n64_nofault_s0 artifacts/d15/deadline_ssd_base.txt 7.6 15 30 60)
log "SSD deadline (sweep) = $DL_SSD s ($(tr -d '\n' < artifacts/d15/deadline_ssd.txt | cut -c1-400))"
cp artifacts/d15/deadline_ssd.txt artifacts/d16/deadline_ssd.txt
# 主矩阵 C nofault seed0 = 选中那次扫描 run 的副本（同参数，不重复跑）
SRC=artifacts/d15/deadline_sweep/C_ssd_n64_nofault_s0_dl$DL_SSD
[ -f $SRC/summary.json ] && { cp -r $SRC $D/C_ssd_n64_nofault_s0; echo "copied from $SRC" > $D/C_ssd_n64_nofault_s0/COPIED_FROM; log "main C nofault = copy of $SRC"; }
for g in A B C; do
  X=""; [ $g = C ] && { K=agentenv:c:create:d15_mixed_s0; X="--tokens 8 --deadline $DL_SSD --token-key $K"; }
  run1 $D/${g}_ssd_n64_mixed_s0 900 --group $g $SSD --seed 0 --faults configs/faults/d13_mixed.json $X
  [ $g = C ] && drop_key $K
done
log "=== D15 done"

# ---------- D16 SSD ----------
PROG=artifacts/d16/progress.txt
D=artifacts/d16/ssd; mkdir -p $D
for s in 0 1 2; do
  for sc in nofault mixed create_fail slow oom burst; do
    F=""; [ $sc != nofault ] && F="--faults $(mkcfg $sc $s)"
    for g in A B C; do
      X=""; [ $g = C ] && { K=agentenv:c:create:d16_ssd_${sc}_s$s; X="--tokens 8 --deadline $DL_SSD --token-key $K"; }
      run1 $D/${g}_ssd_n64_${sc}_s$s 900 --group $g $SSD --seed $s $F $X
      [ $g = C ] && drop_key $K
    done
  done
done
log "=== D16 SSD done"

# ---------- D16 HDD N=16 对照 ----------
D=artifacts/d16/hdd; mkdir -p $D
DL_HDD=""
for s in 0 1 2; do
  for sc in nofault mixed; do
    F=""; [ $sc != nofault ] && F="--faults $(mkcfg $sc $s)"
    for g in A B C; do
      if [ $g = C ] && [ -z "$DL_HDD" ]; then
        B0=$(calc_deadline $D/A_hdd_n16_nofault_s0 $D/B_hdd_n16_nofault_s0 100 artifacts/d16/deadline_hdd_base.txt)
        C1=$(python3 -c "b=$B0;print(*[round(b*m,1) for m in (1,2,4,8)])")
        SWEEP_ARGS="$HDD"
        DL_HDD=$(sweep_deadline hdd 16 2 artifacts/d16/deadline_hdd.txt $D/C_hdd_n16_nofault_s0 artifacts/d16/deadline_hdd_base.txt $C1)
        log "HDD deadline (sweep $C1) = $DL_HDD s"
        SRC=artifacts/d15/deadline_sweep/C_hdd_n16_nofault_s0_dl$DL_HDD
        [ -f $SRC/summary.json ] && { cp -r $SRC $D/C_hdd_n16_nofault_s0; echo "copied from $SRC" > $D/C_hdd_n16_nofault_s0/COPIED_FROM; }
      fi
      X=""; [ $g = C ] && { K=agentenv:c:create:d16_hdd_${sc}_s$s; X="--tokens 2 --deadline $DL_HDD --token-key $K"; }
      run1 $D/${g}_hdd_n16_${sc}_s$s 1800 --group $g $HDD --seed $s $F $X
      [ $g = C ] && drop_key $K
    done
  done
done
log "=== D16 HDD done"

# ---------- 收尾检查 ----------
bash scripts/d13/cleanup.sh ssd >/dev/null; bash scripts/d13/cleanup.sh hdd >/dev/null
log "final leftover containers=$(n_leftover) redis our keys=$($REDIS --scan --pattern 'agentenv:c:*' | wc -l)"
$PYBIN scripts/d15_d16_aggregate.py > artifacts/d16/aggregate.log 2>&1; log "aggregate rc=$?"
FINISHED=1
echo "DONE fails=$(wc -l < $FAILS) skipped=$(wc -l < $SKIPS) elapsed=$(( $(date +%s)-T0 ))s" > $STATUS
log "=== ALL DONE $(cat $STATUS)"
