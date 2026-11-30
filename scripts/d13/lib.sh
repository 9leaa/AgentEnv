# D13 补实验公共函数（source 使用）。依赖：cd ~/AgentEnv && source .env.osb 已做。
export PYTHONPATH=.
PY=third_party/verl/.venv/bin/python
ROOTLESS_DH="unix:///run/user/$(id -u)/docker.sock"
OUTROOT=${OUTROOT:-artifacts/d13b}
mkdir -p $OUTROOT
PROG=$OUTROOT/progress.txt

log() { echo "$(date -Is) $*" | tee -a $PROG; }

n_leftover() {
  echo $(( $(docker ps -aq --filter label=owner=agentenv | wc -l) + $(DOCKER_HOST=$ROOTLESS_DH docker ps -aq --filter label=owner=agentenv | wc -l) ))
}

# 等 1 分钟 loadavg 回落到阈值以下（阈值 = 开跑前基线 + 0.5），最多等 600 s；超时就记一笔继续
wait_load() {
  local thr=$1 t0=$(date +%s) l
  while :; do
    l=$(cut -d' ' -f1 /proc/loadavg)
    awk "BEGIN{exit !($l <= $thr)}" && { log "load ok $l <= $thr (waited $(( $(date +%s)-t0 ))s)"; return 0; }
    if (( $(date +%s) - t0 > 600 )); then log "WARN wait_load timeout load=$l thr=$thr"; return 1; fi
    sleep 5
  done
}

# 跑一批：$1=输出目录，其余参数原样传给 run_bench.py；同时采 vmstat / iostat（sda + nvme）
batch() {
  local out=$1; shift
  mkdir -p $out
  local lo=$(n_leftover)
  if [ "$lo" != 0 ]; then log "WARN leftover=$lo before $out, cleaning"; bash scripts/d13/cleanup.sh ssd >/dev/null; bash scripts/d13/cleanup.sh hdd >/dev/null; fi
  vmstat -t 1 > $out/vmstat.txt 2>&1 & local VM=$!
  iostat -x -t sda nvme0n1 1 > $out/iostat.txt 2>&1 & local IO=$!
  log "start $out load=$(cut -d' ' -f1 /proc/loadavg) args=$*"
  $PY agentenv_bench/run_bench.py "$@" --out $out > $out.log 2>&1
  local rc=$?
  kill $VM $IO 2>/dev/null; wait $VM $IO 2>/dev/null
  log "end $out rc=$rc leftover_after=$(n_leftover) $(python3 -c "import json;s=json.load(open('$out/summary.json'));print('wall',s['wall_s'],'eff',s['effective_traj'],s['status_ratio'])" 2>/dev/null)"
  if [ "$(n_leftover)" != 0 ]; then bash scripts/d13/cleanup.sh ssd >/dev/null; bash scripts/d13/cleanup.sh hdd >/dev/null; log "cleaned, leftover=$(n_leftover)"; fi
}
