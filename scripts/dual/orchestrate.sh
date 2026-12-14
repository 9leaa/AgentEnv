#!/usr/bin/env bash
# Run on the Mac: make sure the Mac backend and tunnel are up, then start the dual-node matrix on 406
# in tmux session agentenv-sched-dual. Parts: E0, E1a, E1b (default all). Follow it with:
#   ssh 406-campus tmux capture-pane -pt agentenv-sched-dual
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
# Tunnel mode follows the parts: E3 needs the port offset for Toxiproxy, E4 the Redis forwards.
mode=normal
for part in "$@"; do
  case "${part%%:*}" in E3) mode=e3 ;; E4) mode=e4 ;; esac   # parts may carry a repeat count, e.g. E4:3
done
want_offset=0; [[ $mode == e3 ]] && want_offset=10000
have_offset=$(cat "$STATE/tunnel.offset" 2>/dev/null || echo 0)
have_e4=off; [[ -f "$STATE/tunnel.e4" ]] && have_e4=on
want_e4=off; [[ $mode == e4 ]] && want_e4=on
if [[ $want_offset != "$have_offset" || $want_e4 != "$have_e4" ]]; then
  if [[ $want_offset == 0 ]]; then rm -f "$STATE/tunnel.offset"; else echo "$want_offset" >"$STATE/tunnel.offset"; fi
  if [[ $want_e4 == on ]]; then touch "$STATE/tunnel.e4"; else rm -f "$STATE/tunnel.e4"; fi
  kill "$(cat "$STATE/tunnel-ssh.pid")" 2>/dev/null || true   # the loop reconnects with the new forwards
  sleep 3
  echo "tunnel mode -> $mode"
fi
if [[ $mode == e3 ]]; then
  start_server
  ssh -o BatchMode=yes "$REMOTE" "curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:28195/health" >/dev/null
else
  bash "$ROOT/scripts/dual/mac_up.sh"
fi
parts=${*:-E0 E1a E1b}
ssh -o BatchMode=yes "$REMOTE" "tmux has-session -t =agentenv-sched-dual 2>/dev/null && { echo 'agentenv-sched-dual already running' >&2; exit 1; };
  tmux new-session -d -s agentenv-sched-dual -c ~/AgentEnv \
    \"E4_EXTRA='${E4_EXTRA:-}' CHAOS_EXTRA='${CHAOS_EXTRA:-}' TRAJECTORIES='${TRAJECTORIES:-24}' E3_LEVELS='${E3_LEVELS:-}' bash scripts/dual/run_dual_matrix.sh $parts 2>&1 | tee -a /data/agentenv-ssd/agentenv-sched/dual-last.log\""
echo "started agentenv-sched-dual on $REMOTE (parts: $parts)"
