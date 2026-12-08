#!/usr/bin/env bash
# Run on the Mac: make sure the Mac backend and tunnel are up, then start the dual-node matrix on 406
# in tmux session agentenv-sched-dual. Parts: E0, E1a, E1b (default all). Follow it with:
#   ssh 406-campus tmux capture-pane -pt agentenv-sched-dual
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
bash "$ROOT/scripts/dual/mac_up.sh"
parts=${*:-E0 E1a E1b}
ssh -o BatchMode=yes "$REMOTE" "tmux has-session -t =agentenv-sched-dual 2>/dev/null && { echo 'agentenv-sched-dual already running' >&2; exit 1; };
  tmux new-session -d -s agentenv-sched-dual -c ~/AgentEnv \
    \"bash scripts/dual/run_dual_matrix.sh $parts 2>&1 | tee -a /data/agentenv-ssd/agentenv-sched/dual-last.log\""
echo "started agentenv-sched-dual on $REMOTE (parts: $parts)"
