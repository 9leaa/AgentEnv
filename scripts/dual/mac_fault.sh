#!/usr/bin/env bash
# Inject one Mac-side fault and print the UTC millisecond timestamp of the injection.
#   kill_server      kill -9 the OpenSandbox server; sandbox containers keep running
#   stop_docker      docker stop every agentenv sandbox container of this server (backend machine down);
#                    Docker Desktop itself and unrelated containers are left alone
#   cut_tunnel [N]   stop the tunnel and its reconnect loop for N seconds (default 10), then resume
#   restore          restart the server if it is not running
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

kind=${1:-}
case "$kind" in
  kill_server)
    pid=$(server_pid)
    [[ -n "$pid" ]] || { echo "no OpenSandbox listener on $OSB_PORT" >&2; exit 1; }
    echo "fault=kill_server injected_at=$(utc_ms) epoch_ms=$(now_ms) pid=$pid"
    kill -9 "$pid"
    ;;
  stop_docker)
    ids=$(DOCKER_HOST=$MAC_DOCKER_HOST docker ps -q --filter label=purpose=agentenv-sched --filter label=opensandbox.io/id)
    echo "fault=stop_docker injected_at=$(utc_ms) epoch_ms=$(now_ms) containers=$(echo $ids | wc -w | tr -d ' ')"
    if [[ -n "$ids" ]]; then
      DOCKER_HOST=$MAC_DOCKER_HOST docker stop --time 0 $ids >/dev/null
    fi
    echo "stopped_at=$(utc_ms)"
    ;;
  cut_tunnel)
    seconds=${2:-10}
    touch "$STATE/tunnel.pause"
    echo "fault=cut_tunnel injected_at=$(utc_ms) epoch_ms=$(now_ms) seconds=$seconds"
    kill "$(cat "$STATE/tunnel-ssh.pid")" 2>/dev/null || true
    sleep "$seconds"
    rm -f "$STATE/tunnel.pause"
    echo "resumed_at=$(utc_ms)"
    ;;
  restore)
    if [[ -z "$(server_pid)" ]] || ! local_health; then
      start_server
      echo "restored=server at=$(utc_ms)"
    else
      echo "restored=nothing at=$(utc_ms)"
    fi
    ;;
  e4_up|e4_down)
    bash "$ROOT/scripts/dual/e4_redis_mac.sh" "${kind#e4_}"
    ;;
  *)
    echo "Usage: $0 kill_server|stop_docker|cut_tunnel [seconds]|restore|e4_up|e4_down" >&2
    exit 2
    ;;
esac
