#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
data=/data/agentenv-ssd/agentenv-sched
export XDG_RUNTIME_DIR="/run/user/$(id -u)"
runtime="$XDG_RUNTIME_DIR/agentenv-sched"

case "${1:-}:${2:-all}" in
  up:all|up:2|up:3|down:all|down:2|down:3|status:all|status:1|status:2|status:3) ;;
  *) echo "Usage: $0 up|down [2|3] | status [1|2|3]" >&2; exit 2 ;;
esac

health() {
  curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$1/health" >/dev/null 2>&1
}

docker_ready() {
  timeout 2 docker --host "unix://$1" info >/dev/null 2>&1
}

session_exists() {
  tmux has-session -t "=$1" 2>/dev/null
}

wait_for() {
  local attempt
  for ((attempt = 0; attempt < 30; attempt++)); do
    if "$@"; then
      return
    fi
    sleep 1
  done
  return 1
}

port_conflict() {
  ss -H -ltn | awk -v port="$port" -v low="$port_min" -v high="$port_max" '
    { n = split($4, fields, ":"); p = fields[n] + 0 }
    p == port || (p >= low && p <= high) { print $4 }
  '
}

up() {
  local occupied
  if ! session_exists "$server_session"; then
    if session_exists "$docker_session"; then
      # A server-only restart can leave this daemon's sandbox ports listening.
      occupied=$(ss -H -ltn | awk -v port="$port" '$4 ~ (":" port "$") { print $4 }')
    else
      occupied=$(port_conflict)
    fi
    if [[ -n "$occupied" ]]; then
      printf 'Backend %s ports in use:\n%s\n' "$backend" "$occupied" >&2
      return 1
    fi
  fi

  mkdir -p "$backend_data" "$backend_runtime"
  if ! session_exists "$docker_session"; then
    if [[ -S "$socket" ]] && docker_ready "$socket"; then
      echo "Docker already running outside $docker_session at $socket" >&2
      return 1
    fi
    printf '{}\n' > "$backend_data/daemon.json"
    tmux new-session -d -s "$docker_session" -c "$root" \
      bash -c 'log=$1; shift; exec "$@" >>"$log" 2>&1' _ "$backend_data/docker.log" \
      env "XDG_RUNTIME_DIR=$XDG_RUNTIME_DIR" "PATH=$root/bin:$PATH" \
      "DOCKERD_ROOTLESS_ROOTLESSKIT_STATE_DIR=$backend_runtime/rootlesskit" \
      "$root/bin/dockerd-rootless.sh" --config-file "$backend_data/daemon.json" \
      --data-root "$backend_data/docker" --exec-root "$backend_runtime/docker" \
      --pidfile "$backend_runtime/docker.pid" --host "unix://$socket" 9>&-
  fi
  wait_for docker_ready "$socket" || {
    echo "Docker did not become ready. See $backend_data/docker.log" >&2
    return 1
  }

  if ! session_exists "$server_session"; then
    sed -e "s/^port = 18091$/port = $port/" \
      -e "s/^port_range_min = 40000$/port_range_min = $port_min/" \
      -e "s/^port_range_max = 60000$/port_range_max = $port_max/" \
      -e "s|^path = .*|path = \"$backend_data/opensandbox.db\"|" \
      -e "s|^execd_image = .*|execd_image = \"${AGENTENV_SCHED_EXECD_IMAGE:-opensandbox/execd:v1.1.0}\"|" \
      "$root/configs/osb/server.rootless-ssd.toml" > "$backend_data/server.toml"
    tmux new-session -d -s "$server_session" -c "$root" \
      bash -ec '
        exec >>"$1" 2>&1
        source .env.osb
        export DOCKER_HOST="$2"
        exec .venv-osb/bin/opensandbox-server --config "$3"
      ' _ "$backend_data/server.log" "unix://$socket" "$backend_data/server.toml" 9>&-
  fi
  wait_for health "$port" || {
    echo "OpenSandbox did not become healthy. See $backend_data/server.log" >&2
    return 1
  }
  status
}

session_stopped() {
  ! session_exists "$1"
}

down() {
  local session
  for session in "$server_session" "$docker_session"; do
    if session_exists "$session"; then
      tmux send-keys -t "=$session:" C-c
      wait_for session_stopped "$session" || {
        echo "$session did not stop" >&2
        return 1
      }
    fi
  done
  status
}

status() {
  local docker_state=down server_state=down
  if docker_ready "$socket"; then docker_state=ready; fi
  if health "$port"; then server_state=healthy; fi
  printf 'Backend %s | Docker %s (%s) | OpenSandbox %s (127.0.0.1:%s)\n' \
    "$backend" "$docker_state" "$socket" "$server_state" "$port"
}

if [[ "${2:-all}" == all ]]; then
  backends=(2 3)
  if [[ "$1" == status ]]; then backends=(1 2 3); fi
else
  backends=("$2")
fi

if [[ "$1" != status ]]; then
  mkdir -p "$runtime"
  exec 9>"$runtime/lifecycle.lock"
  flock -n 9 || { echo "Another backend lifecycle operation is running" >&2; exit 1; }
fi

for backend in "${backends[@]}"; do
  port=$((18091 + backend))
  port_min=$((16000 + 2000 * backend))
  port_max=$((port_min + 1999))
  backend_data="$data/backend-$backend"
  backend_runtime="$runtime/backend-$backend"
  docker_session="agentenv-sched-docker-$backend"
  server_session="agentenv-sched-osb-$backend"
  socket="$backend_runtime/docker.sock"
  if [[ "$backend" == 1 ]]; then
    port=18091
    socket="$XDG_RUNTIME_DIR/docker.sock"
  fi
  "$1"
done
