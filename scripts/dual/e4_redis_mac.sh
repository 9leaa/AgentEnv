#!/usr/bin/env bash
# E4 on the Mac: Redis replica (127.0.0.1:16395) and the third Sentinel (26393) in one network
# namespace owned by a small forwarder container, so 127.0.0.1:6394/26391/26392 inside it reach 406.
# Needs the tunnel in E4 mode ($STATE/tunnel.e4). Usage: e4_redis_mac.sh up | down
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export DOCKER_HOST=$MAC_DOCKER_HOST
fwd=agentenv-dual-e4-net
replica=agentenv-dual-redis-b
sentinel=agentenv-dual-sentinel-3
dir=$STATE/e4
IMAGE=redis:8.6.3-alpine   # same Redis version as 406's redis:8-alpine; 8.12 RDBs do not load on 8.6

case "${1:-}" in
  up)
    rm -rf "$dir"; mkdir -p "$dir/b" "$dir/s3"
    cp "$ROOT/scripts/dual/e4_forward.py" "$dir/e4_forward.py"
    docker run -d --name "$fwd" -p 127.0.0.1:16395:16395 -p 127.0.0.1:26393:26393 -v "$dir:/e4:ro" \
      python:3.12-slim-bookworm python -u /e4/e4_forward.py 6394 26391 26392 >/dev/null
    docker run -d --name "$replica" --network "container:$fwd" -v "$dir/b:/data" "$IMAGE" \
      redis-server --port 16395 --bind 0.0.0.0 --protected-mode no --dir /data --appendonly yes \
      --appendfsync everysec --replicaof 127.0.0.1 6394 \
      --replica-announce-ip 127.0.0.1 --replica-announce-port 16395 >/dev/null
    cat >"$dir/s3/sentinel.conf" <<EOF
port 26393
bind 0.0.0.0
protected-mode no
dir /data
sentinel announce-ip 127.0.0.1
sentinel announce-port 26393
sentinel monitor dualmaster 127.0.0.1 6394 2
sentinel down-after-milliseconds dualmaster 2000
sentinel failover-timeout dualmaster 10000
sentinel parallel-syncs dualmaster 1
EOF
    docker run -d --name "$sentinel" --network "container:$fwd" -v "$dir/s3:/data" "$IMAGE" \
      redis-sentinel /data/sentinel.conf >/dev/null
    echo "e4 Mac side up: replica 127.0.0.1:16395, sentinel 26393 at $(utc_ms)"
    ;;
  down)
    docker rm -f "$sentinel" "$replica" "$fwd" >/dev/null 2>&1 || true
    echo "e4 Mac side removed at $(utc_ms)"
    ;;
  *) echo "Usage: $0 up|down" >&2; exit 2 ;;
esac
