#!/usr/bin/env bash
# E4 on 406: Redis master (127.0.0.1:6394, AOF everysec) and two Sentinels (26391, 26392), all
# host-network containers on the rootful daemon. The replica (127.0.0.1:16395) and the third Sentinel
# (26393) run on the Mac and are reached through the reverse tunnel; 127.0.0.1 addresses mean the same
# server on both machines, so Sentinel gossip needs no address translation.
#   e4_redis.sh up <dir> | down | kill | restore | status
set -euo pipefail
docker=(docker --host unix:///var/run/docker.sock)
master=agentenv-dual-redis-a
sentinels=(agentenv-dual-sentinel-1 agentenv-dual-sentinel-2)
name=dualmaster

cli() { "${docker[@]}" exec "$1" redis-cli -p "$2" "${@:3}"; }
master_addr() { cli "${sentinels[0]}" 26391 SENTINEL get-master-addr-by-name "$name" | paste -sd: -; }
wait_until() {  # seconds, then a command that must succeed
  local deadline=$((SECONDS + $1)); shift
  until "$@" >/dev/null 2>&1; do
    if ((SECONDS >= deadline)); then echo "timed out waiting for: $*" >&2; return 1; fi
    sleep 0.5
  done
}
master_is_406() { [[ "$(master_addr)" == "127.0.0.1:6394" ]]; }
replica_linked() { cli "$1" "$2" INFO replication | grep -q 'master_link_status:up'; }
sentinels_known() { [[ "$(cli "${sentinels[0]}" 26391 SENTINEL sentinels "$name" | grep -c '^ip$')" == 2 ]]; }

case "${1:-}" in
  up)
    dir=$2
    mkdir -p "$dir/a"
    "${docker[@]}" run -d --name "$master" --network host --user "$(id -u):$(id -g)" -v "$dir/a:/data" \
      redis:8-alpine redis-server --port 6394 --bind 127.0.0.1 --dir /data --appendonly yes --appendfsync everysec \
      --replica-announce-ip 127.0.0.1 --replica-announce-port 6394
    for index in 1 2; do
      port=$((26390 + index))
      mkdir -p "$dir/s$index"
      cat >"$dir/s$index/sentinel.conf" <<EOF
port $port
bind 127.0.0.1
dir /data
sentinel announce-ip 127.0.0.1
sentinel announce-port $port
sentinel monitor $name 127.0.0.1 6394 2
sentinel down-after-milliseconds $name 2000
sentinel failover-timeout $name 10000
sentinel parallel-syncs $name 1
EOF
      "${docker[@]}" run -d --name "${sentinels[index - 1]}" --network host --user "$(id -u):$(id -g)" \
        -v "$dir/s$index:/data" redis:8-alpine redis-sentinel /data/sentinel.conf
    done
    wait_until 20 master_is_406
    echo "e4 406 side up: master 127.0.0.1:6394, sentinels 26391 26392 (dir $dir)"
    ;;
  ready)  # after the Mac replica and Sentinel are up
    wait_until 60 bash -c "${docker[*]} exec $master redis-cli -p 6394 INFO replication | grep -q 'slave0:.*state=online'"
    cli "$master" 6394 INFO replication | grep -E '^(role|connected_slaves|slave0)'
    wait_until 60 sentinels_known
    echo "sentinels see $(cli "${sentinels[0]}" 26391 SENTINEL sentinels "$name" | grep -c '^ip$') peers; master $(master_addr)"
    ;;
  kill)
    echo "fault=kill_redis_master injected_at=$(date -u +%Y-%m-%dT%H:%M:%S.%3NZ) epoch_ms=$(date +%s%3N) master=$(master_addr)"
    "${docker[@]}" kill --signal KILL "$master" >/dev/null
    ;;
  restore)
    # The killed master comes back with its AOF, Sentinel demotes it to replica of the promoted
    # Mac replica; then a manual failover moves the master back to 406 for the next repeat.
    wait_until 60 bash -c "! [[ \$(${docker[*]} exec ${sentinels[0]} redis-cli -p 26391 SENTINEL get-master-addr-by-name $name | paste -sd: -) == 127.0.0.1:6394 ]]"
    echo "promoted: $(master_addr) at $(date -u +%H:%M:%S.%3N)"
    "${docker[@]}" start "$master" >/dev/null
    wait_until 90 replica_linked "$master" 6394
    # Sentinel refuses FAILOVER (NOGOODSLAVE) until it has seen the rejoined replica; retry.
    for _ in $(seq 12); do
      cli "${sentinels[0]}" 26391 SENTINEL failover "$name" >/dev/null 2>&1 || true
      wait_until 10 master_is_406 && break
    done
    master_is_406
    wait_until 60 bash -c "${docker[*]} exec $master redis-cli -p 6394 INFO replication | grep -q 'slave0:.*state=online'"
    echo "restored: master $(master_addr) at $(date -u +%H:%M:%S.%3N)"
    ;;
  status)
    echo "master $(master_addr)"; cli "$master" 6394 INFO replication | grep -E '^(role|connected_slaves|slave0|master_link)' ;;
  down)
    "${docker[@]}" rm -f "$master" "${sentinels[@]}" >/dev/null 2>&1 || true
    echo "e4 406 side removed"
    ;;
  *) echo "Usage: $0 up <dir>|ready|kill|restore|status|down" >&2; exit 2 ;;
esac
