#!/usr/bin/env bash
# Does gVisor checkpoint/restore carry a Python process's memory into a new container?
# Rootless 406: raw runsc inside rootlesskit (the 11-28 smoke test's working setup), --ignore-cgroups,
# no network. Rootfs comes from python:3.12-slim on the separate docker-gv daemon (main rdocker untouched).
# Usage: bash scripts/gv_checkpoint_probe.sh [table_items]
set -euo pipefail
items=${1:-200000}
leave=${LEAVE:-}  # LEAVE=1: checkpoint with --leave-running, then check c1 kept going
base=/data/agentenv-ssd/gv-cr-$(date +%s)
runsc=$HOME/AgentEnv/bin/runsc
gv=(docker --host unix:///run/user/1003/docker-gv.sock)
mkdir -p "$base/bundle/rootfs" "$base/out"
cid=$("${gv[@]}" create python:3.12-slim)
"${gv[@]}" export "$cid" | tar -x -C "$base/bundle/rootfs"
"${gv[@]}" rm "$cid" >/dev/null
cat >"$base/bundle/rootfs/state.py" <<EOF
import random, time
rng = random.Random(7)
table = {i: rng.random() for i in range($items)}
def score(k): return round(table[k] * 1000)
counter = 0
while True:
    counter += 1
    with open('/out/log', 'a') as f:
        f.write(f'{counter} {score(12345)} {len(table)} {time.time():.3f}\n')
    time.sleep(0.2)
EOF
(cd "$base/bundle" && "$runsc" spec -- python3 /state.py)
python3 - "$base" <<'PY'
import json, sys
base = sys.argv[1]
path = f"{base}/bundle/config.json"
spec = json.load(open(path))
spec["process"]["terminal"] = False
spec["root"]["readonly"] = False
spec["root"]["path"] = f"{base}/bundle/rootfs"
spec["mounts"].append({"destination": "/out", "type": "bind", "source": f"{base}/out", "options": ["rbind", "rw"]})
json.dump(spec, open(path, "w"), indent=1)
PY
cat >"$base/inner.sh" <<EOF
set -euo pipefail
r=(--root $base/state --ignore-cgroups --network=none)
cd $base
ms() { date +%s%3N; }
$runsc "\${r[@]}" run --bundle $base/bundle --detach c1
sleep 3
echo "before: \$(tail -1 out/log)"
t0=\$(ms); $runsc "\${r[@]}" checkpoint ${leave:+--leave-running} --image-path $base/img c1; t1=\$(ms)
echo "checkpoint_ms \$((t1 - t0)) image \$(du -sh $base/img | cut -f1)"
sleep 1
echo "1 s after checkpoint: \$(tail -1 out/log)"
${leave:+$runsc "\${r[@]}" kill c1 KILL; sleep 0.5; $runsc "\${r[@]}" delete --force c1}
t0=\$(ms); $runsc "\${r[@]}" restore --bundle $base/bundle --image-path $base/img --detach c2; t1=\$(ms)
echo "restore_ms \$((t1 - t0))"
sleep 2
echo "after restore: \$(tail -1 out/log)"
$runsc "\${r[@]}" kill c2 KILL || true
sleep 0.5
$runsc "\${r[@]}" delete --force c2 || true
$runsc "\${r[@]}" delete --force c1 2>/dev/null || true
EOF
rootlesskit --net=host bash "$base/inner.sh"
echo "log lines around the checkpoint:"
awk 'NR>1 && $1 != prev+1 {print "gap after", prev, "->", $1} {prev=$1}' "$base/out/log"
tail -3 "$base/out/log"
echo "dir $base"
