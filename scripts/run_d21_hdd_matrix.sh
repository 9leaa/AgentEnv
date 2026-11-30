#!/usr/bin/env bash
set -uo pipefail

mode=${1:?Provide auto or the validated trajectory count}
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root" || exit 1
source .env.osb || exit 1

if [ "$mode" = auto ]; then
    export OUTROOT=artifacts/d21
    source scripts/d13/lib.sh
    usable() {
        python3 - "$1" "$2" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1]) / "summary.json"
if not path.is_file():
    sys.exit(1)
summary = json.loads(path.read_text())
sys.exit(summary["effective_traj"] != int(sys.argv[2]))
PY
    }
    for candidate in 16:120 8:30 4:30; do
        trajectories=${candidate%:*}
        request_timeout=${candidate#*:}
        probe="artifacts/d21/probe/A_hdd_n${trajectories}_rt${request_timeout}"
        usable "$probe" "$trajectories" || continue
        probe="artifacts/d21/probe/B_hdd_n${trajectories}_rt${request_timeout}"
        if [ ! -f "$probe/summary.json" ]; then
            wait_load 1.5 || exit 1
            PY="timeout 1500 third_party/verl/.venv/bin/python"
            batch "$probe" --group B --domain 127.0.0.1:18090 --n "$trajectories" --seed 0 \
                --max-idle 8 --request-timeout "$request_timeout" --infra-retries 1
        fi
        if usable "$probe" "$trajectories"; then
            break
        fi
    done
    usable "$probe" "$trajectories" || { log "No usable HDD configuration in the probes"; exit 1; }
    deadline=$(python3 - "$probe/calls.jsonl" <<'PY'
import json
import math
import sys

with open(sys.argv[1]) as stream:
    calls = [json.loads(line) for line in stream]
times = sorted(call["t_run1"] - call["t_create0"] for call in calls if call.get("t_run1") is not None)
print(max(120, math.ceil(2 * times[math.ceil(0.95 * len(times)) - 1])))
PY
    ) || exit 1
    log "selected N=$trajectories request_timeout=$request_timeout C_deadline=$deadline (max(120, ceil(2 * B successful create+run p95)))"
else
    trajectories=$mode
    request_timeout=${2:?Provide the validated request timeout}
    deadline=${3:?Provide the calibrated C-group deadline}
fi

export OUTROOT="artifacts/d21/matrix_n${trajectories}_rt${request_timeout}_dl${deadline}"
mkdir "$OUTROOT" || exit 1
source scripts/d13/lib.sh

echo RUNNING > "$OUTROOT/STATUS"
trap 'test "$(cat "$OUTROOT/STATUS")" = RUNNING && echo FAILED > "$OUTROOT/STATUS"' EXIT
failures=0

for seed in 0 1 2; do
    fault_config="$OUTROOT/mixed_s${seed}.json"
    python3 - "$seed" "$fault_config" <<'PY' || exit 1
import json
import sys
from pathlib import Path

config = json.loads(Path("configs/faults/d13_mixed.json").read_text())
config["seed"] = int(sys.argv[1]) + 1
Path(sys.argv[2]).write_text(json.dumps(config, indent=2))
PY
    for scenario in nofault mixed; do
        for group in A B C; do
            name="${group}_hdd_n${trajectories}_${scenario}_s${seed}"
            args=(--group "$group" --domain 127.0.0.1:18090 --n "$trajectories" --max-idle 8
                  --seed "$seed" --request-timeout "$request_timeout" --infra-retries 1)
            if [ "$scenario" = mixed ]; then args+=(--faults "$fault_config"); fi
            if [ "$group" = C ]; then
                token_key="agentenv:c:create:d21_${trajectories}_${scenario}_s${seed}"
                args+=(--tokens 2 --deadline "$deadline" --token-key "$token_key")
            fi

            if [ "$mode" = auto ] && [ "$seed" = 0 ] && [ "$scenario" = nofault ] && [ "$group" != C ]; then
                probe="artifacts/d21/probe/${group}_hdd_n${trajectories}_rt${request_timeout}"
                cp -R "$probe" "$OUTROOT/$name" || exit 1
                cp "$probe.log" "$OUTROOT/$name.log" || exit 1
                printf '%s\n' "$probe" > "$OUTROOT/$name/COPIED_FROM"
                log "reused $probe for $name (matching configuration)"
                continue
            fi

            wait_load 1.5 || exit 1
            PY="timeout 1500 third_party/verl/.venv/bin/python"
            batch "$OUTROOT/$name" "${args[@]}"
            if [ "$group" = C ]; then
                docker exec agentenv-redis redis-cli DEL "$token_key" >/dev/null || exit 1
            fi
            if [ ! -f "$OUTROOT/$name/summary.json" ]; then
                failures=$((failures + 1))
                log "FAILED $name"
            fi
        done
    done
done

log "matrix finished, failures=$failures, leftover=$(n_leftover)"
if [ "$failures" -eq 0 ]; then
    python3 scripts/summarize_d21_hdd.py "$OUTROOT" > "$OUTROOT/summary.md" || exit 1
fi
echo "DONE failures=$failures" > "$OUTROOT/STATUS"
trap - EXIT
test "$failures" -eq 0
