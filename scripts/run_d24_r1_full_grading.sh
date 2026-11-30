#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
out="$root/artifacts/d24/r1-full-screen"
upstream=("$out"/upstream/R1-Code-Interpreter-*/Search-R1)
py=third_party/verl/.venv/bin/python
export PYTHONPATH="$out/judge-deps:$root/scripts"
exec 9>"$out/grading.lock"
flock -n 9
batch=preflight
trap 'printf "FAILED %s line=%s\n" "$batch" "$LINENO" > "$out/GRADING_STATUS"' ERR

while IFS=$'\t' read -r batch file prompts cap; do
    echo "WAITING $batch" > "$out/GRADING_STATUS"
    stats="$out/batch-$batch.calls.json"
    until [ -s "$stats" ] && "$py" -m json.tool "$stats" >/dev/null 2>&1; do
        state=$(cat "$out/STATUS")
        case "$state" in
            FAILED* | COLLECTED_ALL) echo "COLLECTION_INCOMPLETE $batch ($state)" > "$out/GRADING_STATUS"; exit 1 ;;
        esac
        sleep 15
    done
    echo "GRADING $batch" > "$out/GRADING_STATUS"
    grades="$out/batch-$batch.grades.json"
    "$py" scripts/grade_d24_r1_full.py "${upstream[0]}" "$out/$file" \
        "$root/artifacts/d3/d24-r1-screen-full-b$batch" > "$grades.tmp"
    mv "$grades.tmp" "$grades"
done < "$out/plan.tsv"

state=$("$py" - "$out" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
manifest = json.loads((path / "manifest.json").read_text())
results = json.loads((path.parent / "r1-screen/selection.json").read_text())
assert set(results) == set(manifest["included_from_running_job"])
for batch in manifest["batches"]:
    prefix = f"batch-{batch['batch']:02d}"
    grades = json.loads((path / f"{prefix}.grades.json").read_text())
    calls = json.loads((path / f"{prefix}.calls.json").read_text())["by_task"]
    assert grades.keys() == calls.keys()
    assert not (grades.keys() & results.keys())
    for task, row in grades.items():
        assert row["responses"] == calls[task]["responses"]
        assert row["tool_used"] == calls[task]["tool_used"]
        results[task] = dict(calls[task], **row)
assert set(results) == set(manifest["included_from_running_job"] + manifest["new_categories"])
assert len(results) == 103
pending = [task for task, row in results.items() if "grading_pending" in row]
report = {
    "screened": len(results),
    "graded": len(results) - len(pending),
    "passing": [task for task, row in results.items() if row.get("passes")],
    "grading_pending": pending,
    "categories": results,
}
temp = path / "selection.json.tmp"
temp.write_text(json.dumps(report, indent=2) + "\n")
temp.replace(path / "selection.json")
print("GRADING_PENDING" if pending else "SCREENED")
PY
)
echo "$state" > "$out/GRADING_STATUS"
