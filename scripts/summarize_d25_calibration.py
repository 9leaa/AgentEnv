"""Summarize the 2026-11-25 calibration and apply the selection rule fixed before the run (CPU).

Per type and wording: tool-call rate p, a_T = accuracy of responses that called run_python, accuracy of responses
that chose not to call (reference only, selection-biased), and a_N = accuracy with tools removed (notool run).
Selection rule (fixed 2026-11-25, before any calibration data):
  a type is eligible under wording w if 0.40 <= p_w <= 0.80, 0.25 <= a_N <= 0.65 and a_T,w - a_N >= 0.10;
  one wording is used for every type and every arm: the one with more eligible types (tie -> r1, closer to R1).
Usage: python scripts/summarize_d25_calibration.py <calibration dir>
"""
import json
from pathlib import Path
from statistics import mean, pstdev
import sys

RULE = {"p": (0.40, 0.80), "a_N": (0.25, 0.65), "min_gap": 0.10}


def rate(rows):
    graded = [r["correct"] for r in rows if r["correct"] is not None]
    return {"n": len(rows), "acc": mean(graded) if graded else None}


def question_se(rows):
    """Standard error of accuracy treating each question (4 samples) as one cluster."""
    by = {}
    for r in rows:
        if r["correct"] is not None:
            by.setdefault(r["question"], []).append(r["correct"])
    xs = [mean(v) for v in by.values()]
    return pstdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else None


def main(path):
    data = {v: json.loads((path / f"graded/{v}.json").read_text()) for v in ("r1", "neutral", "notool")
            if (path / f"graded/{v}.json").exists()}          # the generated sets have no neutral run
    wordings = [w for w in ("r1", "neutral") if w in data]
    types = json.loads((path / "manifest.json").read_text()).get("types") or list(
        dict.fromkeys(r["task"] for r in data["notool"]["rows"]))
    table, eligible = {}, {w: [] for w in wordings}
    for t in types:
        rows = {v: [r for r in d["rows"] if r["task"] == t] for v, d in data.items()}
        a_n = rate(rows["notool"])["acc"]
        entry = {"a_N": a_n, "a_N_se": question_se(rows["notool"]),
                 "notool_tool_call_text_rate": mean(r["tool_call_text"] > 0 for r in rows["notool"])}
        for w in wordings:
            rs = rows[w]
            used = [r for r in rs if r["tool_used"]]
            unused = [r for r in rs if not r["tool_used"]]
            p = len(used) / len(rs)
            a_t = rate(used)["acc"]
            entry[w] = {"p": p, "acc_all": rate(rs)["acc"], "a_T": a_t, "n_T": len(used),
                        "acc_not_called": rate(unused)["acc"], "n_not_called": len(unused),
                        "statuses": sorted({s for r in rs for s in r["statuses"]})}
            ok = (a_n is not None and a_t is not None and RULE["p"][0] <= p <= RULE["p"][1]
                  and RULE["a_N"][0] <= a_n <= RULE["a_N"][1] and a_t - a_n >= RULE["min_gap"])
            entry[w]["eligible"] = ok
            if ok:
                eligible[w].append(t)
        table[t] = entry
    choice = "neutral" if len(eligible.get("neutral", [])) > len(eligible["r1"]) else "r1"
    pending = {v: d["grading_pending"] for v, d in data.items() if d["grading_pending"]}
    print(json.dumps({"rule": RULE, "eligible": eligible, "chosen_wording": choice,
                      "chosen_types": eligible[choice], "grading_pending": pending, "by_type": table},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
