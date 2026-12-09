"""Premise check v2: does Qwen3 use cross-turn state, and does a persistent session change success?

30 tasks (5 templates x 6 seeds) whose later steps need values or files from earlier steps; odd
seeds tell the model to split the steps into separate tool calls, even seeds do not. Each task runs
twice through the real StatefulCodeTool and scheduler: "stateful" keeps one session for the whole
trajectory, "fresh" gives every call its own session (a new sandbox, closed right after), with a
tool description that says nothing persists.
"""

import argparse
import asyncio
import json
from pathlib import Path
import random
import re
import time
from types import SimpleNamespace
from uuid import uuid4

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import yaml
from verl.tools.schemas import OpenAIFunctionToolSchema

from agentenv_tools.stateful_code_tool import TRAJECTORY, StatefulCodeTool, Trajectory
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sched_state_preflight import names, parse_calls  # noqa: E402

# Matches the stateful description in configs/tools/stateful_code_tool.yaml except for the persistence wording.
FRESH_DESCRIPTION = ("Run Python in a fresh session. Use print() to return output. "
                     "Variables and sandbox files do not persist between calls.")
SPLIT = " Do each step in a separate run_python call."
ANSWER = " End with a line 'Final answer: <integer>'."


def tasks(seeds=6):
    out = []
    for seed in range(1, seeds + 1):
        nums = [(i * i * seed) % 997 for i in range(1, 301)]
        mean = sum(nums) / len(nums)
        rng = random.Random(seed)
        pos, walk = 0, []
        for _ in range(1000):
            pos += rng.choice([-1, 1])
            walk.append(pos)
        words = [f"w{(i * seed) % 37}" for i in range(500)]
        counts = {w: words.count(w) for w in set(words)}
        limit = 20000 + seed * 1000
        sieve = [True] * limit
        sieve[0:2] = [False, False]
        for i in range(2, int(limit ** 0.5) + 1):
            if sieve[i]:
                sieve[i * i::i] = [False] * len(sieve[i * i::i])
        primes = {i for i, p in enumerate(sieve) if p}
        values = [(i * seed * 13) % 1000 for i in range(2000)]
        spec = [
            ("list", f"Step 1: in Python, build nums = [(i*i*{seed}) % 997 for i in range(1, 301)] and keep it. "
                     "Step 2: using nums, compute the sum of the elements greater than the average of nums.",
             sum(x for x in nums if x > mean)),
            ("walk", f"Step 1: rng = random.Random({seed}); simulate a 1000-step random walk from 0, each step "
                     "rng.choice([-1, 1]), and keep the list of the 1000 positions reached after each step "
                     "(do not include the starting position 0). "
                     "Step 2: using that list, count how many positions equal 0.",
             walk.count(0)),
            ("words", f"Step 1: text = ' '.join(f'w{{(i*{seed})%37}}' for i in range(500)); build a dict counts "
                      "of how often each word occurs. Step 2: using counts, find how many distinct words occur "
                      "more than 13 times.",
             sum(c > 13 for c in counts.values())),
            ("primes", f"Step 1: compute primes, the list of all primes below {limit}, with a sieve. "
                       "Step 2: using primes, count the primes p for which p+2 is also prime.",
             sum(p + 2 in primes for p in primes)),
            ("file", f"Step 1: write the numbers (i*{seed}*13) % 1000 for i in range(2000), one per line, "
                     "to the file data.txt. Step 2: read data.txt back and count the lines whose value is "
                     "divisible by 7.",
             sum(v % 7 == 0 for v in values)),
        ]
        for kind, text, answer in spec:
            split = seed % 2 == 1
            out.append({"id": f"{kind}-{seed}", "kind": kind, "split": split,
                        "prompt": text + (SPLIT if split else "") + ANSWER, "answer": answer})
    return out


async def run_task(model, tokenizer, tool, schema, task, mode, max_turns, max_tokens):
    messages = [{"role": "user", "content": task["prompt"]}]
    declared, records, text = set(), [], ""
    shared = SimpleNamespace(request_id=uuid4().hex, extra_fields={})
    state = Trajectory()
    token = TRAJECTORY.set(state)
    gen_s = exec_s = 0.0
    try:
        for _ in range(max_turns):
            inputs = tokenizer.apply_chat_template(
                messages, tools=[schema], add_generation_prompt=True, enable_thinking=False,
                tokenize=True, return_dict=True, return_tensors="pt").to(model.device)
            started = time.monotonic()
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                           pad_token_id=tokenizer.eos_token_id)
            gen_s += time.monotonic() - started
            text = tokenizer.decode(generated[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
            calls = list(parse_calls(tokenizer.decode(generated[0, inputs["input_ids"].shape[-1]:],
                                                      skip_special_tokens=False)))
            if not calls:
                break
            messages.append({"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": item} for item in calls]})
            for call in calls:
                code = call["arguments"].get("code", "")
                if not isinstance(code, str):
                    continue
                reads, writes = names(code)
                prior = sorted((reads - writes) & declared)
                if mode == "fresh":  # one session per call
                    agent_data, call_state = SimpleNamespace(request_id=uuid4().hex, extra_fields={}), Trajectory()
                    TRAJECTORY.set(call_state)
                else:
                    agent_data, call_state = shared, state
                started = time.monotonic()
                instance, _ = await tool.create()
                try:
                    reply, _, record = await tool.execute(instance, call["arguments"], agent_data=agent_data)
                finally:
                    await tool.release(instance)
                    if mode == "fresh" and call_state.close:
                        await call_state.close(call_state.traj_id)
                exec_s += time.monotonic() - started
                output = reply.text or ""
                messages.append({"role": "tool", "content": output})
                records.append({"turn": len(records) + 1, "prior_names": prior, "status": record["status"],
                                "lost_state": bool(re.search(r"NameError|FileNotFoundError", output))})
                if record["status"] == "ok":
                    declared.update(writes)
                if call_state.failed:
                    break
        match = re.findall(r"Final answer:\s*(-?\d+)", text)
        correct = bool(match) and int(match[-1]) == task["answer"]
        return {"id": task["id"], "kind": task["kind"], "split": task["split"], "mode": mode,
                "calls": len(records), "prior_reads": sum(bool(r["prior_names"]) for r in records if r["turn"] > 1),
                "lost_state": sum(r["lost_state"] for r in records), "infra": sum(r["status"] == "infra_error" for r in records),
                "answer": int(match[-1]) if match else None, "expected": task["answer"], "correct": correct,
                "gen_s": round(gen_s, 2), "exec_s": round(exec_s, 2), "records": records}
    finally:
        TRAJECTORY.set(state)
        if state.close:
            await state.close(state.traj_id)
        TRAJECTORY.reset(token)


def summary(rows):
    out = {}
    for key in ("stateful", "fresh"):
        group = [r for r in rows if r["mode"] == key]
        for split in (True, False):
            part = [r for r in group if r["split"] == split]
            later = sum(max(r["calls"] - 1, 0) for r in part)
            out[f"{key}/{'split' if split else 'free'}"] = {
                "tasks": len(part), "correct": sum(r["correct"] for r in part),
                "multi_call_tasks": sum(r["calls"] > 1 for r in part), "calls": sum(r["calls"] for r in part),
                "later_calls": later, "prior_reads": sum(r["prior_reads"] for r in part),
                "lost_state_errors": sum(r["lost_state"] for r in part), "infra": sum(r["infra"] for r in part),
                "gen_s": round(sum(r["gen_s"] for r in part), 1), "exec_s": round(sum(r["exec_s"] for r in part), 1)}
    return out


async def main(args):
    config = yaml.safe_load(Path("configs/tools/stateful_code_tool.yaml").read_text())["tools"][0]
    stateful_schema = config["tool_schema"]
    fresh_schema = json.loads(json.dumps(stateful_schema))
    fresh_schema["function"]["description"] = FRESH_DESCRIPTION
    tool = StatefulCodeTool(config["config"], OpenAIFunctionToolSchema.model_validate(stateful_schema))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                                                 dtype=torch.bfloat16).to("cuda").eval()
    rows = []
    try:
        chosen = [t for t in tasks(args.seeds)
                  if (not args.kinds or t["kind"] in args.kinds.split(",")) and (t["split"] or not args.split_only)]
        for task in chosen[: args.limit or None]:
            for mode, schema in (("stateful", stateful_schema), ("fresh", fresh_schema)):
                row = await run_task(model, tokenizer, tool, schema, task, mode, args.turns, args.max_tokens)
                rows.append(row)
                print(json.dumps(row), flush=True)
        print(json.dumps({"summary": summary(rows), "model": args.model}), flush=True)
    finally:
        await tool.redis.aclose()
        await tool.waiter.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/Qwen3-1.7B-70d244cc")
    parser.add_argument("--turns", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0)
    # v4 (more tasks for a paired sign test): e.g. --seeds 40 --kinds list,primes,file --split-only = 60 tasks
    parser.add_argument("--seeds", type=int, default=6, help="seeds 1..N per template (odd seeds are split)")
    parser.add_argument("--kinds", default="", help="comma-separated templates to keep (default: all five)")
    parser.add_argument("--split-only", action="store_true", help="keep only the split (odd-seed) tasks")
    asyncio.run(main(parser.parse_args()))
