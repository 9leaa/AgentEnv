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
from e2e_tasks import tasks  # noqa: E402,F401

# Matches the stateful description in configs/tools/stateful_code_tool.yaml except for the persistence wording.
DUMP = False  # set by --dump
FRESH_DESCRIPTION = ("Run Python in a fresh session. Use print() to return output. "
                     "Variables and sandbox files do not persist between calls.")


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
                                "lost_state": bool(re.search(r"NameError|FileNotFoundError", output)),
                                **({"code": code[:400], "output": output[-300:]} if DUMP else {})})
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
                "gen_s": round(gen_s, 2), "exec_s": round(exec_s, 2), "records": records,
                **({"final_text": text[-600:]} if DUMP else {})}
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
    parser.add_argument("--kinds", default="", help="comma-separated templates to keep (default: all)")
    parser.add_argument("--split-only", action="store_true", help="keep only the split (odd-seed) tasks")
    parser.add_argument("--dump", action="store_true", help="keep each call's code and output and the final text")
    cli = parser.parse_args()
    DUMP = cli.dump
    asyncio.run(main(cli))
