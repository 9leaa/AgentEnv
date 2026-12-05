"""Evaluate Qwen3-1.7B's reuse of Python names across stateful tool calls."""

import argparse
import ast
import asyncio
import json
from pathlib import Path
import re
from types import SimpleNamespace
from uuid import uuid4

import pyarrow.parquet as parquet
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import yaml
from verl.tools.schemas import OpenAIFunctionToolSchema

from agentenv_tools.stateful_code_tool import TRAJECTORY, StatefulCodeTool, Trajectory


def names(code):
    try:
        nodes = list(ast.walk(ast.parse(code)))
    except SyntaxError:
        return set(), set()
    reads = {node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)}
    writes = {node.id for node in nodes if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            writes.add(node.name)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            writes.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
    return reads, writes


def parse_calls(text):
    for raw in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.DOTALL):
        try:
            call = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(call, dict) and call.get("name") == "run_python" and isinstance(call.get("arguments"), dict):
            yield call


async def eval_prompt(model, tokenizer, tool, schema, prompt, max_turns):
    messages = [dict(message) for message in prompt]
    agent_data = SimpleNamespace(request_id=uuid4().hex, extra_fields={})
    state = Trajectory()
    token = TRAJECTORY.set(state)
    declared = set()
    records = []
    try:
        for _ in range(max_turns):
            inputs = tokenizer.apply_chat_template(
                messages, tools=[schema], add_generation_prompt=True, enable_thinking=False,
                tokenize=True, return_dict=True, return_tensors="pt",
            ).to(model.device)
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=192, do_sample=False,
                                           pad_token_id=tokenizer.eos_token_id)
            count = inputs["input_ids"].shape[-1]
            text = tokenizer.decode(generated[0, count:], skip_special_tokens=False)
            calls = list(parse_calls(text))
            if not calls:
                break
            messages.append({"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": item} for item in calls
            ]})
            for call in calls:
                code = call["arguments"].get("code", "")
                if not isinstance(code, str):
                    continue
                reads, writes = names(code)
                prior = sorted((reads - writes) & declared)
                instance, _ = await tool.create()
                try:
                    reply, _, record = await tool.execute(instance, call["arguments"], agent_data=agent_data)
                finally:
                    await tool.release(instance)
                messages.append({"role": "tool", "content": reply.text or ""})
                records.append({"turn": len(records) + 1, "prior_names": prior, "status": record["status"]})
                if record["status"] == "ok":
                    declared.update(writes)
                if state.failed:
                    return records
        return records
    finally:
        if state.close:
            await state.close(state.traj_id)
        TRAJECTORY.reset(token)


async def main(args):
    config = yaml.safe_load(Path("configs/tools/stateful_code_tool.yaml").read_text())["tools"][0]
    schema = config["tool_schema"]
    tool = StatefulCodeTool(config["config"], OpenAIFunctionToolSchema.model_validate(schema))
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                                               dtype=torch.bfloat16).to("cuda").eval()
    dataset = parquet.read_table(args.dataset, columns=["prompt"]).slice(0, args.samples).to_pylist()
    all_records = []
    try:
        for index, row in enumerate(dataset):
            records = await eval_prompt(model, tokenizer, tool, schema, row["prompt"], args.turns)
            all_records.extend(records)
            print(json.dumps({"index": index, "calls": records}), flush=True)
        later = [row for row in all_records if row["turn"] > 1]
        uses = sum(bool(row["prior_names"]) for row in later)
        print(json.dumps({"prompts": len(dataset), "tool_calls": len(all_records),
                          "later_tool_calls": len(later), "prior_name_reads": uses,
                          "reuse_rate": uses / len(later) if later else None}))
    finally:
        await tool.redis.aclose()
        await tool.waiter.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/Qwen3-1.7B-70d244cc")
    parser.add_argument("--dataset", default="artifacts/d24/modular_eval_128.parquet")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--turns", type=int, default=3)
    asyncio.run(main(parser.parse_args()))
