"""Exercise Qwen3 non-thinking template and verl's token/mask tool boundary."""

import asyncio
import json
from pathlib import Path
import sys

from transformers import AutoConfig, AutoTokenizer
from verl.experimental.agent_loop.tool_parser import ToolParser
from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder
import yaml


model_path = sys.argv[1]
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
model_config = AutoConfig.from_pretrained(model_path, local_files_only=True)
builder = create_continuous_token_builder(
    tokenizer, hf_model_type=model_config.model_type, chat_template_kwargs={"enable_thinking": False}
)
tool_file = Path("configs/tools/opensandbox_code_tool.yaml")
tools = [item["tool_schema"] for item in yaml.safe_load(tool_file.read_text())["tools"]]
parser = ToolParser.get_tool_parser("hermes", tokenizer)

messages = [{"role": "user", "content": "Use run_python to compute 23 * 97. Answer #### INTEGER."}]
empty_think = "<think>\n\n</think>\n\n"
initial = builder.build_initial_tokens(messages, tools=tools)
initial_text = tokenizer.decode(initial, skip_special_tokens=False)
assert initial_text.endswith(empty_think)

arguments = {"code": "print(23 * 97)"}
function = {"name": "run_python", "arguments": arguments}
call_text = f"<tool_call>\n{json.dumps(function)}\n</tool_call><|im_end|>"
call_tokens = tokenizer.encode(call_text, add_special_tokens=False)
_, calls = asyncio.run(parser.extract_tool_calls(call_tokens))
assert [(call.name, json.loads(call.arguments)) for call in calls] == [("run_python", arguments)]
with_call = [*messages, {"role": "assistant", "content": "",
                         "tool_calls": [{"type": "function", "function": function}]}]
assistant = builder.merge_assistant_tokens(initial, call_tokens)
mask, logprobs = builder.align_response_metadata(
    assistant, [], [], assistant_logprobs=[-0.25] * len(call_tokens)
)
with_result = [*with_call, {"role": "tool", "content": "2231"}]
context = builder.merge_context_tokens(with_call, with_result, assistant.token_ids, tools=tools)
mask, logprobs = builder.align_response_metadata(context, mask, logprobs)
context_tokens = context.token_ids[len(assistant.token_ids):]
context_text = tokenizer.decode(context_tokens, skip_special_tokens=False)
assert context.token_ids[:len(assistant.token_ids)] == initial + call_tokens
assert "<tool_response>\n2231\n</tool_response>" in context_text
assert context_text.endswith(empty_think)
assert mask == [1] * len(call_tokens) + [0] * len(context_tokens)
assert logprobs == [-0.25] * len(call_tokens) + [0.0] * len(context_tokens)

final_tokens = tokenizer.encode("#### 2231<|im_end|>", add_special_tokens=False)
final = builder.merge_assistant_tokens(context.token_ids, final_tokens)
mask, logprobs = builder.align_response_metadata(
    final, mask, logprobs, assistant_logprobs=[-0.5] * len(final_tokens)
)
assert len(final.token_ids) == len(initial) + len(mask) == len(initial) + len(logprobs)
assert [token for token, keep in zip(final.token_ids[len(initial):], mask, strict=True) if keep] == (
    call_tokens + final_tokens
)
assert logprobs[-len(final_tokens):] == [-0.5] * len(final_tokens)
print(json.dumps({"architecture": model_config.architectures[0], "builder": type(builder).__name__,
                  "parser": type(parser).__name__, "prompt_tokens": len(initial), "call_tokens": len(call_tokens),
                  "context_mask_zero": len(context_tokens), "final_tokens": len(final_tokens),
                  "initial_tail": initial_text[-40:], "context": context_text}, ensure_ascii=False, indent=2))
