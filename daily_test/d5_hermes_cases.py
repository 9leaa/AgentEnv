# d5_hermes_cases.py：几种模型输出经过 HermesToolParser 后的结果
import asyncio, sys
from transformers import AutoTokenizer
from verl.experimental.agent_loop.tool_parser import ToolParser

tok = AutoTokenizer.from_pretrained(sys.argv[1])
parser = ToolParser.get_tool_parser("hermes", tok)
cases = {
    "正常": '想一下。\n<tool_call>\n{"name": "run_code", "arguments": {"code": "print(1)"}}\n</tool_call>',
    "被截断(无结束标签)": '<tool_call>\n{"name": "run_code", "arguments": {"code": "pri',
    "JSON 用单引号": "<tool_call>\n{'name': 'run_code', 'arguments': {'code': 'print(1)'}}\n</tool_call>",
    "缺 arguments": '<tool_call>\n{"name": "run_code"}\n</tool_call>',
    "arguments 是字符串": '<tool_call>\n{"name": "run_code", "arguments": "{\\"code\\": \\"print(1)\\"}"}\n</tool_call>',
    "一好一坏": '<tool_call>\n{"name": "a", "arguments": {}}\n</tool_call><tool_call>\n{bad}\n</tool_call>',
}
print("<tool_call> id:", tok.convert_tokens_to_ids("<tool_call>"))
for k, text in cases.items():
    ids = tok.encode(text, add_special_tokens=False)
    content, calls = asyncio.run(parser.extract_tool_calls(ids))
    print(f"[{k}] calls={[(c.name, c.arguments) for c in calls]} content={content!r}")
