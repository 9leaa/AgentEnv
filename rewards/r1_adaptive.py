"""Strict answer reward for the R1 adaptive training pilot."""
import ast
from functools import cache
import json
import operator
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/d24"
DATA = ARTIFACTS / "r1-adaptive"
SCREEN = ARTIFACTS / "r1-full-screen"


def symbolic_expression(text, local_dict=None):
    """Build SymPy expressions from a small arithmetic grammar."""
    import sympy as sp

    nodes = ast.parse(text.strip(), mode="eval")
    if sum(1 for _ in ast.walk(nodes)) > 100:
        raise ValueError("Expression too long")
    binary = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv}
    names = dict(local_dict or {})
    functions = {name: getattr(sp, name) for name in ("sqrt", "sin", "cos", "tan", "exp", "log")}
    functions["ln"] = sp.log

    def build(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not abs(node.value) <= 10**12:
                raise ValueError("Number out of range")
            return sp.Rational(str(node.value))
        if isinstance(node, ast.Name) and node.id in names:
            return names[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = build(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            return binary[type(node.op)](build(node.left), build(node.right))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            power = build(node.right)
            if power.is_Rational and abs(power) <= 24 and power.q <= 16:
                return sp.Pow(build(node.left), power, evaluate=False)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in functions and len(node.args) == 1 and not node.keywords:
                return functions[node.func.id](build(node.args[0]), evaluate=False)
        raise ValueError("Unsupported expression")

    return build(nodes.body)


@cache
def author_rules():
    sys.path.append(str(ROOT / "scripts"))
    sys.path.append(str(SCREEN / "judge-deps"))
    from grade_d24_r1_full import load_rules
    from reasoning_gym.algebra import polynomial_multiplication, simple_integration
    from reasoning_gym.games import countdown

    def polynomial_expression(text):
        import sympy as sp
        return symbolic_expression(text, {name: sp.Symbol(name) for name in ("x", "y", "z", "X", "Y", "Z")})

    def safe_sympy(module, parse):
        original = module
        class Proxy:
            parse_expr = staticmethod(parse)

            def __getattr__(self, name):
                return getattr(original, name)
        return Proxy()

    countdown.parse_expr = symbolic_expression
    simple_integration.sympy = safe_sympy(simple_integration.sympy, symbolic_expression)
    polynomial_multiplication.sp = safe_sympy(polynomial_multiplication.sp, polynomial_expression)
    upstream, = (SCREEN / "upstream").glob("R1-*/Search-R1")
    return load_rules(upstream)


@cache
def answer_labels():
    return json.loads((DATA / "labels.json").read_text())


def judge(data_source, answer, ground_truth):
    label = answer_labels()[ground_truth]
    if data_source == "reasoning_gym_basic_arithmetic":
        return answer == label["integer"] or match_integer(answer, label["integer"])
    if data_source == "reasoning_gym_simple_geometry":
        return match_integer(answer, label["integer"])
    if data_source == "statistical_counting":
        try:
            value = int(answer)
        except ValueError:
            return False
        return value == label["solution_data"]["solution"]
    rules = author_rules()
    text = f"<<<{answer}>>>"
    solution = label.get("solution", "")
    solution_data = label.get("solution_data")
    puzzles = [SimpleNamespace(**label["puzzle"])] if "puzzle" in label else []
    score, _ = rules["verify_solution_func_gather"](
        0, data_source, text, label["question"], solution, label.get("target", ""),
        puzzles, [solution_data], [solution], [], [], "", "", "",
    )
    return bool(score)


def match_integer(answer, expected):
    import re
    return bool(re.fullmatch(r"[+-]?\d{1,64}", answer)) and int(answer) == int(expected)


def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    author_rules()
    from grade_d24_r1_full import final_answer
    answer = final_answer(solution_str)
    score = float(bool(answer) and judge(data_source, answer, ground_truth))
    return {"score": score, "strict_correct": score, "has_strict_format": float(bool(answer))}
