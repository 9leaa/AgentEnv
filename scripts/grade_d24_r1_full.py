"""Offline strict grading over the collected R1 tool-use trajectories."""

import ast
from collections import Counter, defaultdict
import copy
from fractions import Fraction
from copy import deepcopy
from dataclasses import dataclass
from functools import cache
import hashlib
import json
import math
import operator
import os
from pathlib import Path
import re
import random
import string
import sys
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import reasoning_gym

from audit_d24_coverage import records


class UnsupportedGrade(ValueError):
    """A task needs a grader whose results are not yet available offline."""


BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
UPSTREAM_SHA256 = "c0eae07c04e12dceafe16399f72b2f72705438cedcd5dd8566801d8d5f7b40bd"


def arithmetic(node):
    if isinstance(node, ast.Constant) and type(node.value) in {int, float}:
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        return BINARY[type(node.op)](arithmetic(node.left), arithmetic(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        return UNARY[type(node.op)](arithmetic(node.operand))
    raise ValueError("Unsupported arithmetic expression")


def parse_literal_or_arithmetic(value):
    tree = ast.parse(value, mode="eval")
    try:
        return ast.literal_eval(tree)
    except (TypeError, ValueError):
        return arithmetic(tree.body)


def final_answer(text):
    assistant = text.rsplit("\nassistant\n", 1)[-1].rstrip()
    _, marker, answer = assistant.rpartition("<<<")
    if not marker or not answer.endswith(">>>"):
        return ""
    return answer[:-3].strip()


def extract(text):
    answer = final_answer(text or "")
    return answer, bool(answer)


def provider_disabled(*args, **kwargs):
    raise UnsupportedGrade("Author branch requires model-based adjudication")


def normalize(text):
    return " ".join(str(text).strip().casefold().split())


def bbh_equivalence(question, target, response):
    answer = final_answer(response)
    expected = normalize(target)
    actual = normalize(answer)
    if re.fullmatch(r"\([a-z]\)", expected):
        expected = expected[1:-1]
        actual = actual.strip("()")
    return "<<<Correct>>>" if expected == actual else "<<<Wrong>>>"


def math_value(value):
    text = str(value).strip().replace("−", "-")
    text = re.sub(r"\\(?:left|right|,|!)", "", text)
    text = re.sub(r"\\(?:dfrac|tfrac|frac)\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", text)
    text = "".join(text.split()).strip("$")
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
        text = text.replace(",", "")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:/[+-]?(?:\d+(?:\.\d*)?|\.\d+))?", text):
        return text
    try:
        if "/" in text:
            numerator, denominator = text.split("/", 1)
            return Fraction(numerator) / Fraction(denominator)
        return Fraction(text)
    except (ValueError, ZeroDivisionError):
        return text


def math_equivalence(target, answer):
    return "<<<True>>>" if math_value(target) == math_value(answer) else "<<<False>>>"


MATH_TASKS = ("gsm", "math_geometry", "math_counting_and_probability")


def load_rules(upstream):
    path = upstream / "r1_code_inter/Logic_Game_func.py"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != UPSTREAM_SHA256:
        raise ValueError("Author validator source checksum mismatch")

    # Preserve author validity checks while bypassing answer re-execution and external normalization.
    tree = ast.parse(data, filename=str(path))
    tree.body = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    namespace = {key: value for key, value in globals().items() if key in (
        "ast", "dataclass", "deepcopy", "Dict", "json", "List", "math", "np", "Optional",
        "os", "pd", "re", "reasoning_gym", "string", "Tuple", "Union",
    )}
    namespace.update(copy=copy, random=random, sys=sys,
                     print=lambda *args, **kwargs: None, eval=parse_literal_or_arithmetic,
                     extract_and_check=extract, GPT_response=provider_disabled,
                     LLM_answer_code_checker=provider_disabled)
    exec(compile(tree, str(path), "exec"), namespace)
    namespace["code_interpreter_func"] = lambda text: (text, "")
    namespace["is_equiv_func_big_bench_hard"] = bbh_equivalence
    for task in MATH_TASKS:
        namespace[f"is_equiv_func_{task}"] = math_equivalence
    for name in list(namespace):
        if name.startswith("extract_equation_with_GPT4_"):
            namespace[name] = lambda text, *args: text
    for module in ("algorithmic.binary_matrix", "algorithmic.spiral_matrix",
                   "algorithmic.string_insertion", "games.n_queens"):
        name = f"reasoning_gym.{module}"
        if name in sys.modules:
            sys.modules[name].eval = ast.literal_eval
    return namespace


def grade_batch(rules, batch_path, run):
    import pyarrow.parquet as pq

    items = pq.read_table(batch_path).to_pylist()
    expected = {row["reward_model"]["ground_truth"]: row["prompt"][0]["content"].split("\n\nQuestion:\n", 1)[1]
                for row in items}
    traces = {row["key"]: row["calls"] for row in records(run / "tq_probe.jsonl")}
    values = defaultdict(Counter)
    grouped = defaultdict(list)
    methods = {}
    failures = {}

    @cache
    def source(category):
        return rules["load_task_dataset"](category, "")

    for row in records(run / "validation/0.jsonl"):
        key = row["gts"]
        task, number = key.rsplit(":", 1)
        index = int(number)
        counts = values[task]
        counts.update(responses=1, tool_used=bool(traces[row["uid"]]))
        answer = final_answer(row["output"])
        counts["has_strict_format"] += bool(answer)
        if task not in methods and task not in failures:
            try:
                questions = source(task)[1]
                for k, text in expected.items():
                    if k.rsplit(":", 1)[0] == task:
                        assert questions[int(k.rsplit(":", 1)[1])].strip() == text.strip()
                if task in (*MATH_TASKS, "number_multiply"):
                    methods[task] = "normalized_exact_or_rational"
                elif task.startswith("big_bench_hard:"):
                    methods[task] = "normalized_exact_bbh"
                else:
                    methods[task] = "author_rule_on_final_answer"
            except Exception as error:
                failures[task] = f"{type(error).__name__}: {error}"

        if task in failures:
            continue
        if not answer:
            grouped[key].append(0)
            continue
        solutions, questions, targets, puzzles, solution_data, constraints, matrices, numbers, words, letters, _ = source(task)
        if task == "number_multiply":
            grouped[key].append(int(math_value(solutions[index]) == math_value(answer)))
            continue
        pick = lambda records: deepcopy(records[index]) if records else ""
        try:
            grade, _ = rules["verify_solution_func_gather"](
                index, task, f"<<<{answer}>>>", questions[index], pick(solutions), pick(targets),
                puzzles, solution_data, solutions, constraints, matrices, pick(numbers), pick(words), pick(letters),
            )
            grouped[key].append(int(bool(grade)))
        except UnsupportedGrade as error:
            failures[task] = str(error)
        except (ValueError, TypeError, NameError, ImportError, IndexError, KeyError, AttributeError, AssertionError) as error:
            failures[task] = f"{type(error).__name__}: {error}"

    result = {}
    for task, counts in values.items():
        result[task] = dict(counts)
        result[task]["tool_call_rate"] = counts["tool_used"] / counts["responses"]
        if task in failures:
            result[task]["grading_pending"] = failures[task]
            continue
        groups = [scores for key, scores in grouped.items() if key.rsplit(":", 1)[0] == task]
        assert len(groups) == 16 and all(len(group) == 4 for group in groups)
        strict = sum(map(sum, groups)) / counts["responses"]
        result[task].update(grading_method=methods[task], strict_correct_rate=strict,
                            mixed_reward_rate=sum(len(set(group)) > 1 for group in groups) / len(groups),
                            passes=0.20 <= strict <= 0.70 and result[task]["tool_call_rate"] >= 0.90)
    return result


if __name__ == "__main__":
    upstream, batch, run = [Path(value).resolve() for value in sys.argv[1:]]
    rules = load_rules(upstream)
    os.chdir(upstream)
    print(json.dumps(grade_batch(rules, batch, run), indent=2))
