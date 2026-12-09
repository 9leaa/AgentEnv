"""Multi-step tasks whose later steps need values or files from earlier steps (premise checks, end-to-end run).

Odd seeds tell the model to split the steps into separate tool calls, even seeds do not. No heavy imports:
the end-to-end data builder uses this without torch or verl.
"""

import random

SPLIT = " Do each step in a separate run_python call."
ANSWER = " End with a line 'Final answer: <integer>'."
# 12-09 end-to-end calibration: Qwen3-1.7B put 'Final answer' inside the code (a SyntaxError) and wrote the
# formula text instead of the values to data.txt. ANSWER_E2E says where the answer goes; the v2-v4 premise
# checks keep ANSWER so their prompts stay as they were run.
ANSWER_E2E = (" After the tool results, reply in plain text (not in code) with a last line "
              "'Final answer: <integer>'.")


def tasks(seeds=6, first=1, e2e=False):
    """e2e=True: the end-to-end wording (ANSWER_E2E, clearer file step); False: the v2-v4 premise prompts."""
    out = []
    for seed in range(first, first + seeds):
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
            ("file", (f"Step 1: for each i in range(2000) compute the integer v = (i*{seed}*13) % 1000 and "
                      "write the values to the file data.txt, one value per line." if e2e else
                      f"Step 1: write the numbers (i*{seed}*13) % 1000 for i in range(2000), one per line, "
                      "to the file data.txt.") +
                     " Step 2: read data.txt back and count the lines whose value is divisible by 7.",
             sum(v % 7 == 0 for v in values)),
            ("csv", f"Step 1: write the file sales.csv with a header line 'region,amount' and 600 rows; row i "
                    f"(i from 0 to 599) has region 'r' + str(i % 5) and amount (i*{seed}*7) % 101. "
                    "Step 2: read sales.csv back and give the total amount of the region with the largest total.",
             max(sum((i * seed * 7) % 101 for i in range(600) if i % 5 == r) for r in range(5))),
            ("json", f"Step 1: write the file items.json containing a JSON list of 400 objects; object i "
                     f"(i from 0 to 399) is {{\"id\": i, \"price\": (i*{seed}*11) % 97, \"tag\": 'a' if i % 3 == 0 else 'b'}}. "
                     "Step 2: load items.json and give the sum of price over the objects whose tag is 'a' and "
                     "whose price is above 50.",
             sum(q for q in ((i * seed * 11) % 97 for i in range(0, 400, 3)) if q > 50)),
            ("log", f"Step 1: write the file events.log with 1000 lines; line i (i from 0 to 999) is "
                    f"'ERROR' if (i*{seed}*17) % 23 < 4, otherwise 'OK', followed by a space and i. "
                    "Step 2: read events.log and count the ERROR lines whose number i is even.",
             sum((i * seed * 17) % 23 < 4 and i % 2 == 0 for i in range(1000))),
        ]
        for kind, text, answer in spec:
            split = seed % 2 == 1
            out.append({"id": f"{kind}-{seed}", "kind": kind, "split": split,
                        "prompt": text + (SPLIT if split else "") + (ANSWER_E2E if e2e else ANSWER), "answer": answer})
    return out
