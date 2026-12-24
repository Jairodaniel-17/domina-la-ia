# -*- coding: utf-8 -*-
"""practice/ch13_generation_anatomy.py — Chapter 13: anatomy of a generation.

Run:  python ch13_generation_anatomy.py
Requirements: standard library only.

What you practice:
  1. Logits -> softmax -> probability distribution over the vocabulary.
  2. Temperature and top-p: how they change the distribution and sampling.
  3. The bill for one API call, as in the chapter.

Break something: add a candidate to the vocabulary and predict how the
probability of "Paris" changes BEFORE you run it.
"""

import math
import random

random.seed(42)  # reproducible: the chapter explains "impossible determinism"

# The same candidates as the chapter's table. "(rest)" lumps every other token
# in the vocabulary into one row, so the arithmetic adds up.
LOGITS = {
    "Paris": 12.4,
    "Paris.": 11.3,
    "The": 10.1,
    "It": 9.8,
    "(rest)": 10.15,
}

QUESTION = "The capital of France is"

def softmax(logits, temperature=1.0):
    """Turns logits into probabilities. High T = flatter; low T = peakier."""
    scaled = {k: v / temperature for k, v in logits.items()}
    m = max(scaled.values())                      # numerical stability trick
    exps = {k: math.exp(v - m) for k, v in scaled.items()}
    total = sum(exps.values())
    return {k: v / total for k, v in exps.items()}

def top_p(distribution, p=0.9):
    """Keeps the most likely candidates whose sum reaches p."""
    ranked = sorted(distribution.items(), key=lambda kv: -kv[1])
    kept, accumulated = {}, 0.0
    for k, v in ranked:
        kept[k] = v
        accumulated += v
        if accumulated >= p:
            break
    total = sum(kept.values())
    return {k: v / total for k, v in kept.items()}

def sample(distribution):
    r, accumulated = random.random(), 0.0
    for k, v in distribution.items():
        accumulated += v
        if r <= accumulated:
            return k
    return list(distribution)[-1]

print("=" * 62)
print(f'Question: "{QUESTION} ..."')
print("=" * 62)

print("\n[1] Base distribution (softmax of the logits)")
base = softmax(LOGITS)
for k, v in sorted(base.items(), key=lambda kv: -kv[1]):
    print(f"    {k:<10} {v * 100:6.2f}%")

print("\n[2] Greedy-like sampling (T = 0.1, almost argmax) — 10 generations")
d_t0 = softmax(LOGITS, temperature=0.1)
print("    " + ", ".join(sample(d_t0) for _ in range(10)))

print("\n[3] Sampling with T = 1.2 — 10 generations (more varied)")
d_t12 = softmax(LOGITS, temperature=1.2)
print("    " + ", ".join(sample(d_t12) for _ in range(10)))

print("\n[4] top-p = 0.9 applied to the base distribution")
trimmed = top_p(base, p=0.9)
for k, v in sorted(trimmed.items(), key=lambda kv: -kv[1]):
    print(f"    {k:<10} {v * 100:6.2f}%   (renormalized after trimming)")

print("\n[5] The bill, as in the chapter (4,100 input tokens, 300 output,")
print("    prices $1.00/M input and $3.00/M output)")
INPUT, OUTPUT = 4100, 300
P_IN, P_OUT = 1.00, 3.00
cost = INPUT / 1e6 * P_IN + OUTPUT / 1e6 * P_OUT
print(f"    cost = ({INPUT}/1e6)*{P_IN} + ({OUTPUT}/1e6)*{P_OUT} = ${cost:.4f}")
monthly_1k = cost * 1000 * 30
print(f"    If your app makes 1,000 calls/day: ~${monthly_1k:,.0f}/month")
print("    Budget in tokens, never in words.")

print()
print("Break something: add 'Madrid': 9.0 to LOGITS and compare the probability")
print("of 'Paris' before and after. Why does it drop if Madrid barely competes?")
