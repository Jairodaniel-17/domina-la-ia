# -*- coding: utf-8 -*-
"""practice/ch30_prompt_evaluator.py — Chapter 30: evaluate prompts with a golden set.

Run:           python ch30_prompt_evaluator.py
Requirements:  standard library only.

What you practice:
  1. Building an evaluation set (golden set) with measurable criteria.
  2. Scoring outputs automatically: hard rules before opinions.
  3. Comparing two prompt versions by win rate, as in production.

This harness works without an API: the sample outputs are simulated.
When you have a real model, replace the respond() function with a real
call (the API skeleton in Chapter 34 works).
"""

GOLDEN_SET = [
    {
        "input": "Summarize: invoice 2231 was due on March 5 and totals $340.",
        "must_contain": ["2231", "$340"],
        "must_not_contain": ["USD 340", "340 dollars"],  # format the ERP requires
        "max_words": 25,
    },
    {
        "input": "Summarize: customer Valdez asked to move the delivery to Friday.",
        "must_contain": ["Valdez", "Friday"],
        "must_not_contain": [],
        "max_words": 25,
    },
    {
        "input": "Summarize: the marketing department budget of $12,000 was approved.",
        "must_contain": ["marketing", "12,000"],
        "must_not_contain": [],
        "max_words": 25,
    },
]

PROMPT_A = "Summarize the message."                 # vague on purpose
PROMPT_B = ("Summarize in 20 words max. Keep figures, names, and dates "
            "exactly as they appear.")

# Simulated answers, one per case. The ones from the vague prompt lose data, as
# usually happens when nobody asks to keep it; on case 2 it gets it right anyway.
SIMULATED = {
    PROMPT_A: [
        "There's an overdue invoice from March for 340 dollars.",
        "Customer Valdez wants to move the delivery to Friday.",
        "The marketing department already has its budget approved.",
    ],
    PROMPT_B: [
        "Invoice 2231: due March 5, $340.",
        "Valdez asks to move the delivery to Friday.",
        "Budget for marketing approved: $12,000.",
    ],
}

def respond(prompt, text):
    """Simulation: in production, your model call goes here."""
    index = [case["input"] for case in GOLDEN_SET].index(text)
    return SIMULATED[prompt][index]

def score(case, output):
    """Return (points, maximum, detail). Hard rules, zero opinions."""
    points, detail = 0, []
    maximum = 0
    for c in case["must_contain"]:
        maximum += 1
        ok = c in output
        points += ok
        detail.append(f"{'OK ' if ok else 'FAIL'} contains '{c}'")
    for c in case["must_not_contain"]:
        maximum += 1
        ok = c not in output
        points += ok
        detail.append(f"{'OK ' if ok else 'FAIL'} avoids '{c}'")
    maximum += 1
    ok = len(output.split()) <= case["max_words"]
    points += ok
    detail.append(f"{'OK ' if ok else 'FAIL'} length <= {case['max_words']} words")
    return points, maximum, detail

def main():
    print("=" * 62)
    print("PROMPT EVALUATOR WITH A GOLDEN SET")
    print("=" * 62)

    wins = {"A": 0, "B": 0, "tie": 0}
    for i, case in enumerate(GOLDEN_SET, 1):
        print(f"\nCase {i}: {case['input'][:52]}...")
        out_a = respond(PROMPT_A, case["input"])
        out_b = respond(PROMPT_B, case["input"])
        points_a, _, detail_a = score(case, out_a)
        points_b, _, detail_b = score(case, out_b)
        print(f"    A: {points_a} pts | {out_a[:48]}")
        for d in detail_a:
            if d.startswith("FAIL"):
                print(f"       {d}")
        print(f"    B: {points_b} pts | {out_b[:48]}")
        for d in detail_b:
            if d.startswith("FAIL"):
                print(f"       {d}")
        wins["A" if points_a > points_b else "B" if points_b > points_a else "tie"] += 1

    total = len(GOLDEN_SET)
    print("\n" + "=" * 62)
    print(f"WIN RATE: A {wins['A']}/{total} | B {wins['B']}/{total} | ties {wins['tie']}")
    print("Reading: B wins where A drops a fact (the invoice number, the amount).")
    print("With only 3 cases this is a hint, not proof: grow the golden set with")
    print("your own messages before changing a prompt in production.")

if __name__ == "__main__":
    main()
