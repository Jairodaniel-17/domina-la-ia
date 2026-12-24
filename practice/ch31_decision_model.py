# -*- coding: utf-8 -*-
"""practice/ch31_decision_model.py — Chapter 31: routing without generating text.

Run:       python ch31_decision_model.py                 (multilingual checkpoint)
           python ch31_decision_model.py --model root    (English-only checkpoint)
Needs:     Python 3.10 to 3.13 and  pip install -r requirements-ch31.txt
           Downloads ~0.6 GB (multilingual) or ~1.7 GB (root) the first time.
           GPU optional: it works on CPU, just slower.

What you practice:
  1. A decision model (Laya, Apache 2.0) that picks a category from a list of
     options and returns probabilities, without writing a single word.
  2. Routing 10 support messages to 3 queues and timing each one.
  3. Using the confidence to decide when to escalate to a person.

Warning: the model repository ships its own inference code
(rl_agent_api.py and rl_common.py) and this script imports it. Running code from
a repository is like `trust_remote_code=True`: that's why a specific revision is
pinned, and you should read those two files first (they're short).
"""
import argparse
import os
import statistics
import sys
import time

from huggingface_hub import snapshot_download

REPO = "convaiinnovations/laya"
REVISION = "7b928d828b7b0e022f929d9bd2e44165aa270148"  # tested version (Oct. 3, 2026)
FOLDER = {"root": "", "multilingual": "multilingual/"}
CONFIDENCE_THRESHOLD = 0.5  # below this, the ticket goes to a person

QUESTION = {
    "queue": {
        "type": "choice",
        "instructions": "Which support team should this message go to?",
        "criteria": {
            "billing": "charges, invoices, refunds, payment methods",
            "technical": "app errors, sign-in, passwords, crashes",
            "shipping": "orders, deliveries, packages, addresses, delays",
        },
    }
}

# (message, correct queue): the label is only used to count hits.
MESSAGES = [
    ("I was charged twice on my card this month.", "billing"),
    ("The app closes by itself when I open my cart.", "technical"),
    ("My package has been in transit for a week and isn't moving.", "shipping"),
    ("Can you send me the invoice with my company's tax ID?", "billing"),
    ("I can't sign in: it says my password is wrong.", "technical"),
    ("I want to change the delivery address on my order.", "shipping"),
    ("I asked for a refund ten days ago and I still don't see it.", "billing"),
    ("The verification code never reaches my email.", "technical"),
    ("The driver left my order at another house.", "shipping"),
    ("Hi, are you still open on Sundays?", None),  # fits none of them
]


def load(model):
    sub = FOLDER[model]
    patterns = ["rl_agent_api.py", "rl_common.py", sub + "rl_agent_config.json",
                sub + "model.safetensors", sub + "encoder/*", sub + "tokenizer/*"]
    root = snapshot_download(REPO, revision=REVISION, allow_patterns=patterns)
    sys.path.insert(0, root)  # to import the repo's inference code
    from rl_agent_api import RLAgent
    return RLAgent(os.path.join(root, sub))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(FOLDER), default="multilingual")
    args = ap.parse_args()

    t0 = time.perf_counter()
    agent = load(args.model)
    print(f"Checkpoint '{args.model}' on {agent.device} "
          f"(load: {time.perf_counter() - t0:.1f} s)\n")
    agent.system_one("warm-up", QUESTION)  # the 1st call is always slow

    latencies, hits, labeled = [], 0, 0
    print(f"{'ms':>6}  {'picks':<12} {'conf.':>5}  {'goes to':<12} message")
    for text, correct in MESSAGES:
        t = time.perf_counter()
        r = agent.system_one(text, QUESTION)["answers"]["queue"]
        ms = (time.perf_counter() - t) * 1000
        latencies.append(ms)
        target = r["choice"] if r["confidence"] >= CONFIDENCE_THRESHOLD else "person"
        if correct:
            labeled += 1
            hits += r["choice"] == correct
        print(f"{ms:6.0f}  {r['choice']:<12} {r['confidence']:5.2f}  {target:<12} {text}")

    print(f"\nHits: {hits}/{labeled} (the last message has no correct queue)")
    print(f"Latency: median {statistics.median(latencies):.0f} ms, "
          f"max {max(latencies):.0f} ms. Output tokens: 0.")


if __name__ == "__main__":
    main()
