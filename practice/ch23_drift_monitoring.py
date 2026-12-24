# -*- coding: utf-8 -*-
"""practice/ch23_drift_monitoring.py — Chapter 23: detecting drift with PSI.

Run:  python ch23_drift_monitoring.py
Requirements: standard library only.

What you practice:
  1. Comparing a feature's distribution between the reference and today.
  2. Calculating PSI (Population Stability Index), the most used drift metric.
  3. Reading thresholds: < 0.10 stable, 0.10-0.25 watch, > 0.25 act.

Break one thing: change the mean of the "post-change" scenario and find the
exact value where PSI crosses 0.25. You've just calibrated your alert.
"""

import math
import random

random.seed(3)

def sample_normal(mean, std, n=5000):
    return [random.gauss(mean, std) for _ in range(n)]

def compute_edges(ref_data, n_bins=10):
    """Bin edges from the reference quantiles (deciles)."""
    ordered = sorted(ref_data)
    return [
        ordered[int(i * len(ordered) / n_bins)]
        for i in range(1, n_bins)
    ]

def histogram(data, edges):
    counts = [0] * (len(edges) + 1)
    for d in data:
        idx = 0
        while idx < len(edges) and d > edges[idx]:
            idx += 1
        counts[idx] += 1
    total = len(data)
    return [c / total for c in counts]

def psi(ref, cur, edges):
    """PSI = sum (p_cur - p_ref) * ln(p_cur / p_ref), with smoothing."""
    p_ref = histogram(ref, edges)
    p_cur = histogram(cur, edges)
    total = 0.0
    for a, b in zip(p_ref, p_cur):
        a = max(a, 1e-6)   # smoothing to avoid dividing by zero
        b = max(b, 1e-6)
        total += (b - a) * math.log(b / a)
    return total

def interpret(psi_val):
    if psi_val < 0.10:
        return "stable, no action"
    if psi_val < 0.25:
        return "WATCH: moderate drift"
    return "ACT: strong drift, investigate and consider retraining"

print("=" * 62)
print("DRIFT DETECTION WITH PSI (feature: customer age)")
print("=" * 62)

reference = sample_normal(40, 12)

scenarios = [
    ("no change (normal week)", 40, 12),
    ("mild drift (youth campaign)", 37, 12),
    ("strong drift (ETL bug)", 52, 20),
]

edges = compute_edges(reference)
for name, mean, std in scenarios:
    current = sample_normal(mean, std)
    value = psi(reference, current, edges)
    print(f"\n  {name}:")
    print(f"    PSI = {value:.3f}  ->  {interpret(value)}")

print()
print("Takeaway: the model doesn't 'break' all at once; the raw material it")
print("sees changes bit by bit. PSI is Chapter 23's smoke detector: it doesn't")
print("say WHY it changed; it just tells you to go and look.")
