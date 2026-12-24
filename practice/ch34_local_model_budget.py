# -*- coding: utf-8 -*-
"""practice/ch34_local_model_budget.py — Chapter 34: which model fits?

Run:       python ch34_local_model_budget.py
Needs:     only the standard library.

What you practice:
  1. The memory arithmetic: bytes = parameters x bytes/param by quantization.
  2. The 20% margin for context (KV cache) the chapter says not to forget.
  3. Choosing among real model sizes without guessing.

Break something: try to fit a 14B into 8 GB with q4. The script will tell you
why not. That "no" is exactly the chapter's decision table.
"""

CATALOG = [  # (name, parameters in billions) — 2025-2026 reference
    ("qwen3:0.6b", 0.6), ("qwen3:1.7b", 1.7), ("llama3.2:3b", 3),
    ("qwen3:4b", 4), ("llama3.1:8b", 8), ("qwen3:14b", 14),
    ("qwen3:32b", 32), ("llama3.3:70b", 70),
]

QUANTIZATION = {  # approximate bytes per parameter, from most to least precise
    "fp16 (unquantized)": 2.0,
    "q8": 1.0,
    "q4": 0.55,   # real q4 blocks carry some overhead
}

CONTEXT_MARGIN = 0.20  # 20% extra for the KV cache and context windows

def what_fits(available_gb):
    usable = available_gb * (1 - CONTEXT_MARGIN)
    rows = []
    for name, n in CATALOG:
        best = None
        for label, bpp in QUANTIZATION.items():
            needed_gb = n * bpp
            if needed_gb <= usable:
                best = (label, needed_gb)
                break  # the first one that fits is the most precise
        rows.append((name, n, best))
    return rows

print("=" * 62)
print("WHICH MODEL FITS? (total memory = RAM or dedicated VRAM)")
print("=" * 62)

try:
    gb = float(input("\nAvailable GB of memory (e.g., 8, 16, 24): ") or 16)
except ValueError:
    gb = 16.0

print(f"\nWith {gb} GB (reserving 20% for context):\n")
print(f"  {'MODEL':<16}{'PARAMS':>8}   VERDICT")
for name, n, best in what_fits(gb):
    if best:
        label, needed = best
        print(f"  {name:<16}{n:>6.1f}B   YES, in {label} (~{needed:.1f} GB)")
    else:
        print(f"  {name:<16}{n:>6.1f}B   doesn't fit")

print()
print("Reading it: the bottleneck is bytes = parameters x bytes/param;")
print("that's why an 8B in q4 (~4.4 GB) fits where fp16 (16 GB) doesn't.")
print("The chapter's next step: download it and try it for real:")
print("    ollama pull llama3.1:8b     ollama run llama3.1:8b")
