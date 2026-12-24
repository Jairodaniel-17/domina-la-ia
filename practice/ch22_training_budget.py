# -*- coding: utf-8 -*-
"""practice/ch22_training_budget.py — Chapter 22 (and hardware appendix).

Run:  python ch22_training_budget.py
Requirements: standard library only.

What you practice:
  1. The memory budget of a training run: weights + gradients + Adam states.
  2. How ZeRO-2 splits optimizer and gradients across k GPUs.
  3. The estimated time with the 6ND rule from the FLOPs appendix.

Break one thing: change k (number of GPUs) to 4 and predict the memory per GPU
BEFORE you run it. Why are the weights NEVER split in ZeRO-2?
"""

GB = 1024 ** 3

def budget(n_params, k_gpus=8, bytes_per_weight=2, effective_tflops=350):
    """n_params in parameters; bytes_per_weight: 2 = fp16/bf16."""
    weights = n_params * bytes_per_weight            # weights in memory
    grads = n_params * bytes_per_weight              # gradients
    adam = n_params * 8                              # m + v in fp32 (8 bytes/param)
    total_1gpu = weights + grads + adam

    # ZeRO-2: full weights per GPU; gradients and Adam states split
    per_gpu = weights + grads / k_gpus + adam / k_gpus

    # Time: C = 6ND (appendix B), N here is parameters, D tokens
    D = 20 * n_params                    # Chinchilla rule: ~20 tokens per parameter
    flops = 6 * n_params * D
    seconds = flops / (effective_tflops * 1e12 * k_gpus)
    return total_1gpu, per_gpu, D, seconds

def human(n_bytes):
    """Decimal GB (like the chapter: 7B x 2 bytes = 14 GB)."""
    n = float(n_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000:
            return f"{n:,.1f} {unit}"
        n /= 1000
    return f"{n:,.1f} PB"

print("=" * 62)
print("TRAINING BUDGET (bf16 + Adam)")
print("=" * 62)

for name, N in (("7B", 7e9), ("13B", 13e9), ("70B", 70e9)):
    t1, pg, D, secs = budget(N, k_gpus=8)
    days = secs / 86400
    print(f"\n{name} model: {N:,.0f} parameters, dataset ~{D / 1e9:,.0f}B tokens")
    print(f"  Memory on 1 GPU (no splitting): {human(t1)}")
    print(f"  ZeRO-2 with 8 GPUs (per GPU)  : {human(pg)}")
    print(f"  Ideal time, 8 GPUs @350 TF/s  : {days:,.0f} days")

print()
print("Takeaway: the WEIGHTS aren't split in ZeRO-2 (each GPU needs the whole")
print("model for its partition of the data). ZeRO-3 splits the weights too,")
print("at the cost of much more communication. At what size are you forced into ZeRO-3?")
