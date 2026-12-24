# -*- coding: utf-8 -*-
"""practice/ch18_diffusion_step_by_step.py — Chapter 18: diffusion in 1D, by hand.

Run:  python ch18_diffusion_step_by_step.py
Requirements: standard library only.

What you practice (without training anything: just the geometry of the process):
  1. Forward noising: x_t = sqrt(abar_t)*x0 + sqrt(1-abar_t)*eps.
  2. What "predicting the noise" means: if the model guesses eps, it recovers x0.
  3. Why denoising takes many steps: the error grows with the noise.

Break something: change the number of steps T (e.g., 20 instead of 1000) and
predict whether the noise curve gets steeper or gentler.
"""

import math
import random

random.seed(7)

T = 1000
BETA_START, BETA_END = 1e-4, 0.02

def signal(n):
    """Our toy 'image': a smooth wave over n points."""
    return [math.sin(2 * math.pi * 3 * v / 64) for v in range(n)]

def abar_at(t):
    """abar_t = product of (1 - beta_i) for i <= t (how much signal survives)."""
    a = 1.0
    for i in range(1, t + 1):
        beta = BETA_START + (BETA_END - BETA_START) * i / T
        a *= (1 - beta)
    return a

def noise():
    return random.gauss(0, 1)

x0 = signal(64)

print("=" * 62)
print("DIFFUSION IN 1D: the signal is a 64-point wave")
print("=" * 62)

print("\n[1] How much signal survives the noise (abar_t) at different steps t:")
for t in (0, 100, 300, 600, 900, 1000):
    print(f"    t = {t:<5} abar_t = {abar_at(t):.4f}   (1 = signal intact)")

print("\n[2] Add noise forward and RECOVER the signal, assuming the model")
print("    predicted the noise with some error:")

for level in (100, 600, 900):
    abar = abar_at(level)
    eps = [noise() for _ in x0]
    x_t = [
        math.sqrt(abar) * s + math.sqrt(1 - abar) * e
        for s, e in zip(x0, eps)
    ]
    # The "model" predicts the noise with a 10% error (decent model)
    # or a 40% error (weak model). x0_hat = (x_t - sqrt(1-abar)*eps_hat)/sqrt(abar)
    row = []
    for err in (0.10, 0.40):
        eps_hat = [e * (1 + err) for e in eps]
        x0_hat = [
            (xt - math.sqrt(1 - abar) * eh) / math.sqrt(abar)
            for xt, eh in zip(x_t, eps_hat)
        ]
        mse = sum((a - b) ** 2 for a, b in zip(x0, x0_hat)) / len(x0)
        row.append(f"model error {int(err * 100)}%: MSE = {mse:.3f}")
    print(f"    t = {level:<4} {' | '.join(row)}")

print()
print("Takeaway: with little noise (t=100) even a weak model rebuilds well;")
print("with lots of noise (t=900) the same relative error wrecks the signal.")
print("That's why generation iterates: remove a little noise many times,")
print("not a lot at once (hence the chapter's 'accelerated samplers').")
