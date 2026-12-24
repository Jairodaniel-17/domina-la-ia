# -*- coding: utf-8 -*-
"""practice/ch7_manual_backprop.py — Chapter 7: backpropagation by hand and a numerical check.

Run:  python ch7_manual_backprop.py
Requirements: standard library only.

What you practice:
  1. Forward and backward by hand on L(x) = (3x - 11)^2, exactly as in the chapter.
  2. Numerical check of the gradient with finite differences (nudge x a little and look).
  3. Two coupled parameters and the effect of the learning rate eta.

Break something: change eta to 0.1 and predict FIRST whether the loss drops or oscillates.
"""

def loss_1d(x):
    a = 3 * x - 11      # inner layer
    L = a * a           # loss L = a^2
    return a, L

def grad_1d(x):
    a, L = loss_1d(x)
    dL_da = 2 * a       # chain rule: outer derivative
    da_dx = 3           # inner derivative
    return dL_da * da_dx

def numeric_grad_1d(x, h=0.01):
    _, L1 = loss_1d(x + h)
    _, L0 = loss_1d(x)
    return (L1 - L0) / h

print("=" * 62)
print("PART 1 — One parameter: L(x) = (3x - 11)^2")
print("=" * 62)
x = 5.0
a, L = loss_1d(x)
g = grad_1d(x)
gn = numeric_grad_1d(x)
print(f"x = {x}  ->  a = 3x-11 = {a}  ->  L = a^2 = {L}")
print(f"Analytical gradient : {g}")
print(f"Numerical gradient  : {gn}  (nudging x to {x + 0.01})")
print(f"Match (±0.5)?       : {abs(g - gn) < 0.5}")

print()
print("=" * 62)
print("PART 2 — Two parameters: L(x, b) = (3x + b - 11)^2")
print("=" * 62)

def loss_2d(x, b):
    s = 3 * x + b - 11
    return s * s

def grads_2d(x, b):
    s = 3 * x + b - 11
    return 2 * s * 3, 2 * s * 1   # dL/dx, dL/db

x, b = 5.0, -2.0
L0 = loss_2d(x, b)
gx, gb = grads_2d(x, b)
print(f"Start x = {x}, b = {b}  ->  L = {L0}")
print(f"Gradients: dL/dx = {gx}, dL/db = {gb}")

for eta in (0.1, 0.05, 0.025, 0.01):
    xe, be = x, b
    path = [loss_2d(xe, be)]
    for _ in range(6):
        dx, db = grads_2d(xe, be)
        xe -= eta * dx
        be -= eta * db
        path.append(round(loss_2d(xe, be), 4))
    print(f"eta = {eta:<6} L per step: {path}")

print()
print("Reading it: with a large eta the loss OSCILLATES (stuck gas pedal);")
print("with a small eta it falls steadily. What's the largest eta that converges here?")
