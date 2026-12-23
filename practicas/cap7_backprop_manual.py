# -*- coding: utf-8 -*-
"""practicas/cap7_backprop_manual.py — Capítulo 7: backpropagation a mano y verificación numérica.

Ejecuta:  python cap7_backprop_manual.py
Requisitos: solo la librería estándar.

Qué practicas:
  1. Forward y backward a mano sobre L(x) = (3x - 11)^2, exactamente como el capítulo.
  2. Verificación numérica del gradiente con diferencias finitas (empujar x un poco y mirar).
  3. Dos parámetros acoplados y el efecto de la tasa de aprendizaje eta.

Rompe una cosa: cambia eta a 0.1 y predice ANTES si la pérdida baja u oscila.
"""

def loss_1d(x):
    a = 3 * x - 11      # capa interna
    L = a * a           # pérdida L = a^2
    return a, L

def grad_1d(x):
    a, L = loss_1d(x)
    dL_da = 2 * a       # regla de la cadena: derivada exterior
    da_dx = 3           # derivada interior
    return dL_da * da_dx

def grad_numerico_1d(x, h=0.01):
    _, L1 = loss_1d(x + h)
    _, L0 = loss_1d(x)
    return (L1 - L0) / h

print("=" * 62)
print("PARTE 1 — Un parámetro: L(x) = (3x - 11)^2")
print("=" * 62)
x = 5.0
a, L = loss_1d(x)
g = grad_1d(x)
gn = grad_numerico_1d(x)
print(f"x = {x}  ->  a = 3x-11 = {a}  ->  L = a^2 = {L}")
print(f"Gradiente analítico : {g}")
print(f"Gradiente numérico  : {gn}  (empujando x a {x + 0.01})")
print(f"¿Coinciden (±0.5)?  : {abs(g - gn) < 0.5}")

print()
print("=" * 62)
print("PARTE 2 — Dos parámetros: L(x, b) = (3x + b - 11)^2")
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
print(f"Inicio x = {x}, b = {b}  ->  L = {L0}")
print(f"Gradientes: dL/dx = {gx}, dL/db = {gb}")

for eta in (0.1, 0.05, 0.025, 0.01):
    xe, be = x, b
    trayectoria = [loss_2d(xe, be)]
    for _ in range(6):
        dx, db = grads_2d(xe, be)
        xe -= eta * dx
        be -= eta * db
        trayectoria.append(round(loss_2d(xe, be), 4))
    print(f"eta = {eta:<6} L por paso: {trayectoria}")

print()
print("Lectura: con eta grande la pérdida OSCILA (acelerador atascado);")
print("con eta pequeña baja estable. ¿Cuál es el eta más grande que converge aquí?")
