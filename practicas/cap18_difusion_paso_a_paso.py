# -*- coding: utf-8 -*-
"""practicas/cap18_difusion_paso_a_paso.py — Capítulo 18: difusión en 1D, con lápiz.

Ejecuta:  python cap18_difusion_paso_a_paso.py
Requisitos: solo la librería estándar.

Qué practicas (sin entrenar nada: la geometría del proceso):
  1. El ruido hacia adelante: x_t = sqrt(abar_t)*x0 + sqrt(1-abar_t)*eps.
  2. Qué significa "predecir el ruido": si el modelo adivina eps, recupera x0.
  3. Por qué un modelo de ruido imperfecto basta: el error crece con el ruido.

Rompe una cosa: cambia la cantidad de pasos T (p. ej. 20 en vez de 1000) y
predice si la curva de ruido se vuelve más brusca o más suave.
"""

import math
import random

random.seed(7)

T = 1000
BETA_INICIO, BETA_FIN = 1e-4, 0.02

def senal(x):
    """Nuestra 'imagen' de juguete: una onda suave en 64 puntos."""
    return [math.sin(2 * math.pi * 3 * v / 64) for v in range(x)]

def abar_de(t):
    """abar_t = producto de (1 - beta_i) para i <= t (cuánta señal sobrevive)."""
    a = 1.0
    for i in range(1, t + 1):
        beta = BETA_INICIO + (BETA_FIN - BETA_INICIO) * i / T
        a *= (1 - beta)
    return a

def ruido():
    return random.gauss(0, 1)

x0 = senal(64)

print("=" * 62)
print("DIFUSIÓN EN 1D: la señal es una onda de 64 puntos")
print("=" * 62)

print("\n[1] Cuánta señal sobrevive al ruido (abar_t) en distintos pasos t:")
for t in (0, 100, 300, 600, 900, 1000):
    print(f"    t = {t:<5} abar_t = {abar_de(t):.4f}   (1 = señal intacta)")

print("\n[2] Añadir ruido hacia adelante y RECUPERAR la señal suponiendo")
print("    que el modelo predijo el ruido con cierto error:")

for nivel in (100, 600, 900):
    abar = abar_de(nivel)
    eps = [ruido() for _ in x0]
    x_t = [
        math.sqrt(abar) * s + math.sqrt(1 - abar) * e
        for s, e in zip(x0, eps)
    ]
    # El "modelo" predice el ruido con un error del 10% (modelo decente)
    # o del 40% (modelo flojo). x0_hat = (x_t - sqrt(1-abar)*eps_hat)/sqrt(abar)
    linea = []
    for err in (0.10, 0.40):
        eps_hat = [e * (1 + err) for e in eps]
        x0_hat = [
            (xt - math.sqrt(1 - abar) * eh) / math.sqrt(abar)
            for xt, eh in zip(x_t, eps_hat)
        ]
        mse = sum((a - b) ** 2 for a, b in zip(x0, x0_hat)) / len(x0)
        linea.append(f"error modelo {int(err * 100)}%: MSE = {mse:.3f}")
    print(f"    t = {nivel:<4} {' | '.join(linea)}")

print()
print("Lectura: con poco ruido (t=100) hasta un modelo flojo reconstruye bien;")
print("con mucho ruido (t=900) el mismo error relativo destroza la señal.")
print("Por eso la generación itera: quitar un poco de ruido muchas veces,")
print("no mucha ruido de golpe (de ahí los 'samplers acelerados' del capítulo).")
