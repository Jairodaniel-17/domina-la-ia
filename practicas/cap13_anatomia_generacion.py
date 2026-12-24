# -*- coding: utf-8 -*-
"""practicas/cap13_anatomia_generacion.py — Capítulo 13: anatomía de una generación.

Ejecuta:  python cap13_anatomia_generacion.py
Requisitos: solo la librería estándar.

Qué practicas:
  1. Logits -> softmax -> distribución de probabilidad sobre el vocabulario.
  2. Temperatura y top-p: cómo cambian la distribución y el muestreo.
  3. El cálculo de la factura de una llamada a la API, como en el capítulo.

Rompe una cosa: añade un candidato al vocabulario y predice cómo cambia la
probabilidad de "París" ANTES de correr.
"""

import math
import random

random.seed(42)  # reproducible: el capítulo explica por qué "determinismo imposible"

# Los mismos candidatos de la tabla del capítulo. "(resto)" junta en una sola
# fila a los demás tokens del vocabulario, para que las cuentas cuadren.
LOGITS = {
    "París": 12.4,
    "París.": 11.3,
    "Paris": 10.1,
    "la": 9.8,
    "(resto)": 10.15,
}

PREGUNTA = "La capital de Francia es"

def softmax(logits, temperatura=1.0):
    """Convierte logits en probabilidades. T alta = más plano; T baja = más pico."""
    escalados = {k: v / temperatura for k, v in logits.items()}
    m = max(escalados.values())                      # truco de estabilidad numérica
    exps = {k: math.exp(v - m) for k, v in escalados.items()}
    total = sum(exps.values())
    return {k: v / total for k, v in exps.items()}

def top_p(distribucion, p=0.9):
    """Mantiene los candidatos más probables cuya suma alcanza p."""
    orden = sorted(distribucion.items(), key=lambda kv: -kv[1])
    salida, acumulado = {}, 0.0
    for k, v in orden:
        salida[k] = v
        acumulado += v
        if acumulado >= p:
            break
    total = sum(salida.values())
    return {k: v / total for k, v in salida.items()}

def muestrear(distribucion):
    r, acumulado = random.random(), 0.0
    for k, v in distribucion.items():
        acumulado += v
        if r <= acumulado:
            return k
    return list(distribucion)[-1]

print("=" * 62)
print(f'Pregunta: "{PREGUNTA} ..."')
print("=" * 62)

print("\n[1] Distribución base (softmax de los logits)")
base = softmax(LOGITS)
for k, v in sorted(base.items(), key=lambda kv: -kv[1]):
    print(f"    {k:<10} {v * 100:6.2f}%")

print("\n[2] Muestreo greedy (T = 0.1, casi argmax) — 10 generaciones")
d_t0 = softmax(LOGITS, temperatura=0.1)
print("    " + ", ".join(muestrear(d_t0) for _ in range(10)))

print("\n[3] Muestreo con T = 1.2 — 10 generaciones (más variado)")
d_t12 = softmax(LOGITS, temperatura=1.2)
print("    " + ", ".join(muestrear(d_t12) for _ in range(10)))

print("\n[4] top-p = 0.9 aplicado a la distribución base")
recortada = top_p(base, p=0.9)
for k, v in sorted(recortada.items(), key=lambda kv: -kv[1]):
    print(f"    {k:<10} {v * 100:6.2f}%   (renormalizado tras recortar)")

print("\n[5] La factura, como en el capítulo (entrada 4100 tokens, salida 300,")
print("    precios 1.00 USD/M de entrada y 3.00 USD/M de salida)")
ENTRADA, SALIDA = 4100, 300
P_IN, P_OUT = 1.00, 3.00
costo = ENTRADA / 1e6 * P_IN + SALIDA / 1e6 * P_OUT
print(f"    costo = ({ENTRADA}/1e6)*{P_IN} + ({SALIDA}/1e6)*{P_OUT} = {costo:.4f} USD")
mensual_1k = costo * 1000 * 30
print(f"    Si tu app hace 1000 llamadas/día: ~{mensual_1k:,.0f} USD/mes")
print("    Presupuesta en tokens, nunca en palabras.")

print()
print("Rompe una cosa: agrega 'Madrid': 9.0 a LOGITS y compara la probabilidad")
print("de 'París' antes y después. ¿Por qué baja si Madrid casi no compite?")
