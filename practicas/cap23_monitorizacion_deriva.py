# -*- coding: utf-8 -*-
"""practicas/cap23_monitorizacion_deriva.py — Capítulo 23: detectar deriva con PSI.

Ejecuta:  python cap23_monitorizacion_deriva.py
Requisitos: solo la librería estándar.

Qué practicas:
  1. Comparar la distribución de una feature entre referencia y hoy.
  2. Calcular el PSI (Population Stability Index), la métrica de deriva más usada.
  3. Interpretar umbrales: < 0.10 estable, 0.10-0.25 vigilar, > 0.25 actuar.

Rompe una cosa: cambia la media del escenario "post-cambio" y encuentra el
valor exacto donde el PSI cruza 0.25. Acabas de calibrar tu alerta.
"""

import math
import random

random.seed(3)

def muestrear_normal(media, desv, n=5000):
    return [random.gauss(media, desv) for _ in range(n)]

def calcular_bordes(datos_ref, n_bins=10):
    """Bordes de bins por cuantiles de la referencia (deciles)."""
    ordenados = sorted(datos_ref)
    return [
        ordenados[int(i * len(ordenados) / n_bins)]
        for i in range(1, n_bins)
    ]

def histograma(datos, bordes):
    cuentas = [0] * (len(bordes) + 1)
    for d in datos:
        idx = 0
        while idx < len(bordes) and d > bordes[idx]:
            idx += 1
        cuentas[idx] += 1
    total = len(datos)
    return [c / total for c in cuentas]

def psi(ref, act, bordes):
    """PSI = sum (p_act - p_ref) * ln(p_act / p_ref), con suavizado."""
    p_ref = histograma(ref, bordes)
    p_act = histograma(act, bordes)
    total = 0.0
    for a, b in zip(p_ref, p_act):
        a = max(a, 1e-6)   # suavizado para no dividir por cero
        b = max(b, 1e-6)
        total += (b - a) * math.log(b / a)
    return total

def interpretar(psi_val):
    if psi_val < 0.10:
        return "estable, sin acción"
    if psi_val < 0.25:
        return "VIGILAR: deriva moderada"
    return "ACTUAR: deriva fuerte, investiga y considera reentrenar"

print("=" * 62)
print("DETECCIÓN DE DERIVA CON PSI (feature: edad de los clientes)")
print("=" * 62)

referencia = muestrear_normal(40, 12)

escenarios = [
    ("sin cambio (semana normal)", 40, 12),
    ("deriva leve (campaña jóvenes)", 37, 12),
    ("deriva fuerte (bug en el ETL)", 52, 20),
]

bordes = calcular_bordes(referencia)
for nombre, media, desv in escenarios:
    actual = muestrear_normal(media, desv)
    valor = psi(referencia, actual, bordes)
    print(f"\n  {nombre}:")
    print(f"    PSI = {valor:.3f}  ->  {interpretar(valor)}")

print()
print("Lectura: el modelo no 'se rompe' de golpe; la materia prima que ve")
print("cambia poco a poco. El PSI es el detector de humo del capítulo 23:")
print("no dice POR QUÉ cambió, solo te avisa de que debes ir a mirar.")
