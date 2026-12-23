# -*- coding: utf-8 -*-
"""practicas/cap34_presupuesto_modelo_local.py — Capítulo 34: ¿qué modelo me cabe?

Ejecuta:  python cap34_presupuesto_modelo_local.py
Requisitos: solo la librería estándar.

Qué practicas:
  1. La aritmética de memoria: bytes = parámetros x bytes/param según cuantización.
  2. El margen del 20% para contexto (KV cache) que el capítulo recomienda no olvidar.
  3. Elegir entre tamaños de modelo reales sin adivinar.

Rompe una cosa: intenta meter un 14B en 8 GB con q4. El script te dirá por
qué no. Ese 'no' es exactamente la tabla de decisión del capítulo.
"""

CATALOGO = [  # (nombre, parámetros en miles de millones) — referencia 2025-2026
    ("qwen3:0.6b", 0.6), ("qwen3:1.7b", 1.7), ("llama3.2:3b", 3),
    ("qwen3:4b", 4), ("llama3.1:8b", 8), ("qwen3:14b", 14),
    ("qwen3:32b", 32), ("llama3.3:70b", 70),
]

CUANTIZACION = {  # bytes por parámetro aproximados, de más a menos precisa
    "fp16 (sin cuantizar)": 2.0,
    "q8": 1.0,
    "q4": 0.55,   # los bloques q4 reales llevan algo de overhead
}

MARGEN_CONTEXTO = 0.20  # 20% extra para KV cache y ventanas de contexto

def cabe_en(gb_disponibles):
    usables = gb_disponibles * (1 - MARGEN_CONTEXTO)
    filas = []
    for nombre, n in CATALOGO:
        mejor = None
        for etiqueta, bpp in CUANTIZACION.items():
            gb_necesarios = n * bpp
            if gb_necesarios <= usables:
                mejor = (etiqueta, gb_necesarios)
                break  # la primera que cabe es la más precisa
        filas.append((nombre, n, mejor))
    return filas

print("=" * 62)
print("¿QUÉ MODELO ME CABE? (memoria total = RAM o VRAM dedicada)")
print("=" * 62)

try:
    gb = float(input("\nGB de memoria disponibles (ej: 8, 16, 24): ") or 16)
except ValueError:
    gb = 16.0

print(f"\nCon {gb} GB (reservando 20% para contexto):\n")
print(f"  {'MODELO':<16}{'PARÁMS':>8}   VEREDICTO")
for nombre, n, mejor in cabe_en(gb):
    if mejor:
        et, gb_nec = mejor
        print(f"  {nombre:<16}{n:>6.1f}B   SÍ, en {et} (~{gb_nec:.1f} GB)")
    else:
        print(f"  {nombre:<16}{n:>6.1f}B   no cabe")

print()
print("Lectura: el cuello de botella es bytes = parámetros x bytes/param;")
print("por eso un 8B en q4 (~4.4 GB) cabe donde el fp16 (16 GB) no.")
print("Siguiente paso del capítulo: descargarlo y probarlo de verdad:")
print("    ollama pull llama3.1:8b     ollama run llama3.1:8b")
