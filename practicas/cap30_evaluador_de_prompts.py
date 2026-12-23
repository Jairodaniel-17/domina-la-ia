# -*- coding: utf-8 -*-
"""practicas/cap30_evaluador_de_prompts.py — Capítulo 30: evaluar prompts con un golden set.

Ejecuta:  python cap30_evaluador_de_prompts.py
Requisitos: solo la librería estándar.

Qué practicas:
  1. Construir un conjunto de evaluación (golden set) con criterios medibles.
  2. Puntuar salidas de forma automática: reglas duras antes que opiniones.
  3. Comparar dos versiones de prompt con win-rate, como en producción.

Este harness funciona sin API: las salidas de ejemplo están simuladas.
Cuando tengas un modelo real, sustituye la función responder() por una
llamada de verdad (el esqueleto de la API del capítulo 34 sirve).
"""

GOLDEN_SET = [
    {
        "entrada": "Resume: la factura 2231 venció el 5 de marzo y suma 340 EUR.",
        "debe_contener": ["2231", "340"],
        "no_debe_contener": ["EUR 340", "340 euros"],  # formato exigido por el ERP
        "max_palabras": 25,
    },
    {
        "entrada": "Resume: el cliente Valdez pidió reprogramar la entrega al viernes.",
        "debe_contener": ["Valdez", "viernes"],
        "no_debe_contener": [],
        "max_palabras": 25,
    },
    {
        "entrada": "Resume: se aprobó el presupuesto del área de marketing por 12.000 EUR.",
        "debe_contener": ["marketing", "12.000"],
        "no_debe_contener": [],
        "max_palabras": 25,
    },
]

PROMPT_A = "Resume el mensaje."                       # vago, a propósito
PROMPT_B = ("Resume en máximo 20 palabras. Conserva cifras, nombres y fechas "
            "exactamente como aparecen.")

# Respuestas simuladas, una por caso. Las del prompt vago pierden datos, como
# suele pasar cuando nadie pide conservarlos; en el caso 2 acierta igual.
SIMULADAS = {
    PROMPT_A: [
        "Hay una factura vencida en marzo por 340 euros.",
        "El cliente Valdez quiere pasar la entrega al viernes.",
        "El área de marketing ya tiene su presupuesto aprobado.",
    ],
    PROMPT_B: [
        "Factura 2231: venció el 5 de marzo, 340 EUR.",
        "Valdez pide reprogramar la entrega al viernes.",
        "Aprobado el presupuesto de marketing: 12.000 EUR.",
    ],
}

def responder(prompt, entrada):
    """Simulación: en producción, aquí va tu llamada al modelo."""
    indice = [caso["entrada"] for caso in GOLDEN_SET].index(entrada)
    return SIMULADAS[prompt][indice]

def puntuar(caso, salida):
    """Devuelve (puntos, maximo, detalle). Reglas duras, cero opiniones."""
    puntos, detalle = 0, []
    maximo = 0
    for c in caso["debe_contener"]:
        maximo += 1
        ok = c in salida
        puntos += ok
        detalle.append(f"{'OK ' if ok else 'FALLO'} contiene '{c}'")
    for c in caso["no_debe_contener"]:
        maximo += 1
        ok = c not in salida
        puntos += ok
        detalle.append(f"{'OK ' if ok else 'FALLO'} evita '{c}'")
    maximo += 1
    ok = len(salida.split()) <= caso["max_palabras"]
    puntos += ok
    detalle.append(f"{'OK ' if ok else 'FALLO'} longitud <= {caso['max_palabras']} palabras")
    return puntos, maximo, detalle

def main():
    print("=" * 62)
    print("EVALUADOR DE PROMPTS CON GOLDEN SET")
    print("=" * 62)

    ganadas = {"A": 0, "B": 0, "empate": 0}
    for i, caso in enumerate(GOLDEN_SET, 1):
        print(f"\nCaso {i}: {caso['entrada'][:52]}...")
        sa = responder(PROMPT_A, caso["entrada"])
        sb = responder(PROMPT_B, caso["entrada"])
        pa, _, da = puntuar(caso, sa)
        pb, _, db = puntuar(caso, sb)
        print(f"    A: {pa} pts | {sa[:48]}")
        for d in da:
            if d.startswith("FALLO"):
                print(f"       {d}")
        print(f"    B: {pb} pts | {sb[:48]}")
        for d in db:
            if d.startswith("FALLO"):
                print(f"       {d}")
        ganadas["A" if pa > pb else "B" if pb > pa else "empate"] += 1

    total = len(GOLDEN_SET)
    print("\n" + "=" * 62)
    print(f"WIN-RATE: A {ganadas['A']}/{total} | B {ganadas['B']}/{total} | empates {ganadas['empate']}")
    print("Lectura: B gana donde A pierde un dato (el número de factura, el importe).")
    print("Con solo 3 casos esto es una pista, no una prueba: amplía el golden set")
    print("con tus propios mensajes antes de cambiar un prompt en producción.")

if __name__ == "__main__":
    main()
