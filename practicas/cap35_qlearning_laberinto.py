# -*- coding: utf-8 -*-
"""practicas/cap35_qlearning_laberinto.py — Capítulo 35: Q-learning en el pasillo.

Ejecuta:  python cap35_qlearning_laberinto.py           (pasillo del capítulo)
          python cap35_qlearning_laberinto.py --trampa  (con castigo en la casilla B)
Requisitos: solo la librería estándar.

Qué practicas:
  1. El pasillo de 4 casillas del capítulo, con la ecuación de actualización real
     (aquí la variante con coste de -1 por paso, en lugar de +10 al llegar).
  2. El efecto de gamma: si bajas gamma de 0.9 a 0.1, el agente se vuelve miope.
  3. Cómo una penalización (-10) cambia la política sin cambiar el objetivo.

Rompe una cosa: cambia alpha a 0.05 y mira cuántos episodios necesita
para estabilizarse.
"""

import random

random.seed(11)

PASO_NORMAL = -1.0      # coste de moverse
PASO_FINAL = 0.0        # llegar a la meta no cuesta
TRAMPA_B = 0.0          # penalización opcional en la casilla B (1 = con --trampa)

def episodio(Q, alpha, gamma, inicio, meta=3, n_casillas=4, epsilon=0.2, max_pasos=50):
    s = inicio
    for _ in range(max_pasos):
        # epsilon-greedy sobre las dos acciones: 0 = ir a la izquierda, 1 = derecha
        if random.random() < epsilon:
            a = random.choice((0, 1))
        else:
            a = max((0, 1), key=lambda k: Q[s][k])
        s2 = min(n_casillas - 1, max(0, s + (1 if a else -1)))
        if s2 == meta:
            r, fin = PASO_FINAL, True
        elif s2 == 1 and TRAMPA_B:
            r, fin = -10.0, False
        else:
            r, fin = PASO_NORMAL, False
        futuro = 0.0 if fin else max(Q[s2])
        Q[s][a] += alpha * (r + gamma * futuro - Q[s][a])
        if fin:
            return 1
        s = s2
    return 0

def main():
    import sys
    global TRAMPA_B
    if "--trampa" in sys.argv:
        TRAMPA_B = 1

    for gamma in (0.9, 0.1):
        Q = [[0.0, 0.0] for _ in range(4)]
        exitos = 0
        for _ in range(200):
            exitos += episodio(Q, alpha=0.5, gamma=gamma, inicio=0)
        print("=" * 62)
        print(f"Q-learning en el pasillo | gamma = {gamma} | "
              f"trampa en B: {'SÍ' if TRAMPA_B else 'no'} | episodios con meta: {exitos}/200")
        print("=" * 62)
        print("     casilla:      A        B        C        META")
        for accion, nombre in ((0, "izquierda"), (1, "derecha")):
            valores = [f"{Q[i][accion]:7.2f}" for i in range(4)]
            print(f"  Q_{nombre:<9} {''.join(valores)}")
        politica = ["<- o ->" if abs(Q[i][1] - Q[i][0]) < 1e-9
                    else ("->" if Q[i][1] > Q[i][0] else "<-") for i in range(4)]
        print(f"  política greedy:  {politica}")
        print()

    print("Lectura: con gamma = 0.9 el agente ve la meta 'desde lejos'")
    print("(los valores crecen hacia la meta); con gamma = 0.1 es miope y")
    print("solo reacciona a la recompensa inmediata. Gamma decide")
    print("cuánto pesa el futuro en cada casilla.")

if __name__ == "__main__":
    main()
