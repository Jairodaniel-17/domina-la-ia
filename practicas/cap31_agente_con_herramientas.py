# -*- coding: utf-8 -*-
"""practicas/cap31_agente_con_herramientas.py — Capítulo 31: el bucle de un agente, sin API.

Ejecuta:  python cap31_agente_con_herramientas.py
Requisitos: solo la librería estándar.

Qué practicas:
  1. El bucle agente: pensar -> llamar herramienta -> observar -> decidir.
  2. Los frenos que el capítulo considera no negociables: límite de pasos,
     umbral de aprobación humana y traza completa.
  3. Leer una traza agéntica con ojo crítico.

El 'cerebro' aquí es un planificador de reglas (determinista) para que corra
sin API. En un agente real, cada 'decidir' es una llamada al LLM.
"""

UMBRAL_APROBACION_HUMANA = 200.0   # EUR: por encima, pide permiso
MAX_PASOS = 8                      # freno contra bucles infinitos

# ---------- Herramientas (mock): entradas y salidas reales, sin red ----------

PEDIDOS = {
    "7741": {"cliente": "Lucía M.", "articulo": "Monstera deliciosa", "importe": 34.90,
             "estado": "entregado", "incidencia": "llegó rota"},
    "8130": {"cliente": "Andrés P.", "articulo": "Maceta XL", "importe": 240.00,
             "estado": "entregado", "incidencia": "llegó rota"},
}
POLITICA = ("Reembolso completo si el artículo llega dañado y el importe es "
            "menor o igual a 200 EUR. Por encima, aprobación humana.")

def t_buscar_pedido(pedido_id):
    p = PEDIDOS.get(pedido_id)
    return p or {"error": "pedido no encontrado"}

def t_leer_politica(tema):
    return POLITICA if tema == "reembolsos" else {"error": "tema sin política"}

def t_emitir_reembolso(pedido_id, importe, aprobado_por_humano=False):
    if importe > UMBRAL_APROBACION_HUMANA and not aprobado_por_humano:
        return {"resultado": "BLOQUEADO", "motivo": "requiere aprobación humana"}
    return {"resultado": "OK", "reembolsado": importe, "pedido": pedido_id}

HERRAMIENTAS = {
    "buscar_pedido": t_buscar_pedido,
    "leer_politica": t_leer_politica,
    "emitir_reembolso": t_emitir_reembolso,
}

# ---------- El 'cerebro' de reglas (en un agente real: llamadas al LLM) ----------

def decidir(paso, memoria):
    """Devuelve (accion, argumentos). Reglas fijas que imitan al LLM del capítulo."""
    pedido = memoria.get("pedido")
    if pedido is None:
        return "buscar_pedido", {"pedido_id": "7741"}
    if memoria.get("politica") is None:
        return "leer_politica", {"tema": "reembolsos"}
    if memoria.get("reembolso") is None:
        importe = pedido["importe"]
        if importe > UMBRAL_APROBACION_HUMANA:
            return "emitir_reembolso", {"pedido_id": pedido["id"], "importe": importe}
        return "emitir_reembolso", {"pedido_id": pedido["id"], "importe": importe}
    return "FIN", {}

def ejecutar(accion, args, memoria):
    if accion == "buscar_pedido":
        p = HERRAMIENTAS[accion](**args)
        if "error" not in p:
            p["id"] = args["pedido_id"]
            memoria["pedido"] = p
        return p
    if accion == "leer_politica":
        pol = HERRAMIENTAS[accion](**args)
        memoria["politica"] = pol
        return pol
    if accion == "emitir_reembolso":
        humano = memoria["pedido"]["importe"] > UMBRAL_APROBACION_HUMANA
        r = HERRAMIENTAS[accion](aprobado_por_humano=humano, **args)
        memoria["reembolso"] = r
        return r
    return {}

def main():
    print("=" * 62)
    print("TRAZA COMPLETA DEL AGENTE (tarea: 'mi monstera llegó rota, 34,90 EUR')")
    print("=" * 62)
    memoria = {}
    for paso in range(1, MAX_PASOS + 1):
        accion, args = decidir(paso, memoria)
        if accion == "FIN":
            print(f"[paso {paso}] FIN — redacción final al cliente")
            break
        print(f"[paso {paso}] LLAMA  {accion}({args})")
        obs = ejecutar(accion, args, memoria)
        print(f"[paso {paso}] OBSERVA {obs}")
    else:
        print("FRENOS: se agotó MAX_PASOS sin terminar. Así se evita el bucle AutoGPT.")

    print()
    print("Lectura de la traza (hazlo con ojo crítico):")
    print("  1. El agente NO reembolsó de inmediato: primero verificó reglas.")
    print("  2. La política y el umbral de 200 EUR son los 'frenos' invisibles.")
    print("  3. Cambia el importe del pedido 8130 en el código y vuelve a correr:")
    print("     el reembolso grande pide aprobación humana. Eso es diseño de agente.")

if __name__ == "__main__":
    main()
