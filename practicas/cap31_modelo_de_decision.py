# -*- coding: utf-8 -*-
"""practicas/cap31_modelo_de_decision.py — Capítulo 31: enrutar sin generar texto.

Ejecuta:  python cap31_modelo_de_decision.py                 (checkpoint multilingüe)
          python cap31_modelo_de_decision.py --modelo raiz   (checkpoint en inglés)
Requisitos: torch, transformers, huggingface_hub y safetensors (pip install -U ...).
            Descarga ~0,6 GB (multilingüe) o ~1,7 GB (raíz) la primera vez.
            GPU opcional: en CPU funciona, solo es más lento.

Qué practicas:
  1. Un modelo de decisión (Laya, Apache 2.0) que elige una categoría entre
     opciones y devuelve probabilidades, sin redactar una sola palabra.
  2. Enrutar 10 mensajes de soporte a 3 colas y medir la latencia de cada uno.
  3. Usar la confianza para decidir cuándo escalar a una persona.

Aviso: el repositorio del modelo trae su propio código de inferencia
(rl_agent_api.py y rl_common.py) y este script lo importa. Ejecutar código de un
repositorio es como `trust_remote_code=True`: por eso se fija una revisión
concreta y conviene que leas esos dos archivos antes (son cortos).
"""
import argparse
import os
import statistics
import sys
import time

from huggingface_hub import snapshot_download

REPO = "convaiinnovations/laya"
REVISION = "7b928d828b7b0e022f929d9bd2e44165aa270148"  # versión probada (3-oct-2026)
CARPETA = {"raiz": "", "multilingual": "multilingual/"}
UMBRAL_CONFIANZA = 0.5  # por debajo, el ticket va a una persona

PREGUNTA = {
    "cola": {
        "type": "choice",
        "instructions": "¿A qué equipo de soporte debe ir este mensaje?",
        "criteria": {
            "facturacion": "cobros, facturas, reembolsos, métodos de pago",
            "tecnico": "errores de la aplicación, acceso, contraseñas, fallos",
            "envios": "pedidos, entregas, paquetes, direcciones, retrasos",
        },
    }
}

# (mensaje, cola correcta): la etiqueta solo sirve para contar aciertos.
MENSAJES = [
    ("Me cobraron dos veces el mismo mes en la tarjeta.", "facturacion"),
    ("La aplicación se cierra sola cuando abro el carrito.", "tecnico"),
    ("Mi paquete lleva una semana en tránsito y no avanza.", "envios"),
    ("¿Pueden enviarme la factura con mi número de contribuyente?", "facturacion"),
    ("No puedo iniciar sesión: dice que mi contraseña es incorrecta.", "tecnico"),
    ("Quiero cambiar la dirección de entrega de mi pedido.", "envios"),
    ("Pedí el reembolso hace diez días y todavía no lo veo.", "facturacion"),
    ("El código de verificación nunca me llega al correo.", "tecnico"),
    ("El repartidor dejó el pedido en otra casa.", "envios"),
    ("Hola, ¿siguen abiertos los domingos?", None),  # no encaja en ninguna
]


def cargar(modelo):
    sub = CARPETA[modelo]
    patrones = ["rl_agent_api.py", "rl_common.py", sub + "rl_agent_config.json",
                sub + "model.safetensors", sub + "encoder/*", sub + "tokenizer/*"]
    raiz = snapshot_download(REPO, revision=REVISION, allow_patterns=patrones)
    sys.path.insert(0, raiz)  # para importar el código de inferencia del repo
    from rl_agent_api import RLAgent
    return RLAgent(os.path.join(raiz, sub))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", choices=sorted(CARPETA), default="multilingual")
    args = ap.parse_args()

    t0 = time.perf_counter()
    agente = cargar(args.modelo)
    print(f"Checkpoint '{args.modelo}' en {agente.device} "
          f"(carga: {time.perf_counter() - t0:.1f} s)\n")
    agente.system_one("calentamiento", PREGUNTA)  # la 1.ª llamada siempre es lenta

    latencias, aciertos, etiquetados = [], 0, 0
    print(f"{'ms':>6}  {'elige':<12} {'conf.':>5}  {'destino':<12} mensaje")
    for texto, correcta in MENSAJES:
        t = time.perf_counter()
        r = agente.system_one(texto, PREGUNTA)["answers"]["cola"]
        ms = (time.perf_counter() - t) * 1000
        latencias.append(ms)
        destino = r["choice"] if r["confidence"] >= UMBRAL_CONFIANZA else "persona"
        if correcta:
            etiquetados += 1
            aciertos += r["choice"] == correcta
        print(f"{ms:6.0f}  {r['choice']:<12} {r['confidence']:5.2f}  {destino:<12} {texto}")

    print(f"\nAciertos: {aciertos}/{etiquetados} (el último mensaje no tiene cola correcta)")
    print(f"Latencia: mediana {statistics.median(latencias):.0f} ms, "
          f"máxima {max(latencias):.0f} ms. Tokens de salida: 0.")


if __name__ == "__main__":
    main()
