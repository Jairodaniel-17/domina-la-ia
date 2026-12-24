# Práctica · Capítulo 31 — Enrutar sin generar texto (modelo de decisión Laya)

Acompaña la sección «Modelos de decisión: cuando no hace falta generar texto».

## Qué vas a hacer

Descargar **Laya** (Convai Innovations, Apache 2.0) y usarlo como primer paso de un agente de soporte: enrutar 10 mensajes en español a tres colas (`facturacion`, `tecnico`, `envios`), medir la latencia de cada decisión y mandar a una persona los casos con confianza baja.

## Requisitos

- Python 3.10 a 3.13. Desde la carpeta `practicas/`, en tu entorno virtual (ver [README.md](README.md)):
  `pip install -r requirements-cap31.txt`
- En Mac con procesador Intel no hay PyTorch 2.11: esta práctica no corre ahí.
- Disco: ~0,6 GB (checkpoint multilingüe) o ~1,7 GB (checkpoint en inglés, `--modelo raiz`).
- GPU opcional. En CPU funciona igual, con latencias de cientos de milisegundos.
- Si la carga se queda colgada y tienes TensorFlow instalado: `USE_TF=0` antes de ejecutar.

## Cómo se ejecuta

```bash
cd practicas
python cap31_modelo_de_decision.py                 # checkpoint multilingüe (por defecto)
python cap31_modelo_de_decision.py --modelo raiz   # checkpoint en inglés, para comparar
```

El script fija una revisión concreta del repositorio del modelo e importa su código de inferencia (`rl_agent_api.py`, `rl_common.py`). Léelos antes: ejecutar código de un repositorio es confiar en su autor.

## Resultado verificado (13-oct-2026, RTX 3050 6 GB, torch 2.11, transformers 4.57)

| Checkpoint | Aciertos (de 9 con etiqueta) | Enviados a persona (de 10) | Latencia mediana | Máxima |
|---|---|---|---|---|
| `multilingual` (mmBERT-base) | 8 | 3 | 21 ms | 38 ms |
| raíz en inglés (ModernBERT-large) | 7 | 8 | 31 ms | 38 ms |

Lectura: el checkpoint en inglés *elige* casi igual de bien en español, pero con confianzas tan bajas que casi todo acaba en manos de una persona. El multilingüe solo duda donde un humano también dudaría (el saludo que no encaja en ninguna cola, el repartidor que entregó en otra casa) y en un error real: confundió un reembolso con un problema técnico, con confianza 0,44, así que el umbral lo frenó. Tus milisegundos dependerán de tu hardware: lo que importa es el orden de magnitud frente a un LLM que redacta.

En CPU (comprobado el 24-dic-2026 con las mismas versiones) el multilingüe da los mismos 8 aciertos, con una mediana de ~125 ms; el checkpoint en inglés da 6 en lugar de 7, porque en varios mensajes su confianza es casi cero y cualquier diferencia de redondeo cambia la elección.

## Rómpelo a propósito

1. Sube `UMBRAL_CONFIANZA` a 0,8. ¿Cuántos mensajes van ahora a una persona? ¿Cuál es el umbral que tú usarías y por qué?
2. Añade una cuarta opción a `criteria` («otros: saludos y consultas generales») y vuelve a ejecutar. ¿Qué le pasa al último mensaje?
3. Escribe un mensaje ambiguo («me cobraron el envío de un pedido que no llegó») y predice, antes de ejecutar, la cola y la confianza.
4. Pega un correo de más de 400 palabras. El checkpoint en inglés solo lee 512 tokens: ¿cambia la decisión si la información clave está al final?

## Avisos

- Las cifras de velocidad y costo que publican TypeSafe AI (Jev) y Convai (Laya) son **afirmaciones de los fabricantes**. Esta práctica mide solo Laya, en una máquina y con 10 mensajes: no es un benchmark.
- La confianza de fábrica de Laya tiende a ser demasiado alta (lo dice su propia ficha); calíbrala con tus datos antes de usar el umbral en producción.
