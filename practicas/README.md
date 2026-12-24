# Qué pide cada práctica y hasta dónde está comprobada

El índice por libro y la instalación están en el [README principal](../README.md). Todas las órdenes de esta página se ejecutan desde esta carpeta (`practicas/`).

Comprobado el **24-dic-2026** en Windows 11, en entornos virtuales nuevos. En Linux y Mac no se ejecutó: solo se comprobó que las dependencias de `requirements` existen para esos sistemas.

## Solo Python (nada que instalar)

Ejecutadas con Python 3.9:

`cap7_backprop_manual.py` · `cap9_vision_sintetica.py` · `cap13_anatomia_generacion.py` · `cap15_rag_minimo.py` · `cap18_difusion_paso_a_paso.py` · `cap22_presupuesto_entrenamiento.py` · `cap23_monitorizacion_deriva.py` · `cap30_evaluador_de_prompts.py` · `cap31_agente_con_herramientas.py` · `cap32_contrato_mcp.py --self-test` · `cap34_presupuesto_modelo_local.py` · `cap35_qlearning_laberinto.py`

`cap1_observa_y_compara.md` es una hoja de trabajo: solo pide un chatbot.

## Con dependencias (Python 3.10 a 3.13)

Usa un entorno virtual e instala solo el archivo de tu práctica: `pip install -r requirements-capNN….txt`.

| Práctica | Archivo de dependencias | Qué más pide | Mac Intel | Comprobado |
|---|---|---|---|---|
| `cap31_modelo_de_decision.py` | `requirements-cap31.txt` | descarga ~0,6 GB (o ~1,7 GB con `--modelo raiz`); GPU opcional | no | CPU y GPU, los dos modelos |
| `cap36_transcribir_audio.py` | `requirements-cap36.txt` | un audio tuyo; descarga el modelo la primera vez | sí | CPU; también con `openai-whisper` y el programa del capítulo |
| `cap38_tabular_basico.py` | `requirements-cap38.txt` | nada | sí | completa |
| `cap42_comprimir_detector.py` | `requirements-cap42-detector.txt` | ~250 MB, 5 a 15 min; GPU NVIDIA opcional ([guía](cap42_comprimir_detector.md)) | no | completa en CPU y en GPU (RTX 3050 6 GB), con 100 imágenes de calibración |
| `cap42_rostro_a_led.md` | `requirements-cap42-rostro.txt` | webcam; Proteus o Wokwi | sí | el programa arranca y avisa sin puerto serial; **no** se probó con webcam, Arduino ni simulador |
| `cap42_tinyml_sin_hardware.md` | `requirements-cap42-tinyml.txt` (solo el peldaño 5) | cuentas gratuitas en Wokwi y Edge Impulse | no | el programa de Python con un modelo público; **no** los peldaños del navegador ni los sketches |

## Piden algo que aquí no se pudo comprobar entero

| Práctica | Qué pide | Comprobado |
|---|---|---|
| `cap43_servidor_despliegue.md` | un servidor Ubuntu (de pago, o una máquina virtual), un dominio para HTTPS | solo que `app.py` responde en local; **no** el servidor, Docker, Ollama ni Caddy |
| Capítulo 34, modelos locales | [Ollama](https://ollama.com) y varios GB de descarga | el script de presupuesto; **no** `ollama pull` / `ollama run` |
| Capítulo 19, LoRA sobre difusión | GPU; el proyecto está en el libro, sin archivo aquí | no |
| Capítulo 23, TensorRT | GPU NVIDIA, TensorRT y Model Optimizer; los comandos están en el libro | la exportación a ONNX FP16 y `--npz` salen de la práctica del 42; **no** TensorRT |

Ninguna práctica necesita claves de API.

## Licencias de terceros

La práctica de compresión usa Ultralytics YOLO (**AGPL-3.0**): lee el aviso de su guía antes de usarlo en un producto. El modelo Laya del capítulo 31 es Apache 2.0.

## Reglas del juego

1. **Ejecuta antes de modificar.** Lee la salida y compárala con lo que esperabas.
2. **Rompe una cosa por script.** Cambia un parámetro y predice el resultado *antes* de correr. Anota la predicción en `errores.md`.
3. **Corrige con el Solucionario.** Las Comprobaciones rápidas y los Ejercicios por niveles del libro tienen respuestas razonadas en el apéndice final.
4. **Sin GPU, no te detengas.** Todo lo que no es entrenar desde cero se puede aprender con números pequeños.

Los comentarios de los scripts están en español a propósito: la práctica también se aprende en tu idioma.
