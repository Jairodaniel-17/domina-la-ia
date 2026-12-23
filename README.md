# Prácticas del libro — *Domina la IA Generativa*

Este es el material de práctica de *Domina la IA Generativa*, de Jairo Mendoza, y de la serie de libros cortos *Domina la IA*. Cada archivo corresponde a un capítulo y está pensado para que *hagas*, no solo leas.

## Cómo usarlas

El libro propone un hábito de tres archivos por capítulo: `notas.md` (explica con tus palabras lo aprendido), `experimento.py` (una idea mínima probada) y `errores.md` (qué falló y cómo lo descubriste). Los scripts de esta carpeta **son tus `experimento.py` de partida**: cópialos a tu carpeta de experimentos, ejecútalos, y luego rómpelos a propósito.

```bash
git clone https://github.com/Jairodaniel-17/domina-la-ia
cd domina-la-ia/practicas
python cap7_backprop_manual.py
```

## Requisitos

- Python 3.9 o superior.
- La mayoría de scripts usan **solo la librería estándar**: si tu equipo no tiene GPU ni paquetes instalados, puedes hacer la mayoría de las prácticas.
- Los marcados con 🔧 necesitan dependencias o hardware extra (está indicado en su cabecera).

## ¿Qué archivos son los de tu libro?

Los archivos llevan una numeración común a toda la serie. Para saber a qué capítulo de tu libro corresponde cada uno, réstale lo que indica la tabla:

| Libro | Archivos | Tu capítulo |
|---|---|---|
| 1. Prompts, agentes y MCP | `cap30` a `cap34` | número menos 29 (`cap30` es el 1) |
| 2. Modelos de lenguaje y RAG | `cap13` a `cap16` | número menos 12 (`cap13` es el 1) |
| 3. Imagen, vídeo y 3D con IA | `cap17` a `cap20` | número menos 16 (`cap17` es el 1) |
| 4. De la neurona al Transformer | `cap6` a `cap12` | número menos 5 (`cap6` es el 1) |
| 5. Llevar la IA a producción | `cap21` a `cap25` | número menos 20 (`cap21` es el 1) |
| 6. IA responsable | `cap26` a `cap29` | número menos 25 (`cap26` es el 1) |
| 7. Voz, robots y ciencia con IA | `cap35` a `cap41` | número menos 34 (`cap35` es el 1) |
| 8. IA en el mundo real | `cap42` a `cap45` | número menos 41 (`cap42` es el 1) |
| 9. Matemática y cómputo para IA | `cap1` a `cap5` | el mismo número (`cap1` es el 1) |

## Mapa capítulo → práctica

| Capítulo | Tema | Práctica | Requisitos |
|---|---|---|---|
| 1 | Observar antes de teorizar | `cap1_observa_y_compara.md` | nada |
| 7 | Backpropagation | `cap7_backprop_manual.py` | nada |
| 9 | Visión clásica, componentes y partición por grupos | `cap9_vision_sintetica.py` | librería estándar; datos sintéticos |
| 13 | Anatomía de una generación (LLM) | `cap13_anatomia_generacion.py` | nada |
| 15 | RAG y recuperación semántica | `cap15_rag_minimo.py` | nada |
| 18 | Difusión paso a paso | `cap18_difusion_paso_a_paso.py` | nada |
| 19 | LoRA sobre difusión | proyecto del capítulo (Diffusers) 🔧 | GPU |
| 22 | Presupuesto de entrenamiento | `cap22_presupuesto_entrenamiento.py` | nada |
| 23 | Monitorización y deriva | `cap23_monitorizacion_deriva.py` | nada |
| 30 | Evaluación de prompts | `cap30_evaluador_de_prompts.py` | nada |
| 31 | Agentes con herramientas | `cap31_agente_con_herramientas.py` | nada |
| 31 | Modelo de decisión: enrutar sin generar texto (Laya) | `cap31_modelo_de_decision.py` + `cap31_modelo_de_decision.md` | torch + transformers 🔧 (GPU opcional) |
| 32 | Contratos MCP sobre stdio | `cap32_contrato_mcp.py --self-test` | librería estándar; sin SDK ni servicio externo |
| 34 | Modelos locales | `cap34_presupuesto_modelo_local.py` + proyecto del capítulo | nada / Ollama 🔧 |
| 35 | Q-learning | `cap35_qlearning_laberinto.py` | nada |
| 36 | Voz con Whisper | `cap36_transcribir_audio.py` | dependencias 🔧 |
| 38 | ML tabular | `cap38_tabular_basico.py` | scikit-learn 🔧 |
| 42 | TinyML sin hardware | `cap42_tinyml_sin_hardware.md` | nada (todo en el navegador) |
| 42 | Comprimir un detector YOLO de ~40 MB (ONNX, FP16, INT8) | `cap42_comprimir_detector.py` + `cap42_comprimir_detector.md` | ultralytics + onnxruntime 🔧 (GPU opcional) |
| 42 | Rostro → LED (percepción + actuador) | `cap42_rostro_a_led.md` | webcam + OpenCV 🔧 (Proteus o Wokwi) |
| 43 | Servidores en la nube | `cap43_servidor_despliegue.md` | un VPS (opcional) 🔧 |

## Estado de verificación

- `cap42_comprimir_detector.py`: **verificado** el 13-oct-2026 ejecutándolo completo (RTX 3050 6 GB, ONNX Runtime 1.22, Ultralytics 8.4); la tabla de resultados está en su guía. Ultralytics es **AGPL-3.0**: lee el aviso de licencia de la guía antes de usarlo en un producto.

- `cap31_modelo_de_decision.py`: **verificado** el 13-oct-2026 ejecutándolo completo con los dos checkpoints (RTX 3050 6 GB, torch 2.11, transformers 4.57): 8/9 aciertos con el multilingüe, mediana 21 ms; detalle en su guía.

## Reglas del juego

1. **Ejecuta antes de modificar.** Compara tu salida con la salida esperada que imprime el script.
2. **Rompe una cosa por script.** Cambia un parámetro y predice el resultado *antes* de correr. Anota la predicción en `errores.md`.
3. **Corrige con el Solucionario.** Las Comprobaciones rápidas y los Ejercicios por niveles del libro tienen respuestas razonadas en el apéndice final del libro.
4. **Sin GPU, no te detengas.** Todo lo que no es entrenar desde cero se puede aprender con números pequeños.

Este material acompaña a un libro en español; los comentarios de los scripts están en español a propósito: la práctica también se aprende en tu idioma.
