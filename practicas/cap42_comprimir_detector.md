# Práctica · Capítulo 42 — Comprimir un detector de objetos

**Caso:** tienes un detector YOLO de ~40 MB que funciona bien en tu portátil con GPU y te piden que corra en un equipo sin GPU, o en una GPU más pequeña, o en más cámaras a la vez. Esta práctica mide el original, lo exporta a ONNX, lo baja a FP16 y a INT8 con calibración, y te deja una tabla antes/después hecha con *tus* números.

Script: [`cap42_comprimir_detector.py`](cap42_comprimir_detector.py) · Teoría: capítulo 42, sección *Optimización: podar, cuantizar, destilar* · Para servir el resultado: capítulo 23, *TensorRT paso a paso*.

## Antes de instalar nada: la licencia

El detector de esta práctica es **YOLO11 de Ultralytics**, distribuido bajo **AGPL-3.0**. Aprender, experimentar y publicar tus resultados es libre. Pero si lo sirves dentro de un producto (una API, una app, un equipo que vendes), la cláusula de red de la AGPL te obliga a **liberar el código de tu producto** o a **comprar la licencia comercial**. El capítulo 44 (*El copyleft aplicado a modelos: el caso AGPL*) explica por qué y el capítulo 45 (*La letra pequeña antes de instalar*) da la tabla de alternativas.

**Alternativa Apache 2.0** (uso comercial sin esas obligaciones) para repetir la práctica:

| Detector | Licencia | Cómo obtener el ONNX |
|---|---|---|
| **YOLOX** (Megvii) | Apache 2.0 | `tools/export_onnx.py` del repositorio oficial |
| **RT-DETR** en Hugging Face Transformers | Apache 2.0 | `optimum-cli export onnx --model PekingU/rtdetr_r18vd ...` |

Los pasos 2 a 4 (ONNX → FP16 → INT8 con calibración) son **idénticos**: `quantize_static` de ONNX Runtime no sabe qué modelo le das. Cambian tres piezas, y las tres están aisladas en funciones del script: el preprocesado (`letterbox`: YOLOX no divide entre 255), los nodos que se dejan en FP32 (`nodos_de_decodificacion`: búscalos abriendo el ONNX en <https://netron.app>) y la medición de mAP (`mapa`: con otro modelo, usa `pycocotools` sobre tus propias predicciones).

## Requisitos

Python 3.10 a 3.13. Desde `practicas/`, en tu entorno virtual (ver [README.md](README.md)).

Solo CPU (Windows, Linux o Mac con Apple Silicon):

```bash
pip install -r requirements-cap42-detector.txt
```

Con GPU NVIDIA (Windows o Linux; FP16 y latencia en GPU), en un entorno nuevo y en este orden:

```bash
pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-cap42-detector.txt
pip uninstall -y onnxruntime
pip install onnxruntime-gpu==1.22.0
```

Comprobado el 24-dic-2026 en Windows con las dos instalaciones. En Mac con procesador Intel no hay PyTorch reciente: no corre.

- Disco: ~250 MB (pesos, cuatro ONNX, 200 imágenes de calibración y coco128).
- Sin GPU funciona igual: salta la fila FP16 y la columna de latencia en GPU.
- La versión de `onnxruntime-gpu` debe casar con el CUDA de tu PyTorch (la 1.22 es CUDA 12; las 1.23+ ya son CUDA 13).

## Los datos: pequeños, públicos y separados

- **Evaluación — coco128:** 128 imágenes de COCO con sus cajas (CC BY 4.0). Ultralytics lo descarga solo (~7 MB). Ojo: son imágenes de *train2017*, con las que el modelo se entrenó, así que el mAP absoluto sale optimista. Lo que importa aquí es la **diferencia entre filas**, que sí es honesta porque todas se miden igual.
- **Calibración — 200 imágenes de COCO test2017, sin etiquetas.** La calibración solo necesita ver imágenes representativas para medir rangos; no necesita respuestas. Y deben ser **otras** imágenes que las de evaluación: calibrar con el conjunto de prueba es hacer trampa. Usa entre 100 y 500 (`--calib`): por debajo de 100 los rangos son ruidosos; por encima de 500 casi nunca mejora.

## Ejecutar

```bash
cd practicas
python cap42_comprimir_detector.py                    # yolo11m (~40 MB), GPU si hay
python cap42_comprimir_detector.py --calib 300 --dispositivo cpu
```

Tarda entre 5 y 15 minutos. Deja todo en `comprimir_detector_out/` y la tabla en `comprimir_detector_out/resultados.md`.

## Para seguir en TensorRT (capítulo 23)

La sección *TensorRT paso a paso* parte de dos archivos que salen de aquí:

- `yolo11m_fp32.onnx`: es `comprimir_detector_out/fp32.onnx`; cópialo con ese nombre.
- `calib.npz`: ejecuta el script con `--npz` y queda en `comprimir_detector_out/` (200 imágenes ocupan cerca de 1 GB).

TensorRT y Model Optimizer no están incluidos en `requirements`: necesitan GPU NVIDIA y su propia instalación, y los comandos de esa sección no se han vuelto a comprobar desde este repositorio.

## Resultado de referencia (ejecutado el 13-oct-2026)

RTX 3050 (6 GB), ONNX Runtime 1.22, Ultralytics 8.4, PyTorch 2.11. Latencia: mediana de 50 pasadas, lote 1, 640×640, **solo la red** (sin pre ni postproceso).

| Variante | Tamaño (MB) | Latencia CPU (ms) | Latencia GPU (ms) | mAP50-95 | mAP50 |
|---|---|---|---|---|---|
| original .pt (PyTorch) | 40,7 | 223,5 | 24,6 | 0,622 | 0,798 |
| ONNX FP32 | 80,7 | 139,5 | 26,4 | 0,627 | 0,795 |
| ONNX FP16 | 40,4 | 206,4 | 15,6 | 0,627 | 0,795 |
| ONNX INT8 ingenua | 21,1 | 77,1 | 56,2 | **0,000** | **0,000** |
| ONNX INT8 (cabeza en FP32) | 21,1 | 79,8 | 55,7 | 0,611 | 0,787 |

Tus números serán otros; las cinco lecciones de abajo deberían repetirse.

## Lo que enseña la tabla

1. **El `.pt` de 40 MB ya estaba en FP16.** Ultralytics guarda los pesos en media precisión; al exportar a ONNX FP32 el archivo se *duplica* (80,7 MB). Antes de prometer "lo reduzco a la mitad", mira en qué precisión está el punto de partida.
2. **FP16 es para la GPU.** En la GPU baja de 26,4 a 15,6 ms (1,7×) sin perder nada de mAP. En la CPU es *más lenta* que FP32: los procesadores de escritorio no tienen aritmética FP16 nativa y convierten de ida y vuelta.
3. **INT8 ingenua: el mAP cae a cero.** La salida de YOLO junta en un solo tensor coordenadas (0-640 píxeles) y probabilidades (0-1). Con *una* escala INT8 para todo, las probabilidades quedan aplastadas en uno o dos escalones: ninguna caja supera el umbral. No es mala suerte, es aritmética: 640/255 ≈ 2,5 por escalón, y las probabilidades viven entre 0 y 1.
4. **INT8 bien hecha: cuarta parte del tamaño, 1,75× más rápida en CPU, −1,6 puntos de mAP.** Basta con dejar en FP32 los 24 nodos de decodificación del final (el script los encuentra por nombre). Es la versión para un equipo sin GPU.
5. **INT8 en GPU con ONNX Runtime es más lenta que FP32.** El proveedor CUDA de ONNX Runtime no tiene núcleos INT8 para estas convoluciones: ejecuta los nodos Quantize/Dequantize como operaciones extra. Para que INT8 rinda en una GPU NVIDIA hace falta un motor que fusione esos nodos en núcleos INT8 reales: **TensorRT** (capítulo 23). El mismo archivo QDQ de esta práctica es la entrada que TensorRT sabe leer.

## Cuándo la PTQ no basta: QAT, poda estructurada o destilación

La cuantización post-entrenamiento (PTQ) de esta práctica es siempre el **primer** intento: barata, minutos, sin reentrenar. Pasa a otra técnica solo con una razón medida (capítulo 42, *Optimización: podar, cuantizar, destilar*):

| Si te pasa esto… | …prueba antes | …y si no basta |
|---|---|---|
| La INT8 pierde más de 1-2 puntos de mAP | Más imágenes de calibración (300-500), `CalibrationMethod.Percentile` o `Entropy`, dejar en FP32 la capa más sensible | **QAT** (cuantización consciente del entrenamiento): unas pocas épocas de ajuste fino con la cuantización simulada; recupera casi todo |
| Necesitas más velocidad y el hardware no tiene INT8 (o ya estás en INT8) | Bajar la resolución de entrada midiendo el recall de objetos pequeños | **Poda estructurada**: quitar canales enteros (no pesos sueltos) y reafinar; da aceleración real en cualquier runtime |
| Necesitas 5-10× menos cómputo, no 2× | El modelo más pequeño de la misma familia (`yolo11s`, `yolo11n`) | **Destilación**: entrenar el pequeño imitando al grande en *tu* dominio |

Orden canónico si encadenas: destilar o elegir el tamaño → poda estructurada → reafinar → cuantizar (PTQ, y QAT si hace falta) → medir en el hardware real.

## Rómpelo a propósito

1. Ejecuta con `--calib 10`. ¿Cuánto mAP pierde la INT8? ¿Por qué 10 imágenes no bastan para estimar rangos?
2. Calibra con 200 imágenes *de noche* o de un solo tipo de escena (copia en `calibracion_coco_test2017/` fotos oscuras). Mide de nuevo: es la versión de laboratorio de la deriva de datos del capítulo 23.
3. Cambia `CalibrationMethod.MinMax` por `Percentile` en `cuantizar_int8`. ¿Mejora la INT8 ingenua, o su problema (la escala compartida) es de otra naturaleza que los valores atípicos?
4. Abre `fp32.onnx` y `int8.onnx` en <https://netron.app> y busca los pares QuantizeLinear/DequantizeLinear. ¿Dónde dejan de aparecer?

Anota tus predicciones en `errores.md` *antes* de correr cada cambio.
