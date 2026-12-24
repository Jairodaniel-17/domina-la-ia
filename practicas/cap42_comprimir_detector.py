"""
Práctica del capítulo 42 — Comprimir un detector de objetos (YOLO de ~40 MB).

Qué hace, en orden:
  1. Mide el ORIGINAL (.pt de PyTorch): tamaño en disco, latencia y mAP.
  2. Exporta a ONNX FP32 (el formato puente hacia cualquier runtime).
  3. Exporta a ONNX FP16 (necesita GPU NVIDIA para la exportación).
  4. Cuantiza a INT8 post-entrenamiento con calibración (100-500 imágenes):
       - "int8 ingenua": cuantiza TODO el grafo.
       - "int8": deja en coma flotante la decodificación final de la cabeza.
  5. Imprime la tabla antes/después y la guarda en resultados.md.

Datos (pequeños y públicos):
  - Evaluación: coco128 (128 imágenes de COCO con etiquetas, CC BY 4.0).
    Ultralytics lo descarga solo la primera vez (~7 MB).
  - Calibración: imágenes SIN etiquetas de COCO test2017, otras imágenes
    distintas de las de evaluación (calibrar con el conjunto de prueba es
    hacer trampa).

Requisitos 🔧 (Python 3.10 a 3.13):
    pip install -r requirements-cap42-detector.txt
    Con GPU NVIDIA hay dos pasos más: ver cap42_comprimir_detector.md.

LICENCIA — léelo antes de usar esto en un producto: Ultralytics (el paquete y
sus pesos YOLO) se distribuye bajo AGPL-3.0. Aprender y experimentar es libre;
servirlo dentro de un producto te obliga a liberar tu código o a pagar su
licencia comercial (capítulo 44, "El copyleft aplicado a modelos", y capítulo
45, "La letra pequeña antes de instalar"). La guía cap42_comprimir_detector.md
explica cómo repetir lo mismo con un detector Apache 2.0.

Uso:
    python cap42_comprimir_detector.py                       # yolo11m, GPU si hay
    python cap42_comprimir_detector.py --calib 300 --dispositivo cpu
    python cap42_comprimir_detector.py --npz                 # además, calib.npz (capítulo 23)
"""

import argparse
import io
import json
import os
import re
import statistics
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

IMG = 640
COCO_TEST_INFO = "http://images.cocodataset.org/annotations/image_info_test2017.zip"
COCO_TEST_IMG = "http://images.cocodataset.org/test2017/{}"


# ── Utilidades ──────────────────────────────────────────────────────────────

def mb(ruta):
    return os.path.getsize(ruta) / 1e6


def letterbox(ruta, tam=IMG):
    """Redimensiona conservando proporción y rellena con gris 114 (como YOLO)."""
    im = Image.open(ruta).convert("RGB")
    r = tam / max(im.size)
    im = im.resize((round(im.width * r), round(im.height * r)), Image.BILINEAR)
    lienzo = Image.new("RGB", (tam, tam), (114, 114, 114))
    lienzo.paste(im, ((tam - im.width) // 2, (tam - im.height) // 2))
    x = np.asarray(lienzo, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return x[None]  # (1, 3, 640, 640)


def bajar_calibracion(carpeta, n):
    """Descarga n imágenes sin etiquetas de COCO test2017 (una sola vez)."""
    carpeta.mkdir(parents=True, exist_ok=True)
    ya = sorted(carpeta.glob("*.jpg"))
    if len(ya) >= n:
        return ya[:n]
    print(f"Descargando {n} imágenes de calibración de COCO test2017...")
    with urllib.request.urlopen(COCO_TEST_INFO) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    info = json.loads(z.read(z.namelist()[0]))
    nombres = sorted(i["file_name"] for i in info["images"])[:n]
    for k, nombre in enumerate(nombres, 1):
        destino = carpeta / nombre
        if not destino.exists():
            urllib.request.urlretrieve(COCO_TEST_IMG.format(nombre), destino)
        if k % 50 == 0:
            print(f"  {k}/{n}")
    return [carpeta / x for x in nombres]


def proveedores(dispositivo):
    import onnxruntime as ort
    if dispositivo == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def latencia_onnx(ruta, dispositivo, repeticiones=50):
    """Mediana en ms de una pasada (lote 1), tras 10 de calentamiento."""
    import onnxruntime as ort
    try:
        s = ort.InferenceSession(str(ruta), providers=proveedores(dispositivo))
    except Exception as e:  # p. ej. FP16 sin núcleos en CPU
        print(f"  (no corre en {dispositivo}: {type(e).__name__})")
        return None
    entrada = s.get_inputs()[0]
    tipo = np.float16 if "float16" in entrada.type else np.float32
    x = np.random.rand(1, 3, IMG, IMG).astype(tipo)
    for _ in range(10):
        s.run(None, {entrada.name: x})
    tiempos = []
    for _ in range(repeticiones):
        t = time.perf_counter()
        s.run(None, {entrada.name: x})
        tiempos.append((time.perf_counter() - t) * 1000)
    return statistics.median(tiempos)


def latencia_torch(pesos, dispositivo, repeticiones=50):
    import torch
    from ultralytics import YOLO
    dev = "cuda" if dispositivo == "cuda" and torch.cuda.is_available() else "cpu"
    m = YOLO(pesos).model.to(dev).float().eval()
    x = torch.rand(1, 3, IMG, IMG, device=dev)
    with torch.no_grad():
        for _ in range(10):
            m(x)
        tiempos = []
        for _ in range(repeticiones):
            if dev == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            m(x)
            if dev == "cuda":
                torch.cuda.synchronize()
            tiempos.append((time.perf_counter() - t) * 1000)
    return statistics.median(tiempos)


def mapa(ruta, dispositivo):
    """mAP50-95 y mAP50 sobre coco128 con el validador de Ultralytics."""
    from ultralytics import YOLO
    dev = 0 if dispositivo == "cuda" else "cpu"
    r = YOLO(str(ruta), task="detect").val(
        data="coco128.yaml", imgsz=IMG, batch=1, device=dev,
        plots=False, verbose=False)
    return r.box.map, r.box.map50


# ── Cuantización INT8 ───────────────────────────────────────────────────────

class LectorCalibracion:
    """Entrega a ONNX Runtime una imagen preprocesada por llamada."""

    def __init__(self, rutas, nombre_entrada):
        self.it = iter(rutas)
        self.nombre = nombre_entrada

    def get_next(self):
        ruta = next(self.it, None)
        return None if ruta is None else {self.nombre: letterbox(ruta)}


def nodos_de_decodificacion(ruta_onnx):
    """Nodos de la cabeza que convierten la salida en cajas + puntuaciones.

    La salida de YOLO junta en un solo tensor coordenadas (0-640 píxeles) y
    probabilidades (0-1). Con UNA escala INT8 compartida, las probabilidades
    quedan aplastadas a uno o dos niveles: el mAP se desploma. Se dejan en
    FP32 los nodos del último módulo que no son las convoluciones cv2/cv3.
    """
    import onnx
    nodos = onnx.load(str(ruta_onnx)).graph.node
    # ponytail: heurística por nombre para cabezas Detect de Ultralytics;
    # otro detector necesita su propia lista (mírala en https://netron.app).
    ultimo = max(int(m.group(1)) for n in nodos
                 if (m := re.match(r"/model\.(\d+)/", n.name)))
    pref = f"/model.{ultimo}/"
    return [n.name for n in nodos
            if n.name.startswith(pref) and not re.search(r"/cv[23]\.", n.name)]


def cuantizar_int8(fp32, destino, rutas_calib, excluir):
    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)
    nombre = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"]).get_inputs()[0].name
    quantize_static(
        str(fp32), str(destino),
        LectorCalibracion(rutas_calib, nombre),
        quant_format=QuantFormat.QDQ,         # Quantize/Dequantize: lo entienden CPU y TensorRT
        per_channel=True,                      # una escala por canal de salida en los pesos
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        nodes_to_exclude=excluir,
    )


# ── Programa principal ──────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--modelo", default="yolo11m.pt", help="pesos de Ultralytics (~40 MB)")
    ap.add_argument("--calib", type=int, default=200, help="imágenes de calibración (100-500)")
    ap.add_argument("--dispositivo", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--salida", default="comprimir_detector_out")
    ap.add_argument("--npz", action="store_true",
                    help="guarda calib.npz para ModelOpt (capítulo 23); ~5 MB por imagen")
    a = ap.parse_args()

    import torch
    from ultralytics import YOLO
    if a.dispositivo == "cuda" and not torch.cuda.is_available():
        print("No hay GPU CUDA: sigo en CPU y salto FP16.")
        a.dispositivo = "cpu"
    try:  # onnxruntime-gpu: reusa las DLL de CUDA que trae PyTorch
        import onnxruntime as ort
        ort.preload_dlls()
    except Exception:
        pass

    out = Path(a.salida)
    out.mkdir(exist_ok=True)
    filas = []

    # 1. Original
    print("\n[1/5] Original (PyTorch)")
    modelo = YOLO(a.modelo)
    pesos = Path(modelo.ckpt_path)
    filas.append(("original .pt (PyTorch)", mb(pesos),
                  latencia_torch(pesos, "cpu"),
                  latencia_torch(pesos, "cuda") if a.dispositivo == "cuda" else None,
                  *mapa(pesos, a.dispositivo)))

    # 2. ONNX FP32
    print("\n[2/5] Exportar a ONNX FP32")
    fp32 = out / "fp32.onnx"
    if not fp32.exists():
        os.replace(YOLO(pesos).export(format="onnx", imgsz=IMG, opset=17), fp32)

    # 3. ONNX FP16 (la exportación en media precisión exige GPU)
    print("\n[3/5] Exportar a ONNX FP16")
    fp16 = out / "fp16.onnx"
    if a.dispositivo == "cuda" and not fp16.exists():
        os.replace(YOLO(pesos).export(format="onnx", imgsz=IMG, opset=17, half=True, device=0), fp16)

    # 4. INT8 con calibración
    print(f"\n[4/5] Cuantizar a INT8 con {a.calib} imágenes de calibración")
    calib = bajar_calibracion(Path("calibracion_coco_test2017"), a.calib)
    if a.npz:  # mismo preprocesado que la calibración de aquí
        np.savez(out / "calib.npz", images=np.concatenate([letterbox(r) for r in calib]))
    ingenua, int8 = out / "int8_ingenua.onnx", out / "int8.onnx"
    if not ingenua.exists():
        cuantizar_int8(fp32, ingenua, calib, excluir=[])
    if not int8.exists():
        excl = nodos_de_decodificacion(fp32)
        print(f"  dejo {len(excl)} nodos de decodificación en FP32")
        cuantizar_int8(fp32, int8, calib, excluir=excl)

    # 5. Medir todas las variantes
    print("\n[5/5] Medir")
    for nombre, ruta in [("ONNX FP32", fp32), ("ONNX FP16", fp16),
                         ("ONNX INT8 ingenua", ingenua), ("ONNX INT8 (cabeza en FP32)", int8)]:
        if not ruta.exists():
            continue
        print(f"  {nombre}")
        filas.append((nombre, mb(ruta), latencia_onnx(ruta, "cpu"),
                      latencia_onnx(ruta, "cuda") if a.dispositivo == "cuda" else None,
                      *mapa(ruta, a.dispositivo)))

    f = lambda v, d=1: "n/d" if v is None else f"{v:.{d}f}"
    tabla = ["| Variante | Tamaño (MB) | Latencia CPU (ms) | Latencia GPU (ms) | mAP50-95 | mAP50 |",
             "|---|---|---|---|---|---|"]
    tabla += [f"| {n} | {f(t)} | {f(lc)} | {f(lg)} | {f(m, 3)} | {f(m50, 3)} |"
              for n, t, lc, lg, m, m50 in filas]
    texto = "\n".join(tabla)
    print("\n" + texto)
    gpu = torch.cuda.get_device_name(0) if a.dispositivo == "cuda" else "sin GPU"
    (out / "resultados.md").write_text(
        f"Modelo: {a.modelo} · calibración: {a.calib} imágenes · GPU: {gpu}\n"
        f"Latencia: mediana de 50 pasadas, lote 1, {IMG}x{IMG}, sin pre/postproceso.\n"
        f"mAP: coco128 (imágenes de train2017: el valor absoluto es optimista;"
        f" compara las filas entre sí).\n\n{texto}\n", encoding="utf-8")

    # Comprobación mínima: la versión INT8 buena no debe perder más de 3 puntos.
    base = next(r for r in filas if r[0] == "ONNX FP32")[4]
    buena = next(r for r in filas if r[0].startswith("ONNX INT8 (cabeza"))[4]
    print(f"\nCaída de mAP50-95 en INT8: {base - buena:+.3f} (FP32 {base:.3f} → INT8 {buena:.3f})")
    if base - buena > 0.03:
        print("AVISO: la caída supera 3 puntos. Prueba más imágenes de calibración,"
              " CalibrationMethod.Percentile, o pasa a QAT (ver la guía).")


if __name__ == "__main__":
    main()
