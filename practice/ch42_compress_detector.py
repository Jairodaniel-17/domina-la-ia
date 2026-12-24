"""
Chapter 42 practice project — Compress an object detector (a ~40 MB YOLO).

What it does, in order:
  1. Measures the ORIGINAL (PyTorch .pt): size on disk, latency, and mAP.
  2. Exports to ONNX FP32 (the bridge format to any runtime).
  3. Exports to ONNX FP16 (the export needs an NVIDIA GPU).
  4. Quantizes to INT8 post-training with calibration (100-500 images):
       - "INT8 naive": quantizes the WHOLE graph.
       - "INT8": keeps the head's final decoding in floating point.
  5. Prints the before/after table and saves it to results.md.

Data (small and public):
  - Evaluation: coco128 (128 COCO images with labels, CC BY 4.0).
    Ultralytics downloads it by itself the first time (~7 MB).
  - Calibration: UNLABELED images from COCO test2017, different images from
    the evaluation ones (calibrating on the test set is cheating).

Requirements (Python 3.10 to 3.13):
    pip install -r requirements-ch42-detector.txt
    With an NVIDIA GPU there are two more steps: see ch42_compress_detector.md.

LICENSE — read before using this in a product: Ultralytics (the package and its
YOLO weights) is distributed under AGPL-3.0. Learning and experimenting are
free; serving it inside a product requires you to release your code or pay for
the commercial license (Chapter 44, "Copyleft Applied to Models", and Chapter
45, "The Fine Print Before You Install"). The guide ch42_compress_detector.md
explains how to repeat this with an Apache 2.0 detector.

Usage:
    python ch42_compress_detector.py                  # yolo11m, GPU if present
    python ch42_compress_detector.py --calib 300 --device cpu
    python ch42_compress_detector.py --npz            # also calib.npz (Chapter 23)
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


# ── Utilities ──────────────────────────────────────────────────────────────

def mb(path):
    return os.path.getsize(path) / 1e6


def letterbox(path, size=IMG):
    """Resizes keeping the aspect ratio and pads with gray 114 (like YOLO)."""
    im = Image.open(path).convert("RGB")
    r = size / max(im.size)
    im = im.resize((round(im.width * r), round(im.height * r)), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    x = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return x[None]  # (1, 3, 640, 640)


def download_calibration(folder, n):
    """Downloads n unlabeled images from COCO test2017 (only once)."""
    folder.mkdir(parents=True, exist_ok=True)
    have = sorted(folder.glob("*.jpg"))
    if len(have) >= n:
        return have[:n]
    print(f"Downloading {n} calibration images from COCO test2017...")
    with urllib.request.urlopen(COCO_TEST_INFO) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    info = json.loads(z.read(z.namelist()[0]))
    names = sorted(i["file_name"] for i in info["images"])[:n]
    for k, name in enumerate(names, 1):
        target = folder / name
        if not target.exists():
            urllib.request.urlretrieve(COCO_TEST_IMG.format(name), target)
        if k % 50 == 0:
            print(f"  {k}/{n}")
    return [folder / x for x in names]


def providers(device):
    import onnxruntime as ort
    if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def onnx_latency(path, device, repeats=50):
    """Median ms per forward pass (batch 1), after 10 warm-up passes."""
    import onnxruntime as ort
    try:
        s = ort.InferenceSession(str(path), providers=providers(device))
    except Exception as e:  # e.g. FP16 without CPU kernels
        print(f"  (does not run on {device}: {type(e).__name__})")
        return None
    inp = s.get_inputs()[0]
    dtype = np.float16 if "float16" in inp.type else np.float32
    x = np.random.rand(1, 3, IMG, IMG).astype(dtype)
    for _ in range(10):
        s.run(None, {inp.name: x})
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        s.run(None, {inp.name: x})
        times.append((time.perf_counter() - t) * 1000)
    return statistics.median(times)


def torch_latency(weights, device, repeats=50):
    import torch
    from ultralytics import YOLO
    dev = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
    m = YOLO(weights).model.to(dev).float().eval()
    x = torch.rand(1, 3, IMG, IMG, device=dev)
    with torch.no_grad():
        for _ in range(10):
            m(x)
        times = []
        for _ in range(repeats):
            if dev == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            m(x)
            if dev == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t) * 1000)
    return statistics.median(times)


def map_scores(path, device):
    """mAP50-95 and mAP50 on coco128 with the Ultralytics validator."""
    from ultralytics import YOLO
    dev = 0 if device == "cuda" else "cpu"
    r = YOLO(str(path), task="detect").val(
        data="coco128.yaml", imgsz=IMG, batch=1, device=dev,
        plots=False, verbose=False)
    return r.box.map, r.box.map50


# ── INT8 quantization ───────────────────────────────────────────────────────

class CalibrationReader:
    """Hands ONNX Runtime one preprocessed image per call."""

    def __init__(self, paths, input_name):
        self.it = iter(paths)
        self.name = input_name

    def get_next(self):
        path = next(self.it, None)
        return None if path is None else {self.name: letterbox(path)}


def decoding_nodes(onnx_path):
    """Head nodes that turn the output into boxes + scores.

    YOLO's output packs coordinates (0-640 pixels) and probabilities (0-1)
    into one tensor. With ONE shared INT8 scale, the probabilities get
    squashed into one or two levels and mAP collapses. The nodes of the last
    module that are not the cv2/cv3 convolutions stay in FP32.
    """
    import onnx
    nodes = onnx.load(str(onnx_path)).graph.node
    # ponytail: name-based heuristic for Ultralytics Detect heads; another
    # detector needs its own list (look it up at https://netron.app).
    last = max(int(m.group(1)) for n in nodes
               if (m := re.match(r"/model\.(\d+)/", n.name)))
    prefix = f"/model.{last}/"
    return [n.name for n in nodes
            if n.name.startswith(prefix) and not re.search(r"/cv[23]\.", n.name)]


def quantize_int8(fp32, target, calib_paths, exclude):
    import onnxruntime as ort
    from onnxruntime.quantization import (CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)
    name = ort.InferenceSession(str(fp32), providers=["CPUExecutionProvider"]).get_inputs()[0].name
    quantize_static(
        str(fp32), str(target),
        CalibrationReader(calib_paths, name),
        quant_format=QuantFormat.QDQ,         # Quantize/Dequantize: CPU and TensorRT read it
        per_channel=True,                      # one scale per output channel in the weights
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        nodes_to_exclude=exclude,
    )


# ── Main program ──────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--model", default="yolo11m.pt", help="Ultralytics weights (~40 MB)")
    ap.add_argument("--calib", type=int, default=200, help="calibration images (100-500)")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--out", default="compress_detector_out")
    ap.add_argument("--npz", action="store_true",
                    help="save calib.npz for ModelOpt (Chapter 23); ~5 MB per image")
    a = ap.parse_args()

    import torch
    from ultralytics import YOLO
    if a.device == "cuda" and not torch.cuda.is_available():
        print("No CUDA GPU: continuing on CPU and skipping FP16.")
        a.device = "cpu"
    try:  # onnxruntime-gpu: reuse the CUDA DLLs that ship with PyTorch
        import onnxruntime as ort
        ort.preload_dlls()
    except Exception:
        pass

    out = Path(a.out)
    out.mkdir(exist_ok=True)
    rows = []

    # 1. Original
    print("\n[1/5] Original (PyTorch)")
    model = YOLO(a.model)
    weights = Path(model.ckpt_path)
    rows.append(("original .pt (PyTorch)", mb(weights),
                 torch_latency(weights, "cpu"),
                 torch_latency(weights, "cuda") if a.device == "cuda" else None,
                 *map_scores(weights, a.device)))

    # 2. ONNX FP32
    print("\n[2/5] Export to ONNX FP32")
    fp32 = out / "fp32.onnx"
    if not fp32.exists():
        os.replace(YOLO(weights).export(format="onnx", imgsz=IMG, opset=17), fp32)

    # 3. ONNX FP16 (half-precision export needs a GPU)
    print("\n[3/5] Export to ONNX FP16")
    fp16 = out / "fp16.onnx"
    if a.device == "cuda" and not fp16.exists():
        os.replace(YOLO(weights).export(format="onnx", imgsz=IMG, opset=17, half=True, device=0), fp16)

    # 4. INT8 with calibration
    print(f"\n[4/5] Quantize to INT8 with {a.calib} calibration images")
    calib = download_calibration(Path("calibration_coco_test2017"), a.calib)
    if a.npz:  # same preprocessing as the calibration here
        np.savez(out / "calib.npz", images=np.concatenate([letterbox(r) for r in calib]))
    naive, int8 = out / "int8_naive.onnx", out / "int8.onnx"
    if not naive.exists():
        quantize_int8(fp32, naive, calib, exclude=[])
    if not int8.exists():
        excl = decoding_nodes(fp32)
        print(f"  keeping {len(excl)} decoding nodes in FP32")
        quantize_int8(fp32, int8, calib, exclude=excl)

    # 5. Measure every variant
    print("\n[5/5] Measure")
    for name, path in [("ONNX FP32", fp32), ("ONNX FP16", fp16),
                       ("ONNX INT8 naive", naive), ("ONNX INT8 (FP32 head)", int8)]:
        if not path.exists():
            continue
        print(f"  {name}")
        rows.append((name, mb(path), onnx_latency(path, "cpu"),
                     onnx_latency(path, "cuda") if a.device == "cuda" else None,
                     *map_scores(path, a.device)))

    f = lambda v, d=1: "n/a" if v is None else f"{v:.{d}f}"
    table = ["| Variant | Size (MB) | CPU latency (ms) | GPU latency (ms) | mAP50-95 | mAP50 |",
             "|---|---|---|---|---|---|"]
    table += [f"| {n} | {f(t)} | {f(lc)} | {f(lg)} | {f(m, 3)} | {f(m50, 3)} |"
              for n, t, lc, lg, m, m50 in rows]
    text = "\n".join(table)
    print("\n" + text)
    gpu = torch.cuda.get_device_name(0) if a.device == "cuda" else "no GPU"
    (out / "results.md").write_text(
        f"Model: {a.model} · calibration: {a.calib} images · GPU: {gpu}\n"
        f"Latency: median of 50 passes, batch 1, {IMG}x{IMG}, no pre/postprocessing.\n"
        f"mAP: coco128 (train2017 images: the absolute value is optimistic;"
        f" compare rows with each other).\n\n{text}\n", encoding="utf-8")

    # Minimal check: the good INT8 version must not lose more than 3 points.
    base = next(r for r in rows if r[0] == "ONNX FP32")[4]
    good = next(r for r in rows if r[0].startswith("ONNX INT8 (FP32 head"))[4]
    print(f"\nmAP50-95 drop in INT8: {base - good:+.3f} (FP32 {base:.3f} → INT8 {good:.3f})")
    if base - good > 0.03:
        print("WARNING: the drop exceeds 3 points. Try more calibration images,"
              " CalibrationMethod.Percentile, or move to QAT (see the guide).")


if __name__ == "__main__":
    main()
