# Practice · Chapter 42 — Compress an Object Detector

**The case:** you have a ~40 MB YOLO detector that works well on your laptop with a GPU, and you're asked to run it on a machine without a GPU, on a smaller GPU, or on more cameras at once. This project measures the original, exports it to ONNX, lowers it to FP16 and to INT8 with calibration, and leaves you a before-and-after table made with *your* numbers.

Script: [`ch42_compress_detector.py`](ch42_compress_detector.py) · Theory: Chapter 42, section *Optimization: Prune, Quantize, Distill* · To serve the result: Chapter 23, *TensorRT Step by Step*.

## Before You Install Anything: The License

The detector in this project is **YOLO11 by Ultralytics**, distributed under **AGPL-3.0**. Learning, experimenting, and publishing your results are free. But if you serve it inside a product (an API, an app, a device you sell), the AGPL's network clause requires you to **release your product's code** or to **buy the commercial license**. Chapter 44 (*Copyleft Applied to Models: The AGPL Case*) explains why, and Chapter 45 (*The Fine Print Before You Install*) has the table of alternatives.

**Apache 2.0 alternative** (commercial use without those obligations) for repeating the project:

| Detector | License | How to get the ONNX |
|---|---|---|
| **YOLOX** (Megvii) | Apache 2.0 | `tools/export_onnx.py` in the official repository |
| **RT-DETR** in Hugging Face Transformers | Apache 2.0 | `optimum-cli export onnx --model PekingU/rtdetr_r18vd ...` |

Steps 2 to 4 (ONNX → FP16 → INT8 with calibration) are **identical**: ONNX Runtime's `quantize_static` doesn't know which model you give it. Three pieces change, and all three are isolated in functions in the script: preprocessing (`letterbox`: YOLOX doesn't divide by 255), the nodes kept in FP32 (`decoding_nodes`: find them by opening the ONNX at <https://netron.app>), and the mAP measurement (`map_scores`: with another model, use `pycocotools` on your own predictions).

## Requirements

Python 3.10 to 3.13. From `practice/`, in your virtual environment (see [README.md](README.md)).

CPU only (Windows, Linux, or an Apple Silicon Mac):

```bash
pip install -r requirements-ch42-detector.txt
```

With an NVIDIA GPU (Windows or Linux; FP16 and GPU latency), in a new environment and in this order:

```bash
pip install torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements-ch42-detector.txt
pip uninstall -y onnxruntime
pip install onnxruntime-gpu==1.22.0
```

Both installs were checked on December 24, 2026, on Windows. There is no recent PyTorch for Intel Macs: it doesn't run there.

- Disk: ~250 MB (weights, four ONNX files, 200 calibration images, and coco128).
- It works without a GPU too: it skips the FP16 row and the GPU latency column.
- The `onnxruntime-gpu` version has to match your PyTorch's CUDA (1.22 is CUDA 12; 1.23+ are already CUDA 13).

## The Data: Small, Public, and Separate

- **Evaluation — coco128:** 128 COCO images with their boxes (CC BY 4.0). Ultralytics downloads it by itself (~7 MB). Careful: these are *train2017* images, which the model was trained on, so the absolute mAP comes out optimistic. What matters here is the **difference between rows**, which is honest because they're all measured the same way.
- **Calibration — 200 images from COCO test2017, unlabeled.** Calibration only needs to see representative images to measure ranges; it doesn't need answers. And they have to be **different** images from the evaluation ones: calibrating on the test set is cheating. Use between 100 and 500 (`--calib`): below 100 the ranges are noisy; above 500 it almost never improves.

## Run It

```bash
cd practice
python ch42_compress_detector.py                    # yolo11m (~40 MB), GPU if present
python ch42_compress_detector.py --calib 300 --device cpu
```

It takes 5 to 15 minutes. It leaves everything in `compress_detector_out/` and the table in `compress_detector_out/results.md`.

## To Continue in TensorRT (Chapter 23)

The section *TensorRT Step by Step* starts from two files that come out of this project:

- `yolo11m_fp32.onnx`: it's `compress_detector_out/fp32.onnx`; copy it under that name.
- `calib.npz`: run the script with `--npz` and it lands in `compress_detector_out/` (200 images take close to 1 GB).

TensorRT and Model Optimizer aren't in the requirements file: they need an NVIDIA GPU and their own installation, and the commands in that section haven't been rechecked from this repository.

## Reference Result (run on October 13, 2026)

RTX 3050 (6 GB), ONNX Runtime 1.22, Ultralytics 8.4, PyTorch 2.11. Latency: median of 50 passes, batch 1, 640×640, **network only** (no pre- or postprocessing).

| Variant | Size (MB) | CPU latency (ms) | GPU latency (ms) | mAP50-95 | mAP50 |
|---|---|---|---|---|---|
| original .pt (PyTorch) | 40.7 | 223.5 | 24.6 | 0.622 | 0.798 |
| ONNX FP32 | 80.7 | 139.5 | 26.4 | 0.627 | 0.795 |
| ONNX FP16 | 40.4 | 206.4 | 15.6 | 0.627 | 0.795 |
| ONNX INT8 naive | 21.1 | 77.1 | 56.2 | **0.000** | **0.000** |
| ONNX INT8 (FP32 head) | 21.1 | 79.8 | 55.7 | 0.611 | 0.787 |

Your numbers will differ; the five lessons below should repeat.

## What the Table Teaches

1. **The 40 MB `.pt` was already in FP16.** Ultralytics saves weights in half precision; exporting to ONNX FP32 *doubles* the file (80.7 MB). Before you promise "I'll cut it in half," check what precision you're starting from.
2. **FP16 is for the GPU.** On the GPU it goes from 26.4 to 15.6 ms (1.7×) without losing any mAP. On the CPU it's *slower* than FP32: desktop processors have no native FP16 arithmetic and convert back and forth.
3. **Naive INT8: mAP drops to zero.** YOLO's output packs coordinates (0–640 pixels) and probabilities (0–1) into one tensor. With *one* INT8 scale for everything, the probabilities get squashed into one or two steps: no box clears the threshold. It isn't bad luck, it's arithmetic: 640/255 ≈ 2.5 per step, and probabilities live between 0 and 1.
4. **INT8 done right: a quarter of the size, 1.75× faster on CPU, −1.6 points of mAP.** All it takes is keeping the 24 decoding nodes at the end in FP32 (the script finds them by name). This is the version for a machine without a GPU.
5. **INT8 on GPU with ONNX Runtime is slower than FP32.** ONNX Runtime's CUDA provider has no INT8 kernels for these convolutions: it runs the Quantize/Dequantize nodes as extra operations. For INT8 to pay off on an NVIDIA GPU you need an engine that fuses those nodes into real INT8 kernels: **TensorRT** (Chapter 23). The same QDQ file from this project is input TensorRT knows how to read.

## When PTQ Isn't Enough: QAT, Structured Pruning, or Distillation

The post-training quantization (PTQ) in this project is always the **first** attempt: cheap, minutes, no retraining. Move to another technique only with a measured reason (Chapter 42, *Optimization: Prune, Quantize, Distill*):

| If this happens… | …try this first | …and if it isn't enough |
|---|---|---|
| INT8 loses more than 1–2 points of mAP | More calibration images (300–500), `CalibrationMethod.Percentile` or `Entropy`, keep the most sensitive layer in FP32 | **QAT** (quantization-aware training): a few epochs of fine-tuning with simulated quantization; it recovers almost everything |
| You need more speed and the hardware has no INT8 (or you're already on INT8) | Lower the input resolution while measuring recall on small objects | **Structured pruning**: remove whole channels (not individual weights) and fine-tune; gives a real speedup on any runtime |
| You need 5–10× less compute, not 2× | The smallest model in the same family (`yolo11s`, `yolo11n`) | **Distillation**: train the small one to imitate the big one on *your* domain |

The standard order if you chain them: distill or pick the size → structured pruning → fine-tune → quantize (PTQ, and QAT if needed) → measure on the real hardware.

## Break It on Purpose

1. Run with `--calib 10`. How much mAP does INT8 lose? Why aren't 10 images enough to estimate ranges?
2. Calibrate with 200 images taken *at night* or from a single kind of scene (copy dark photos into `calibration_coco_test2017/`). Measure again: it's the lab version of the data drift in Chapter 23.
3. Change `CalibrationMethod.MinMax` to `Percentile` in `quantize_int8`. Does naive INT8 improve, or is its problem (the shared scale) different in nature from outliers?
4. Open `fp32.onnx` and `int8.onnx` at <https://netron.app> and look for the QuantizeLinear/DequantizeLinear pairs. Where do they stop appearing?

Write your predictions in `errors.md` *before* you run each change.
