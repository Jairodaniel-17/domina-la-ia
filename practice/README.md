# What each practice project needs, and how far it has been checked

The index by book and the setup steps are in the [main README](../README.en.md). Run every command on this page from this folder (`practice/`).

Checked on **December 24, 2026**, on Windows 11. Nothing was run on Linux or Mac: what was checked there is that the dependencies in the `requirements` files exist for those systems.

## Python Only (Nothing to Install)

Run with Python 3.13:

`ch7_manual_backprop.py` · `ch9_synthetic_vision.py` · `ch13_generation_anatomy.py` · `ch15_minimal_rag.py` · `ch18_diffusion_step_by_step.py` · `ch22_training_budget.py` · `ch23_drift_monitoring.py` · `ch30_prompt_evaluator.py` · `ch31_agent_with_tools.py` · `ch32_mcp_contract.py --self-test` · `ch34_local_model_budget.py` · `ch35_qlearning_maze.py`

`ch1_observe_and_compare.md` is a worksheet: all it needs is a chatbot.

## With Dependencies (Python 3.10 to 3.13)

Use a virtual environment and install only the file for your project: `pip install -r requirements-chNN….txt`.

| Project | Requirements file | What else it needs | Intel Mac | Checked |
|---|---|---|---|---|
| `ch31_decision_model.py` | `requirements-ch31.txt` | downloads ~0.6 GB (or ~1.7 GB with `--model root`); GPU optional | no | CPU and GPU, both models |
| `ch36_transcribe_audio.py` | `requirements-ch36.txt` | an audio file of yours; downloads the model the first time | yes | CPU, with `faster-whisper` |
| `ch38_basic_tabular.py` | `requirements-ch38.txt` | nothing | yes | complete |
| `ch42_compress_detector.py` | `requirements-ch42-detector.txt` | ~250 MB, 5 to 15 min; NVIDIA GPU optional ([guide](ch42_compress_detector.md)) | no | complete on GPU (RTX 3050 6 GB), with 100 calibration images |
| `ch42_face_to_led.md` | `requirements-ch42-face.txt` | webcam; Proteus or Wokwi | yes | the program runs on blank frames and warns when there's no serial port; **not** tested with a webcam, an Arduino, or a simulator |
| `ch42_tinyml_without_hardware.md` | `requirements-ch42-tinyml.txt` (rung 5 only) | free Wokwi and Edge Impulse accounts | no | the Python program with a public model; **not** the browser rungs or the sketches |

## These Need Something That Couldn't Be Fully Checked Here

| Project | What it needs | Checked |
|---|---|---|
| `ch43_deployment_server.md` | an Ubuntu server (paid, or a virtual machine) and a domain for HTTPS | only that `app.py` responds locally, with a stand-in for the model; **not** the server, Docker, Ollama, or Caddy |
| Chapter 34, local models | [Ollama](https://ollama.com) and several GB of downloads | the budget script; **not** `ollama pull` / `ollama run` |
| Chapter 19, LoRA on diffusion | GPU; the project is in the book, with no file here | no |
| Chapter 23, TensorRT | NVIDIA GPU, TensorRT, and Model Optimizer; the commands are in the book | the ONNX FP16 export and `--npz` come out of the Chapter 42 project; **not** TensorRT |

No project needs API keys.

## Third-Party Licenses

The compression project uses Ultralytics YOLO (**AGPL-3.0**): read the notice in its guide before you use it in a product. The Laya model in Chapter 31 is Apache 2.0.

## Rules of the Game

1. **Run before you change anything.** Read the output and compare it with what you expected.
2. **Break one thing per script.** Change a parameter and predict the result *before* you run it. Write the prediction down in `errors.md`.
3. **Check with the Answer Key.** The book's Quick Checks and Exercises by Level have reasoned answers in the final appendix.
4. **No GPU? Don't stop.** Everything that isn't training from scratch can be learned with small numbers.
