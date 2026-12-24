[Versión en español](README.md)

# Practice Projects for Jairo Mendoza's AI Books

Hands-on material for the English edition of Jairo Mendoza's AI books. Everything in English is in the [`practice/`](practice/) folder.

**Find your book:** [1](#book-1--prompts-agents-and-mcp) · [2](#book-2--language-models-and-rag) · [3](#book-3--ai-images-video-and-3d) · [4](#book-4--from-neurons-to-transformers) · [5](#book-5--ai-in-production) · [6](#book-6--responsible-ai-bias-deception-and-the-law) · [7](#book-7--voice-robots-and-science-with-ai) · [8](#book-8--ai-in-the-real-world) · [9](#book-9--math-and-compute-for-ai) · [complete edition](#complete-edition-or-volumes) · [setup](#how-to-set-up-and-run)

The number in the file name (`ch30`, `ch13`…) is the chapter number in the complete edition, which is why it doesn't start at 1 in the short books. The tables below do the math for you. Chapters that aren't listed have no files.

> The book may cite these files by their Spanish paths (`practicas/cap…`). The English version has the same chapter number, in `practice/ch…`.

## Book 1 · Prompts, Agents, and MCP

| Your chapter | Files in `practice/` | You need |
|---|---|---|
| 1 | `ch30_prompt_evaluator.py` | Python |
| 2 | `ch31_agent_with_tools.py` | Python |
| 2 | `ch31_decision_model.py` and `.md` | [libraries](practice/README.md) |
| 3 | `ch32_mcp_contract.py --self-test` | Python |
| 5 | `ch34_local_model_budget.py` | Python (Ollama for the rest of the chapter) |

## Book 2 · Language Models and RAG

| Your chapter | Files in `practice/` | You need |
|---|---|---|
| 1 | `ch13_generation_anatomy.py` | Python |
| 3 | `ch15_minimal_rag.py` | Python |

## Book 3 · AI Images, Video, and 3D

| Your chapter | Files in `practice/` | You need |
|---|---|---|
| 2 | `ch18_diffusion_step_by_step.py` | Python |
| 3 | no file: the project is in the book | GPU |

## Book 4 · From Neurons to Transformers

| Your chapter | Files in `practice/` | You need |
|---|---|---|
| 2 | `ch7_manual_backprop.py` | Python |
| 4 | `ch9_synthetic_vision.py` | Python |

## Book 5 · AI in Production

| Your chapter | Files in `practice/` | You need |
|---|---|---|
| 2 | `ch22_training_budget.py` | Python |
| 3 | `ch23_drift_monitoring.py` | Python |
| 3 (TensorRT) | `ch42_compress_detector.py` and `.md` | [libraries](practice/README.md) and an NVIDIA GPU |

## Book 6 · Responsible AI: Bias, Deception, and the Law

This book has no practice files: its activities use what each chapter explains.

## Book 7 · Voice, Robots, and Science with AI

| Your chapter | Files in `practice/` | You need |
|---|---|---|
| 1 | `ch35_qlearning_maze.py` | Python |
| 2 | `ch36_transcribe_audio.py` | [libraries](practice/README.md) |
| 4 | `ch38_basic_tabular.py` | [libraries](practice/README.md) |

## Book 8 · AI in the Real World

| Your chapter | Files in `practice/` | You need |
|---|---|---|
| 1 | `ch42_tinyml_without_hardware.md` | a browser |
| 1 | `ch42_face_to_led.md` | [libraries](practice/README.md) and a webcam |
| 1 | `ch42_compress_detector.py` and `.md` | [libraries](practice/README.md) |
| 2 | `ch43_deployment_server.md` | a server (optional) |

## Book 9 · Math and Compute for AI

| Your chapter | Files in `practice/` | You need |
|---|---|---|
| 1 | `ch1_observe_and_compare.md` | a chatbot |

## Complete Edition or Volumes

The file number is your chapter number: Chapter 13 uses `ch13_…`.

## How to Set Up and Run

### 1. Download the projects

Without Git: on the repository page, click **Code → Download ZIP**, and unzip it. With Git:

```bash
git clone https://github.com/Jairodaniel-17/domina-la-ia
```

Then open a terminal inside the `practice` folder (after unzipping, the outer folder is named `domina-la-ia-main`):

```bash
cd domina-la-ia/practice
```

### 2. Install Python

Recommended: **3.12**. For the scripts marked "Python", 3.9 or later is enough; the ones that need libraries take 3.10 to 3.13.

- **Windows:** the installer from [python.org](https://www.python.org/downloads/) (check *Add python.exe to PATH*) or `winget install Python.Python.3.12`.
- **Mac:** the python.org installer or `brew install python@3.12`.
- **Linux:** it's usually already there (`python3 --version`). On Debian and Ubuntu, for step 4: `sudo apt install python3-venv`.

### 3. Run a script that needs no libraries

```text
Windows:         py ch7_manual_backprop.py
Mac and Linux:   python3 ch7_manual_backprop.py
```

### 4. Only if your project needs libraries: a virtual environment

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-ch38.txt
python ch38_basic_tabular.py
```

If PowerShell won't let you activate it, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.

Mac and Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-ch38.txt
python ch38_basic_tabular.py
```

Swap `ch38` for your project. With the environment active, `python` works on all three systems. What each one needs (downloads, GPU, webcam, systems where it doesn't run) is in [`practice/README.md`](practice/README.md).

## How to Get the Most Out of Them

The book suggests three files per chapter: `notes.md` (explain what you learned in your own words), `experiment.py` (one small idea, tested), and `errors.md` (what failed and how you found out). These scripts **are your starting `experiment.py` files**: copy them to your folder, run them, and then break them on purpose.
