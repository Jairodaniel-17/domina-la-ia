**[English version → README.en.md](README.en.md)**

# Prácticas de los libros *Domina la IA*

Material de práctica de la serie *Domina la IA* y de *Domina la IA Generativa*, de Jairo Mendoza. Todo está en la carpeta [`practicas/`](practicas/).

**Busca tu libro:** [1](#libro-1--prompts-agentes-y-mcp) · [2](#libro-2--modelos-de-lenguaje-y-rag) · [3](#libro-3--imagen-vídeo-y-3d-con-ia) · [4](#libro-4--de-la-neurona-al-transformer) · [5](#libro-5--llevar-la-ia-a-producción) · [6](#libro-6--ia-responsable) · [7](#libro-7--voz-robots-y-ciencia-con-ia) · [8](#libro-8--ia-en-el-mundo-real) · [9](#libro-9--matemática-y-cómputo-para-ia) · [edición completa o tomos](#edición-completa-o-tomos) · [cómo instalar](#cómo-instalar-y-ejecutar)

El número del archivo (`cap30`, `cap13`…) es el del capítulo en la edición completa, por eso no empieza en 1 en los libros cortos. Las tablas de abajo ya hacen la cuenta. Los capítulos que no salen en la tabla no tienen archivos.

## Libro 1 · Prompts, agentes y MCP

En Amazon: [Kindle](https://www.amazon.com/dp/B0HXPNF6XX) · [papel](https://www.amazon.com/dp/B0HXNY9MBY) · [papel a color](https://www.amazon.com/dp/B0HXQZK5NR)

| Tu capítulo | Archivos en `practicas/` | Necesitas |
|---|---|---|
| 1 | `cap30_evaluador_de_prompts.py` | Python |
| 2 | `cap31_agente_con_herramientas.py` | Python |
| 2 | `cap31_modelo_de_decision.py` y `.md` | [librerías](practicas/README.md) |
| 3 | `cap32_contrato_mcp.py --self-test` | Python |
| 5 | `cap34_presupuesto_modelo_local.py` | Python (el resto del capítulo, Ollama) |

## Libro 2 · Modelos de lenguaje y RAG

En Amazon: [Kindle](https://www.amazon.com/dp/B0HXPZ4JRK)

| Tu capítulo | Archivos en `practicas/` | Necesitas |
|---|---|---|
| 1 | `cap13_anatomia_generacion.py` | Python |
| 3 | `cap15_rag_minimo.py` | Python |

## Libro 3 · Imagen, vídeo y 3D con IA

| Tu capítulo | Archivos en `practicas/` | Necesitas |
|---|---|---|
| 2 | `cap18_difusion_paso_a_paso.py` | Python |
| 3 | sin archivo: el proyecto está en el libro | GPU |

## Libro 4 · De la neurona al Transformer

| Tu capítulo | Archivos en `practicas/` | Necesitas |
|---|---|---|
| 2 | `cap7_backprop_manual.py` | Python |
| 4 | `cap9_vision_sintetica.py` | Python |

## Libro 5 · Llevar la IA a producción

| Tu capítulo | Archivos en `practicas/` | Necesitas |
|---|---|---|
| 2 | `cap22_presupuesto_entrenamiento.py` | Python |
| 3 | `cap23_monitorizacion_deriva.py` | Python |
| 3 (TensorRT) | `cap42_comprimir_detector.py` y `.md` | [librerías](practicas/README.md) y GPU NVIDIA |

## Libro 6 · IA responsable

Este libro no tiene archivos de práctica: sus actividades se hacen con lo que explica cada capítulo.

## Libro 7 · Voz, robots y ciencia con IA

| Tu capítulo | Archivos en `practicas/` | Necesitas |
|---|---|---|
| 1 | `cap35_qlearning_laberinto.py` | Python |
| 2 | `cap36_transcribir_audio.py` | [librerías](practicas/README.md) |
| 4 | `cap38_tabular_basico.py` | [librerías](practicas/README.md) |

## Libro 8 · IA en el mundo real

| Tu capítulo | Archivos en `practicas/` | Necesitas |
|---|---|---|
| 1 | `cap42_tinyml_sin_hardware.md` | un navegador |
| 1 | `cap42_rostro_a_led.md` | [librerías](practicas/README.md) y webcam |
| 1 | `cap42_comprimir_detector.py` y `.md` | [librerías](practicas/README.md) |
| 2 | `cap43_servidor_despliegue.md` | un servidor (opcional) |

## Libro 9 · Matemática y cómputo para IA

| Tu capítulo | Archivos en `practicas/` | Necesitas |
|---|---|---|
| 1 | `cap1_observa_y_compara.md` | un chatbot |

## Edición completa o tomos

El número del archivo es el de tu capítulo: el capítulo 13 usa `cap13_…`.

## Cómo instalar y ejecutar

### 1. Descarga las prácticas

Sin Git: en la página del repositorio, botón **Code → Download ZIP**, y descomprímelo. Con Git:

```bash
git clone https://github.com/Jairodaniel-17/domina-la-ia
```

Luego abre una terminal dentro de la carpeta `practicas` (tras el ZIP la carpeta de fuera se llama `domina-la-ia-main`):

```bash
cd domina-la-ia/practicas
```

### 2. Instala Python

Recomendado: **3.12**. Para los scripts marcados «Python» basta 3.9 o superior; los que piden librerías, de 3.10 a 3.13.

- **Windows:** instalador de [python.org](https://www.python.org/downloads/) (marca *Add python.exe to PATH*) o `winget install Python.Python.3.12`.
- **Mac:** instalador de python.org o `brew install python@3.12`.
- **Linux:** suele venir instalado (`python3 --version`). En Debian y Ubuntu, para el paso 4: `sudo apt install python3-venv`.

### 3. Ejecuta un script sin librerías

```text
Windows:       py cap7_backprop_manual.py
Mac y Linux:   python3 cap7_backprop_manual.py
```

### 4. Solo si tu práctica pide librerías: entorno virtual

Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-cap38.txt
python cap38_tabular_basico.py
```

Si PowerShell no deja activar, ejecuta antes `Set-ExecutionPolicy -Scope Process RemoteSigned`.

Mac y Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-cap38.txt
python cap38_tabular_basico.py
```

Cambia `cap38` por tu práctica. Con el entorno activado, `python` funciona en los tres sistemas. Qué pide cada una (descargas, GPU, webcam, sistemas donde no corre) está en [`practicas/README.md`](practicas/README.md).

## Cómo aprovecharlas

El libro propone tres archivos por capítulo: `notas.md` (explica con tus palabras lo aprendido), `experimento.py` (una idea mínima probada) y `errores.md` (qué falló y cómo lo descubriste). Estos scripts **son tus `experimento.py` de partida**: cópialos a tu carpeta, ejecútalos y luego rómpelos a propósito.
