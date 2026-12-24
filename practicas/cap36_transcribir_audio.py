# -*- coding: utf-8 -*-
"""practicas/cap36_transcribir_audio.py — Capítulo 36: tu transcriptor con Whisper.

Uso:      python cap36_transcribir_audio.py audio.mp3 [--modelo base]
Requisitos (marcado 🔧 en el README): instalar UNA de las dos opciones:
    pip install -r requirements-cap36.txt   (faster-whisper: recomendado, más
                                             rápido en CPU y no pide FFmpeg)
    pip install openai-whisper              (el original de OpenAI, el del
                                             capítulo; necesita FFmpeg instalado)
Descarga el modelo la primera vez (~75 MB el 'base').

Qué practicas:
  1. El flujo completo ASR del capítulo: audio -> segmentos con marcas de tiempo.
  2. La tabla de decisión de tamaños: tiny/base/small/medium/large.
  3. El control de calidad post-transcripción: el 20% que da el 80%.

Rompe una cosa: transcribe el mismo audio con 'tiny' y con 'small' y compara
el WER a ojo (o con un fragmento cuya transcripción conozcas).
"""

import argparse
import sys

TAMANOS = {
    "tiny": "~75 MB, rápido, comete errores con nombres propios",
    "base": "~140 MB, buen equilibrio para notas y reuniones",
    "small": "~460 MB, mejor con acentos variados",
    "medium": "~1.5 GB, lento en CPU, casi siempre acierta",
    "large": "~3 GB, usa GPU o tendrás tiempo de hacer un café",
}

def main():
    parser = argparse.ArgumentParser(description="Transcribe un audio con Whisper")
    parser.add_argument("audio", help="ruta al archivo de audio (mp3, wav, m4a...)")
    parser.add_argument("--modelo", default="base", choices=TAMANOS, help="tamaño del modelo")
    parser.add_argument("--idioma", default="es", help="código de idioma (es, en, pt...)")
    args = parser.parse_args()

    print(f"Modelo elegido: {args.modelo} — {TAMANOS[args.modelo]}\n")

    # Intento 1: faster-whisper (más rápido en CPU)
    try:
        from faster_whisper import WhisperModel
        modelo = WhisperModel(args.modelo, device="cpu", compute_type="int8")
        segmentos, info = modelo.transcribe(args.audio, language=args.idioma)
        print(f"Duración detectada: {info.duration:.1f} s\n")
        for seg in segmentos:
            print(f"[{seg.start:7.2f} -> {seg.end:7.2f}] {seg.text.strip()}")
        return
    except ImportError:
        pass

    # Intento 2: openai-whisper clásico
    try:
        import whisper
        modelo = whisper.load_model(args.modelo)
        resultado = modelo.transcribe(args.audio, language=args.idioma)
        for seg in resultado["segments"]:
            print(f"[{seg['start']:7.2f} -> {seg['end']:7.2f}] {seg['text'].strip()}")
        return
    except ImportError:
        pass

    print("No tienes Whisper instalado. Instala UNA opción:")
    print("    pip install -r requirements-cap36.txt   (faster-whisper)")
    print("    pip install openai-whisper")
    print("y vuelve a correr este script. (Nada se descarga hasta entonces.)")
    sys.exit(1)

if __name__ == "__main__":
    main()
