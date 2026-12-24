# -*- coding: utf-8 -*-
"""practice/ch36_transcribe_audio.py — Chapter 36: your transcriber with Whisper.

Usage:    python ch36_transcribe_audio.py audio.mp3 [--model base]
Requirements (marked 🔧 in the README): install ONE of the two options:
    pip install -r requirements-ch36.txt   (faster-whisper: recommended, faster
                                            on CPU and doesn't need FFmpeg)
    pip install openai-whisper             (OpenAI's original, the one in the
                                            chapter; needs FFmpeg installed)
It downloads the model the first time (~75 MB for 'base').

What you practice:
  1. The chapter's full ASR flow: audio -> timestamped segments.
  2. The size decision table: tiny/base/small/medium/large.
  3. Post-transcription quality control: the 20% that gives 80%.

Break something: transcribe the same audio with 'tiny' and with 'small' and compare
the WER by eye (or with a clip whose transcript you know).
"""

import argparse
import sys

SIZES = {
    "tiny": "~75 MB, fast, makes mistakes with proper names",
    "base": "~140 MB, good balance for notes and meetings",
    "small": "~460 MB, better with varied accents",
    "medium": "~1.5 GB, slow on CPU, almost always right",
    "large": "~3 GB, use a GPU or you'll have time to make coffee",
}

def main():
    parser = argparse.ArgumentParser(description="Transcribe audio with Whisper")
    parser.add_argument("audio", help="path to the audio file (mp3, wav, m4a...)")
    parser.add_argument("--model", default="base", choices=SIZES, help="model size")
    parser.add_argument("--language", default="en", help="language code (en, es, pt...)")
    args = parser.parse_args()

    print(f"Chosen model: {args.model} — {SIZES[args.model]}\n")

    # Attempt 1: faster-whisper (faster on CPU)
    try:
        from faster_whisper import WhisperModel
        model = WhisperModel(args.model, device="cpu", compute_type="int8")
        segments, info = model.transcribe(args.audio, language=args.language)
        print(f"Detected duration: {info.duration:.1f} s\n")
        for seg in segments:
            print(f"[{seg.start:7.2f} -> {seg.end:7.2f}] {seg.text.strip()}")
        return
    except ImportError:
        pass

    # Attempt 2: classic openai-whisper
    try:
        import whisper
        model = whisper.load_model(args.model)
        result = model.transcribe(args.audio, language=args.language)
        for seg in result["segments"]:
            print(f"[{seg['start']:7.2f} -> {seg['end']:7.2f}] {seg['text'].strip()}")
        return
    except ImportError:
        pass

    print("Whisper isn't installed. Install ONE option:")
    print("    pip install -r requirements-ch36.txt   (faster-whisper)")
    print("    pip install openai-whisper")
    print("and run this script again. (Nothing is downloaded until then.)")
    sys.exit(1)

if __name__ == "__main__":
    main()
