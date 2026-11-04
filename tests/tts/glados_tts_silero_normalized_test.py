#!/usr/bin/env python3
"""GLaDOS AI NODE: Silero v5_6_ru text-normalization follow-up.

Runs offline on Raspberry Pi 5. Keeps prior raw-text comparison results intact.
Generates 3 corrected phrases for each of xenia and kseniya, with a JSON report.
"""
import datetime
import json
import time
import wave
from pathlib import Path

import torch

BASE = Path.home() / "glados-data" / "tts" / "silero"
MODEL = BASE / "v5_6_ru.pt"
OUT = BASE / "silero-normalized-2026-11-04"
RATE = 48000
VOICES = ("xenia", "kseniya")
TESTS = (
    (
        "name",
        "Здравствуйте. Я Гладос. Голосовой модуль работает.",
        "Здравствуйте. Я Гл+адос. Голосовой модуль работает.",
    ),
    (
        "numbers",
        "Сейчас 22:35. В кабинете 22 градуса. Температура воды в бассейне 28,5 градуса, влажность 47 процентов.",
        "Сейчас двадцать два часа тридцать пять минут. В кабинете двадцать два градуса. Температура воды в бассейне двадцать восемь с половиной градусов, влажность сорок семь процентов.",
    ),
    (
        "english_terms",
        "Гладос проверила соединение Wi-Fi с Home Assistant. Сетевое хранилище NAS доступно, но датчик на третьем этаже не отвечает. Я сообщу вам, когда связь восстановится.",
        "Гл+адос проверила соединение вай-фай с Хоум Ассистент. Сетевое хранилище эн-эй-эс доступно, но датчик на третьем этаже не отвечает. Я сообщу вам, когда связь восстановится.",
    ),
)


def duration(path):
    with wave.open(str(path), "rb") as wav:
        if wav.getframerate() <= 0 or wav.getnframes() <= 0:
            raise ValueError("WAV is empty or invalid")
        return wav.getnframes() / wav.getframerate()


def main():
    if not MODEL.exists():
        raise SystemExit(f"MODEL NOT FOUND: {MODEL}")
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    t0 = time.monotonic()
    model = torch.package.PackageImporter(str(MODEL)).load_pickle("tts_models", "model")
    model.to(torch.device("cpu"))
    loading = time.monotonic() - t0
    print(f"SILERO NORMALIZED TEST | torch {torch.__version__} | load {loading:.2f}s")
    print(f"OUTPUT: {OUT}")
    results = []
    for voice in VOICES:
        for test, original, spoken in TESTS:
            path = OUT / f"{voice}_{test}_normalized.wav"
            t0 = time.monotonic()
            try:
                model.save_wav(text=spoken, speaker=voice, sample_rate=RATE, audio_path=str(path))
                elapsed = time.monotonic() - t0
                audio_sec = duration(path)
                result = {
                    "voice": voice, "test": test, "original_text": original,
                    "tts_text": spoken, "filename": path.name,
                    "seconds_synthesis": round(elapsed, 3),
                    "seconds_audio": round(audio_sec, 3),
                    "rtf": round(elapsed / audio_sec, 4), "status": "ok",
                }
                print(f"OK {path.name} | synth {elapsed:.2f}s | audio {audio_sec:.2f}s | RTF {result['rtf']}")
            except Exception as exc:
                result = {"voice": voice, "test": test, "original_text": original,
                          "tts_text": spoken, "filename": path.name,
                          "status": "error", "error": repr(exc)}
                print(f"ERROR {path.name}: {exc}")
            results.append(result)
    report = {
        "suite": "Silero TTS follow-up: manually normalized Russian input",
        "date": datetime.datetime.now().astimezone().isoformat(),
        "model": str(MODEL), "sample_rate": RATE, "threads": 4,
        "torch": torch.__version__, "model_load_seconds": round(loading, 3),
        "notes": [
            "Original raw-text baseline remains in silero-results-2026-11-04 and is not overwritten.",
            "Text replacement is manually prepared for a controlled experiment, NOT a production number normalizer.",
            "TTS-only transliterations retain the semantic content but need listening verification.",
        ],
        "results": results,
    }
    destination = OUT / "silero-normalized-results.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    successes = sum(item["status"] == "ok" for item in results)
    print(f"RESULT: {successes}/{len(results)} WAV created | JSON: {destination}")


if __name__ == "__main__":
    main()
