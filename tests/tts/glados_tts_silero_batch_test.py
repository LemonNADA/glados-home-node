#!/usr/bin/env python3
"""GLaDOS TTS-02: five identical Russian test prompts on Silero v5_6_ru speakers.

Runs locally on Raspberry Pi 5, Python 3.13 + torch, using the existing Silero model.
WAV and JSON results are saved outside the Git repository.
"""
import datetime
import json
import platform
import time
import wave
from pathlib import Path

import torch

ROOT = Path.home() / "glados-data" / "tts" / "silero"
MODEL_PATH = ROOT / "v5_6_ru.pt"
OUTPUT = ROOT / "silero-results-2026-11-04"
SAMPLE_RATE = 48000
VOICES = ("xenia", "kseniya")
TESTS = (
    (
        "tts01_stress",
        "Здравствуйте. Я Гладос. Голосовой модуль работает. Система начала проверку кабелей и датчиков. Через минуту вам позвонит инженер.",
    ),
    (
        "tts02_homographs",
        "На двери висит старый замок. Из окна замка виден сад. Я плачу за электричество, но иногда плачу от боли.",
    ),
    (
        "tts03_numbers",
        "Сейчас 22:35. В кабинете 22 градуса. Температура воды в бассейне 28,5 градуса, влажность 47 процентов.",
    ),
    (
        "tts04_intonation",
        "Включить свет в кабинете? Нет, не включай. Пожалуйста, выключи свет в гостиной. В спальне освещение уже выключено!",
    ),
    (
        "tts05_assistant",
        "Гладос проверила соединение Wi-Fi с Home Assistant. Сетевое хранилище NAS доступно, но датчик на третьем этаже не отвечает. Я сообщу вам, когда связь восстановится.",
    ),
)


def wav_duration(path):
    with wave.open(str(path), "rb") as f:
        if f.getframerate() <= 0:
            raise ValueError("Invalid WAV sample rate")
        return f.getnframes() / f.getframerate(), f.getframerate(), f.getnchannels()


def main():
    if not MODEL_PATH.is_file():
        raise SystemExit(f"MODEL NOT FOUND: {MODEL_PATH}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    start_load = time.monotonic()
    model = torch.package.PackageImporter(str(MODEL_PATH)).load_pickle("tts_models", "model")
    model.to(torch.device("cpu"))
    load_sec = time.monotonic() - start_load
    print(f"SILERO v5_6_ru | PyTorch {torch.__version__} | model load {load_sec:.2f} s")
    print(f"Outputs: {OUTPUT}")

    records = []
    for speaker in VOICES:
        for test_id, text in TESTS:
            filename = f"{speaker}_{test_id}.wav"
            dest = OUTPUT / filename
            t0 = time.monotonic()
            try:
                model.save_wav(text=text, speaker=speaker, sample_rate=SAMPLE_RATE, audio_path=str(dest))
                elapsed = time.monotonic() - t0
                duration, rate, channels = wav_duration(dest)
                record = {"speaker": speaker, "test": test_id, "text": text, "file": filename,
                          "synthesis_seconds": round(elapsed, 4), "audio_seconds": round(duration, 4),
                          "rtf": round(elapsed / duration, 4) if duration else None,
                          "sample_rate_hz": rate, "channels": channels, "status": "ok"}
                print(f"OK {filename}: audio {duration:.2f}s, synth {elapsed:.2f}s, RTF {record['rtf']}")
            except Exception as exc:
                record = {"speaker": speaker, "test": test_id, "text": text,
                          "file": filename, "status": "error", "error": repr(exc)}
                print(f"ERROR {filename}: {exc}")
            records.append(record)

    # Name-stress probe, kept separate from the five identical baseline prompts.
    # The '+' mark is the Silero stress notation used in its Russian examples.
    for speaker in VOICES:
        text = "Здравствуйте. Я Гл+адос. Голосовой модуль работает."
        filename = f"{speaker}_name_stress_probe.wav"
        dest = OUTPUT / filename
        try:
            t0 = time.monotonic()
            model.save_wav(text=text, speaker=speaker, sample_rate=SAMPLE_RATE, audio_path=str(dest))
            elapsed = time.monotonic() - t0
            duration, _, _ = wav_duration(dest)
            record = {"speaker": speaker, "test": "name_stress_probe", "text": text, "file": filename,
                      "synthesis_seconds": round(elapsed, 4), "audio_seconds": round(duration, 4),
                      "rtf": round(elapsed / duration, 4) if duration else None,
                      "status": "ok", "note": "Extra stress-mark test; not included in baseline 5x2"}
            print(f"OK {filename}: audio {duration:.2f}s, synth {elapsed:.2f}s")
        except Exception as exc:
            record = {"speaker": speaker, "test": "name_stress_probe", "text": text,
                      "file": filename, "status": "error", "error": repr(exc)}
            print(f"ERROR {filename}: {exc}")
        records.append(record)

    report = {"test_suite": "GLaDOS TTS-02 Silero v5_6_ru",
              "created_at": datetime.datetime.now().astimezone().isoformat(),
              "platform": platform.platform(), "python": platform.python_version(),
              "torch": torch.__version__, "model_path": str(MODEL_PATH),
              "sample_rate_hz": SAMPLE_RATE, "threads": 4,
              "model_load_seconds": round(load_sec, 4),
              "comparison_note": "Baseline prompts are unchanged from Piper; direct Piper Wyoming timing is not equivalent to local Silero timing.",
              "results": records}
    json_path = OUTPUT / "silero-results.json"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    ok_baseline = sum(r["status"] == "ok" for r in records if r["test"] != "name_stress_probe")
    print(f"RESULT: {ok_baseline}/10 baseline WAVs completed, JSON: {json_path}")
    print("Note: Correct pronunciation and voice quality require listening to the WAVs.")


if __name__ == "__main__":
    main()
