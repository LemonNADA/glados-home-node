#!/usr/bin/env python3
"""GLaDOS TTS-01: repeatable five-phrase Wyoming/Piper evaluation.

Requires only the Python standard library; run on the Raspberry Pi with
Wyoming Piper listening on 127.0.0.1:10200.
"""

import json
import socket
import sys
import time
import wave
from datetime import datetime, timezone
from pathlib import Path

HOST = "127.0.0.1"
PORT = 10200
OUT = Path(__file__).resolve().parent / "piper-results-2026-11-04"
PHRASES = {
    "tts01_stress": "Здравствуйте. Я Гладос. Голосовой модуль работает. Система начала проверку кабелей и датчиков. Через минуту вам позвонит инженер.",
    "tts02_homographs": "На двери висит старый замок. Из окна замка виден сад. Я плачу за электричество, но иногда плачу от боли.",
    "tts03_numbers": "Сейчас 22:35. В кабинете 22 градуса. Температура воды в бассейне 28,5 градуса, влажность 47 процентов.",
    "tts04_intonation": "Включить свет в кабинете? Нет, не включай. Пожалуйста, выключи свет в гостиной. В спальне освещение уже выключено!",
    "tts05_assistant": "Гладос проверила соединение Wi-Fi с Home Assistant. Сетевое хранилище NAS доступно, но датчик на третьем этаже не отвечает. Я сообщу вам, когда связь восстановится.",
}


def read_message(stream):
    line = stream.readline()
    if not line:
        raise ConnectionError("Wyoming closed the connection unexpectedly")
    header = json.loads(line.decode("utf-8"))
    data = dict(header.get("data") or {})
    if header.get("data_length", 0):
        extra = stream.read(header["data_length"])
        if len(extra) != header["data_length"]:
            raise ConnectionError("Incomplete Wyoming event data")
        data.update(json.loads(extra.decode("utf-8")))
    n = header.get("payload_length", 0)
    payload = stream.read(n) if n else b""
    if len(payload) != n:
        raise ConnectionError("Incomplete Wyoming audio payload")
    return header.get("type"), data, payload


def synthesize(text, output_wav):
    start = time.monotonic()
    chunks = []
    first_audio_seconds = None
    fmt = None
    with socket.create_connection((HOST, PORT), timeout=10) as sock:
        sock.settimeout(120)
        sock.sendall((json.dumps({"type": "synthesize", "data": {"text": text}}, ensure_ascii=False) + "\n").encode("utf-8"))
        with sock.makefile("rb") as stream:
            while True:
                kind, data, payload = read_message(stream)
                if kind == "error":
                    raise RuntimeError(f"Wyoming error: {data}")
                if kind == "audio-start":
                    fmt = {k: int(data[k]) for k in ("rate", "width", "channels")}
                elif kind == "audio-chunk":
                    if fmt is None:
                        fmt = {k: int(data[k]) for k in ("rate", "width", "channels")}
                    if payload:
                        if first_audio_seconds is None:
                            first_audio_seconds = time.monotonic() - start
                        chunks.append(payload)
                elif kind == "audio-stop":
                    break
                else:
                    raise RuntimeError(f"Unexpected Wyoming event: {kind}")
    total_seconds = time.monotonic() - start
    audio_bytes = b"".join(chunks)
    if not fmt or not audio_bytes:
        raise RuntimeError("Piper returned no audio")
    if fmt["width"] != 2 or fmt["channels"] != 1:
        raise RuntimeError(f"Unexpected PCM format: {fmt}")
    with wave.open(str(output_wav), "wb") as wav:
        wav.setnchannels(fmt["channels"])
        wav.setsampwidth(fmt["width"])
        wav.setframerate(fmt["rate"])
        wav.writeframes(audio_bytes)
    audio_seconds = len(audio_bytes) / (fmt["rate"] * fmt["width"] * fmt["channels"])
    return {
        "sample_rate_hz": fmt["rate"],
        "audio_seconds": round(audio_seconds, 3),
        "total_seconds": round(total_seconds, 3),
        "first_audio_seconds": round(first_audio_seconds, 3),
        "rtf": round(total_seconds / audio_seconds, 3),
        "audio_bytes": len(audio_bytes),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    print("GLaDOS TTS-01 | Piper / Wyoming | 127.0.0.1:10200", flush=True)
    for index, (name, text) in enumerate(PHRASES.items(), 1):
        wav_path = OUT / f"{name}.wav"
        print(f"\n=== {index}/5 {name} ===\nTEXT: {text}", flush=True)
        result = {"id": name, "text": text, "file": wav_path.name}
        try:
            metrics = synthesize(text, wav_path)
            result.update({"status": "OK", **metrics})
            print(f"OK: {wav_path.name} | audio {metrics['audio_seconds']} s | first audio {metrics['first_audio_seconds']} s | total {metrics['total_seconds']} s | RTF {metrics['rtf']}", flush=True)
        except (OSError, ValueError, RuntimeError, ConnectionError, json.JSONDecodeError) as exc:
            result.update({"status": "ERROR", "error": str(exc)})
            print(f"ERROR: {exc}", flush=True)
        results.append(result)
    report = OUT / "piper-results.json"
    report.write_text(json.dumps({"generated_at": datetime.now(timezone.utc).isoformat(), "engine": "Piper via Wyoming", "port": PORT, "tests": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    success = sum(r["status"] == "OK" for r in results)
    print(f"\nRESULT: {success}/5 WAV files created. JSON: {report}", flush=True)
    print("Note: pronunciation and voice quality require listening to each WAV.")
    return 0 if success == 5 else 1


if __name__ == "__main__":
    sys.exit(main())
