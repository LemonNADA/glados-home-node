#!/usr/bin/env python3
"""GLaDOS STT-03: five voice-recording checks against local Wyoming GigaAM."""
import json
import re
import socket
import subprocess
import sys
import time
import wave
from datetime import datetime
from pathlib import Path

TESTS = {
    "test02": "ГЛаДОС, доброе утро. Скажи, какая сегодня погода, и напомни, что мне нужно сделать.",
    "test03": "Включи свет в кабинете на третьем этаже, а в гостиной на первом этаже включи.",
    "test04": "Поставь таймер на пятнадцать минут. Через двадцать секунд напомни проверить духовку.",
    "test05": "ГЛаДОС, не включай свет в спальне. Включи только освещение в коридоре.",
    "test06": "Какая сейчас температура воды в бассейне? И сколько устройств подключено к нашей домашней сети?",
}

HERE = Path(__file__).resolve().parent
HOST, PORT = "127.0.0.1", 10300


def normalize(text):
    return re.findall(r"\w+", text.lower().replace("ё", "е"), flags=re.UNICODE)


def word_error_rate(reference, hypothesis):
    a, b = normalize(reference), normalize(hypothesis)
    row = list(range(len(b) + 1))
    for i, word_a in enumerate(a, start=1):
        new = [i]
        for j, word_b in enumerate(b, start=1):
            new.append(min(new[-1] + 1, row[j] + 1, row[j - 1] + (word_a != word_b)))
        row = new
    return row[-1], len(a), round(100 * row[-1] / max(len(a), 1), 1)


def wyoming_transcribe(wav_path):
    with wave.open(str(wav_path), "rb") as wav:
        rate, width, channels = wav.getframerate(), wav.getsampwidth(), wav.getnchannels()
        duration = wav.getnframes() / rate
        if (rate, width, channels) != (16000, 2, 1):
            raise ValueError(f"Invalid WAV parameters: {rate} Hz, {width} bytes, {channels} channels")
        audio = wav.readframes(wav.getnframes())
        props = {"rate": rate, "width": width, "channels": channels}
        start = time.monotonic()
        with socket.create_connection((HOST, PORT), timeout=10) as sock:
            sock.settimeout(120)

            def send(header, payload=b""):
                sock.sendall((json.dumps(header) + "\n").encode("utf-8") + payload)

            send({"type": "transcribe", "data": {"language": "ru"}})
            send({"type": "audio-start", "data": props})
            send({"type": "audio-chunk", "data": props, "payload_length": len(audio)}, audio)
            send({"type": "audio-stop"})
            with sock.makefile("rb") as f:
                header_line = f.readline()
                if not header_line:
                    raise RuntimeError("Wyoming closed the connection without a response")
                header = json.loads(header_line)
                data = json.loads(f.read(header["data_length"])) if header.get("data_length") else header.get("data", {})
                elapsed = time.monotonic() - start
                if header.get("type") != "transcript":
                    raise RuntimeError(f"Unexpected Wyoming event: {header.get('type')} / {data}")
                return data.get("text", ""), round(duration, 2), round(elapsed, 2), round(elapsed / duration, 3)


def run():
    results = []
    print("GLaDOS STT BATCH TEST | server 127.0.0.1:10300 | GigaAM v3 CTC")
    print("A reference must match the words actually spoken; punctuation is ignored in WER.\n")
    for name, reference in TESTS.items():
        source, wav_file = HERE / (name + ".m4a"), HERE / (name + ".wav")
        print(f"=== {name.upper()} ===", flush=True)
        print("REFERENCE:", reference, flush=True)
        result = {"test": name, "reference": reference}
        try:
            if not source.is_file():
                raise FileNotFoundError(f"Missing recording: {source}")
            subprocess.run([
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
                "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_file)
            ], check=True)
            text, duration, elapsed, rtf = wyoming_transcribe(wav_file)
            edits, words, wer = word_error_rate(reference, text)
            result.update({"status": "OK", "recognized": text, "audio_seconds": duration,
                           "elapsed_seconds": elapsed, "rtf": rtf, "word_errors": edits,
                           "reference_words": words, "wer_percent": wer})
            print("RECOGNIZED:", text)
            print(f"AUDIO: {duration}s | TIME: {elapsed}s | RTF: {rtf} | WER: {wer}% ({edits}/{words})")
        except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
            result.update({"status": "ERROR", "error": str(exc)})
            print("ERROR:", exc)
        results.append(result)
        print(flush=True)
    output = HERE / "stt-batch-results.json"
    output.write_text(json.dumps({"created": datetime.now().astimezone().isoformat(),
                                  "server": f"{HOST}:{PORT}", "tests": results},
                                 ensure_ascii=False, indent=2), encoding="utf-8")
    ok = sum(r["status"] == "OK" for r in results)
    print(f"RESULT: {ok}/{len(TESTS)} requests completed; saved to {output}")
    print("NOTE: 5 completed transcriptions do not guarantee 100% recognition in all environments.")
    return 0 if ok == len(TESTS) else 1


if __name__ == "__main__":
    sys.exit(run())