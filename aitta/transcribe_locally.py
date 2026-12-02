"""
Transcribe your own audio files with Whisper on CSC's Aitta service.
Runs on any computer: the model runs on Aitta, so no GPU is needed.

    python transcribe_locally.py                                  # all files in my_audio/
    python transcribe_locally.py --audio interview.mp3 --language fi
    python transcribe_locally.py --audio /path/to/recordings --output /path/to/transcripts

Input:  an audio or video file, or a folder of them (WAV, MP3, M4A, FLAC, OGG,
        MP4, ...). Default: the folder my_audio/ next to this script.
Output: one .txt file per recording, plus transcripts.jsonl with all of them.
        Default: the folder transcripts/ next to this script.

Settings come from the file .env next to this script (copy .env.example to
.env and add your access token there), or from environment variables, which
win over .env. If no token is found, it is asked when the script starts.
Never write the token into this script, and never commit .env to git.

Each recording is sent whole, as one API call, whatever its length (tested
with recordings of a few minutes). For very long recordings you can split them
into pieces with --chunk_seconds, e.g. --chunk_seconds 600 (10 minutes); each
piece is then one API call, and the texts are joined. Files that already have a
transcript are skipped, so an interrupted run continues where it stopped.

If the model is not running on Aitta at the moment, the first request starts
it, which can take a few minutes. The script waits up to --timeout seconds.
"""
import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import time
import wave
from getpass import getpass

import numpy as np
import openai

try:
    from dotenv import load_dotenv
except ImportError:
    sys.exit("Package python-dotenv is missing: pip install -r aitta_requirements.txt")

HERE = os.path.dirname(os.path.abspath(__file__))
# Read settings from .env next to this script. Environment variables that are
# already set are not overwritten.
load_dotenv(os.path.join(HERE, ".env"))

AITTA_BASE_URL = os.environ.get("AITTA_BASE_URL", "https://aitta-api.csc.fi/openai/v1")
SAMPLE_RATE = 16000
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".webm",
                    ".mp4", ".mkv", ".mov", ".aac", ".wma"}


def find_audio_files(path):
    """A single file, or all audio files in a folder (and its subfolders)."""
    if os.path.isfile(path):
        return [path]
    files = []
    for root, _, names in os.walk(path):
        files += [os.path.join(root, n) for n in names
                  if os.path.splitext(n)[1].lower() in AUDIO_EXTENSIONS]
    return sorted(files)


def read_audio(path):
    """Any audio/video file -> 16 kHz mono float32 samples.

    ffmpeg is used when installed: it is fast, reads almost any format and
    skips damaged parts of a file instead of stopping. Without ffmpeg,
    soundfile reads WAV, FLAC and OGG.
    """
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-err_detect", "ignore_err",
               "-i", path, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"]
        result = subprocess.run(cmd, capture_output=True)
        audio = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768
        if len(audio) == 0:
            raise RuntimeError("ffmpeg could not read the file: "
                               + result.stderr.decode(errors="replace")[-300:])
        if result.stderr:
            print(f"    note: the file has errors, damaged parts were skipped "
                  f"({len(result.stderr.splitlines())} warning lines from ffmpeg)", flush=True)
        return audio

    import soundfile as sf                       # fallback without ffmpeg
    try:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
    except Exception as e:
        raise RuntimeError(f"cannot read this format without ffmpeg ({e}). "
                           "Install ffmpeg, see aitta_requirements.txt") from e
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:                       # simple resampling by interpolation
        n = int(len(audio) * SAMPLE_RATE / rate)
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
    return audio.astype(np.float32)


def split_audio(audio, chunk_seconds):
    """Split the audio into pieces of at most chunk_seconds (0 = don't split)."""
    if chunk_seconds <= 0:
        return [audio]
    size = int(chunk_seconds * SAMPLE_RATE)
    pieces = [audio[i:i + size] for i in range(0, len(audio), size)]
    return [p for p in pieces if len(p) >= SAMPLE_RATE * 0.1]   # drop a tiny leftover


def to_wav_bytes(audio):
    """16 kHz mono float samples -> a complete 16-bit WAV file in memory."""
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    return buffer.getvalue()


def transcribe_file(client, path, model, language, chunk_seconds):
    """Return (transcript, duration in seconds, number of API calls)."""
    print("    reading audio ...", flush=True)
    audio = read_audio(path)
    pieces = split_audio(audio, chunk_seconds)
    options = {"language": language} if language else {}
    texts = []
    for n, piece in enumerate(pieces, 1):
        if len(pieces) == 1:
            print(f"    sending the recording ({len(piece) / SAMPLE_RATE:.0f} s) ...", flush=True)
        else:
            print(f"    sending piece {n}/{len(pieces)} ({len(piece) / SAMPLE_RATE:.0f} s) ...", flush=True)
        t0 = time.time()
        result = client.audio.transcriptions.create(
            model=model, file=("audio.wav", to_wav_bytes(piece), "audio/wav"), **options)
        if time.time() - t0 > 60:
            print(f"    (the answer took {time.time() - t0:.0f} s: the model was probably starting)",
                  flush=True)
        texts.append(result.text.strip())
    return " ".join(t for t in texts if t), len(audio) / SAMPLE_RATE, len(pieces)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio", default=os.path.join(HERE, "my_audio"), help="Audio file or folder")
    p.add_argument("--output", default=os.path.join(HERE, "transcripts"), help="Folder for the transcripts")
    p.add_argument("--language", default=os.environ.get("AITTA_LANGUAGE") or None,
                   help="Language code, e.g. fi or en. Default: AITTA_LANGUAGE in .env, "
                        "or the model detects it")
    p.add_argument("--model", default=os.environ.get("AITTA_MODEL", "openai/whisper-large-v3"))
    p.add_argument("--chunk_seconds", type=float, default=0,
                   help="Default 0: send each recording whole. Only for very long recordings: "
                        "split into pieces of this many seconds, e.g. 600")
    p.add_argument("--timeout", type=float, default=600,
                   help="Seconds to wait for one API call (the first one may start the model)")
    p.add_argument("--overwrite", action="store_true", help="Transcribe again files that already have a transcript")
    args = p.parse_args()

    if not os.path.exists(args.audio):
        sys.exit(f"Not found: {args.audio}\nPut your recordings in {os.path.join(HERE, 'my_audio')}, "
                 f"or give the location with --audio.")
    files = find_audio_files(args.audio)
    if not files:
        sys.exit(f"No audio files found in {args.audio}")
    os.makedirs(args.output, exist_ok=True)
    if not shutil.which("ffmpeg"):
        print("Note: ffmpeg is not installed, so only WAV, FLAC and OGG files can be read.\n")

    token = os.environ.get("AITTA_API_KEY")
    if not token or token.startswith("<"):
        print(f"No access token in {os.path.join(HERE, '.env')} (AITTA_API_KEY).")
        token = getpass("Aitta access token: ")
    client = openai.OpenAI(api_key=token, base_url=AITTA_BASE_URL, max_retries=3, timeout=args.timeout)

    print(f"Model    : {args.model}, language: {args.language or 'detected by the model'}")
    print(f"Audio    : {len(files)} file(s) from {args.audio}")
    print(f"Output   : {args.output}")
    print("If the model is not running on Aitta, the first request starts it; "
          "this can take a few minutes.\n", flush=True)

    base = args.audio if os.path.isdir(args.audio) else os.path.dirname(os.path.abspath(args.audio))
    done, skipped, failed = 0, 0, []
    start = time.time()
    with open(os.path.join(args.output, "transcripts.jsonl"), "a", encoding="utf-8") as jsonl:
        for k, path in enumerate(files, 1):
            name = os.path.splitext(os.path.relpath(os.path.abspath(path), os.path.abspath(base)))[0]
            txt_path = os.path.join(args.output, name + ".txt")
            if os.path.exists(txt_path) and not args.overwrite:
                skipped += 1
                print(f"[{k}/{len(files)}] {name}: already transcribed, skipped")
                continue
            print(f"[{k}/{len(files)}] {name}", flush=True)
            try:
                t0 = time.time()
                text, duration, calls = transcribe_file(client, path, args.model, args.language,
                                                        args.chunk_seconds)
            except openai.AuthenticationError:
                sys.exit("The access token was not accepted. Check it, or get a new one from aitta.csc.fi.")
            except Exception as e:
                failed.append(path)
                print(f"    FAILED: {type(e).__name__}: {e}", flush=True)
                continue
            os.makedirs(os.path.dirname(txt_path), exist_ok=True)
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(text + "\n")
            jsonl.write(json.dumps({"file": path, "duration_s": round(duration, 1), "model": args.model,
                                    "language": args.language, "transcript": text},
                                   ensure_ascii=False) + "\n")
            jsonl.flush()
            done += 1
            preview = text if len(text) <= 120 else text[:120] + " ..."
            print(f"    done: {duration:.0f} s of audio, {calls} API call(s), {time.time() - t0:.0f} s\n"
                  f"    {preview}", flush=True)

    print(f"\nDone in {time.time() - start:.0f} s: {done} transcribed, {skipped} already done, "
          f"{len(failed)} failed.")
    print(f"Transcripts are in {args.output}")
    if failed:
        print("Run the same command again to retry the failed files.")


if __name__ == "__main__":
    main()