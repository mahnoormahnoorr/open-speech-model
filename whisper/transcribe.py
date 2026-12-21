"""
Transcribe your own recordings with a Whisper model. No correct transcripts are
needed, so no WER or CER is calculated: read the transcripts to judge them.

    python whisper/transcribe.py --audio /scratch/<project>/$USER/my_audio/
    python whisper/transcribe.py --audio interview.mp3 --model whisper-small-fi-finetuned --language fi

--audio:    a recording or a folder of them (WAV, MP3, M4A, FLAC, OGG, MP4, ...).
            Any length: Whisper hears 30 seconds at a time, so longer recordings
            are cut into overlapping 30-second windows, and the texts of the
            windows are joined automatically.
--model:    a Hugging Face id (default: openai/whisper-large-v3-turbo) or the
            name of your fine-tuned model, e.g. whisper-small-fi-finetuned.
--language: e.g. fi or en. Leave it out to let the model detect the language.

Output: $WORK/transcripts/<model>/ with one .txt file per recording and
transcripts.jsonl with all of them. Recordings that already have a transcript
are skipped, so a stopped job can simply be submitted again.
"""
import argparse
import json
import os
import shutil
import subprocess
import time

import numpy as np
import torch
import transformers
from transformers import pipeline

transformers.logging.set_verbosity_error()   # hide library warnings that don't concern the user

WORK = os.environ.get("WORK", "/scratch/project_462001302/asr-data")
SAMPLE_RATE = 16000
AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".webm",
                    ".mp4", ".mkv", ".mov", ".aac", ".wma"}


def find_audio_files(path):
    """A single file, or all audio files in a folder (and its subfolders)."""
    if os.path.isfile(path):
        return [path]
    files = []
    for root, _, names in os.walk(path):
        files += [os.path.join(root, n) for n in names if os.path.splitext(n)[1].lower() in AUDIO_EXTENSIONS]
    return sorted(files)


def read_audio(path):
    """Any audio/video file -> 16 kHz mono float32. ffmpeg skips damaged parts of a file."""
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-err_detect", "ignore_err", "-i", path,
               "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"]
        result = subprocess.run(cmd, capture_output=True)
        audio = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32) / 32768
        if len(audio) == 0:
            raise RuntimeError("ffmpeg could not read the file: " + result.stderr.decode(errors="replace")[-300:])
        return audio
    import librosa
    return librosa.load(path, sr=SAMPLE_RATE, mono=True)[0]


def find_model(model):
    """Your fine-tuned model ($WORK/models/<name>/final) or a Hugging Face id."""
    path = os.path.join(WORK, "models", model, "final")
    if os.path.isdir(path):
        return path
    if "/" not in model:   # Hugging Face ids always look like organization/model
        models_dir = os.path.join(WORK, "models")
        mine = sorted(d for d in os.listdir(models_dir)
                      if os.path.isdir(os.path.join(models_dir, d, "final"))) if os.path.isdir(models_dir) else []
        raise SystemExit(f"Model '{model}' not found: there is no {path}\n"
                         f"Your fine-tuned models: {', '.join(mine) or 'none yet'}\n"
                         f"(A quick fine-tuning run saves its model with '-quick' at the end of the name.)\n"
                         f"For a ready model, give its Hugging Face id, e.g. "
                         + "openai/whisper-small")
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--audio", required=True, help="A recording or a folder of them")
    p.add_argument("--model", default="openai/whisper-large-v3-turbo")
    p.add_argument("--language", default=None, help="e.g. fi or en (default: detected by the model)")
    p.add_argument("--output", default=None, help="Default: $WORK/transcripts/<model>")
    p.add_argument("--overwrite", action="store_true", help="Transcribe again recordings that already have a transcript")
    args = p.parse_args()

    files = find_audio_files(args.audio)
    if not files:
        raise SystemExit(f"No audio files found in {args.audio}")
    model_path = find_model(args.model)
    label = args.model.rstrip("/").split("/")[-1].lower()
    out_dir = args.output or os.path.join(WORK, "transcripts", label)
    os.makedirs(out_dir, exist_ok=True)

    print(f"Model    : {model_path}")
    print(f"Language : {args.language or 'detected by the model'}")
    print(f"Audio    : {len(files)} file(s) from {args.audio}")
    print(f"Output   : {out_dir}\n", flush=True)

    gpu = torch.cuda.is_available()
    asr = pipeline("automatic-speech-recognition", model=model_path, device=0 if gpu else -1,
                   dtype=torch.bfloat16 if gpu else torch.float32)
    generate_kwargs = {"task": "transcribe", "max_new_tokens": 225}   # max_new_tokens: per 30-s window
    if args.language:
        generate_kwargs["language"] = args.language

    base = args.audio if os.path.isdir(args.audio) else os.path.dirname(os.path.abspath(args.audio))
    done = skipped = failed = 0
    start = time.time()
    with open(os.path.join(out_dir, "transcripts.jsonl"), "a", encoding="utf-8") as jsonl:
        for k, path in enumerate(files, 1):
            name = os.path.splitext(os.path.relpath(os.path.abspath(path), os.path.abspath(base)))[0]
            txt_path = os.path.join(out_dir, name + ".txt")
            if os.path.exists(txt_path) and not args.overwrite:
                skipped += 1
                continue
            try:
                t0 = time.time()
                audio = read_audio(path)
                # chunk_length_s=30: the recording is cut into 30-second windows that
                # overlap by a few seconds, and the texts are joined at the overlaps.
                # Works for any length, and for fine-tuned models, which are trained
                # without timestamps. (Short recordings are one window.)
                text = asr({"raw": audio, "sampling_rate": SAMPLE_RATE}, chunk_length_s=30,
                           batch_size=8, generate_kwargs=generate_kwargs)["text"].strip()
            except Exception as e:
                failed += 1
                print(f"[{k}/{len(files)}] FAILED {name}: {type(e).__name__}: {e}", flush=True)
                continue
            duration = len(audio) / SAMPLE_RATE
            os.makedirs(os.path.dirname(txt_path), exist_ok=True)
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(text + "\n")
            jsonl.write(json.dumps({"file": path, "duration_s": round(duration, 1), "model": args.model,
                                    "language": args.language, "transcript": text}, ensure_ascii=False) + "\n")
            jsonl.flush()
            done += 1
            preview = text if len(text) <= 200 else text[:200] + " ..."
            print(f"[{k}/{len(files)}] {name} ({duration:.0f} s of audio, {time.time() - t0:.0f} s)\n    {preview}",
                  flush=True)

    print(f"\nDone in {time.time() - start:.0f} s: {done} transcribed, {skipped} already done, {failed} failed.")
    print(f"Transcripts: {out_dir}")
    if failed:
        print("Submit the same job again to retry the failed files.")


if __name__ == "__main__":
    main()