# Whisper

Fine-tune and evaluate [OpenAI Whisper](https://huggingface.co/openai/whisper-large-v3-turbo)
models. Prepare the data first (see the [main README](../README.md)), and submit
all jobs from the repository root.

## 1. Evaluate a ready model

```bash
sbatch whisper/evaluate.sh --data fleurs-fi --models openai/whisper-small --quick   # 32 sentences
sbatch whisper/evaluate.sh --data fleurs-fi --models openai/whisper-small openai/whisper-large-v3-turbo
```

Every model transcribes the same test sentences. With several models this is a
comparison.

**Look at:** the WER/CER table at the end of the log. The results folder
(`$WORK/results/<name>/`, printed in the log) contains:

- `summary.md`: WER, CER and speed per model
- `side_by_side.tsv`: one row per sentence with the correct text, each model's
  transcript and WER. Open it in Excel or LibreOffice and sort by WER.
- `transcripts.jsonl`: all transcripts

## 2. Fine-tune

```bash
sbatch whisper/finetune_1gpu.sh --data fleurs-fi --quick     # whisper-small, 64 sentences, 30 steps
sbatch whisper/finetune_1gpu.sh --data fleurs-fi             # whisper-large-v3-turbo, 5 epochs
sbatch whisper/finetune_1gpu.sh --data fleurs-fi --model openai/whisper-small
sbatch whisper/finetune_8gpu.sh --data fleurs-fi             # a full node
sbatch whisper/finetune_1gpu.sh --data fleurs-fi --model openai/whisper-large-v3 --quick --batch_size 8 #adjusted batch_size to fit into memory
```

The model is saved as `$WORK/models/<name>/final`, where the name is
`<model>-<language>-finetuned`, e.g. `whisper-small-fi-finetuned` (`whisper-small-fi-finetuned-quick` with
`--quick`). The checkpoint with the best validation WER becomes `final`.

With 8 GPUs, `--batch_size` is per GPU, so the effective batch is 8 times larger.
FLEURS is small (about 2,700 sentences), so keep it low there, e.g. `--batch_size 4`.

**Look at:** lines with `'loss'` (should go down) and `eval_wer` (validation WER,
should go down in a full run), and the last lines, which give your model's name.

Continue a stopped run with `--resume`. More options: see the top of `finetune.py`.

## 3. Compare the ready and fine-tuned model

```bash
sbatch whisper/evaluate.sh --data fleurs-fi --quick --models openai/whisper-small whisper-small-fi-finetuned
sbatch whisper/evaluate.sh --data fleurs-fi --models openai/whisper-small whisper-small-fi-finetuned
```

With `--quick`, `whisper-small-fi-finetuned` automatically means your quick model
`whisper-small-fi-finetuned-quick`, so the two commands are otherwise identical. Don't
expect a better WER after only 30 quick steps; the point is to see how it works.

## 4. Transcribe your own audio

Steps 1–3 need recordings with correct transcripts, so that WER and CER can be
calculated. To transcribe recordings you don't have transcripts for, copy them
to a folder and run `transcribe.sh` with any model, a ready one or
your fine-tuned one:

```bash
mkdir -p /scratch/project_462001302/$USER/my_audio      # copy your recordings here
sbatch whisper/transcribe.sh --audio /scratch/project_462001302/$USER/my_audio/
sbatch whisper/transcribe.sh --audio /scratch/project_462001302/$USER/my_audio/ --model whisper-small --language fi
```

- **Audio:** a file or a folder (subfolders too), in any common audio or video
  format (WAV, MP3, M4A, FLAC, MP4, ...).
- **Length:** any. Whisper listens to 30 seconds at a time, so longer
  recordings are transcribed 30 seconds at a time and the text is joined
  automatically.
- **Model:** `openai/whisper-large-v3-turbo` unless you give `--model`.
- **Language:** leave out `--language` to let the model detect it.

**Look at:** the beginning of each transcript in the log. All transcripts are in
`asr-data/transcripts/<model>/`: one `.txt` file per recording, and
`transcripts.jsonl` with all of them. There is no WER here, so read the
transcripts and listen to parts of the recordings to judge them. Submitting the
same job again skips recordings that are already transcribed.

## Files

| File | What it does |
|---|---|
| `finetune.py` | Fine-tuning; `finetune_1gpu.sh` / `finetune_8gpu.sh` run it |
| `evaluate.py` | Scores one or more models on prepared data; `evaluate.sh` runs it |
| `transcribe.py` | Transcribes audio files; `transcribe.sh` runs it |