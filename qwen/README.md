# Qwen3-ASR

Fine-tune and evaluate [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) models.
Prepare the data first (see the [main README](../README.md)), and submit all
jobs from the repository root. The steps and options are the same as for
[Whisper](../whisper/README.md).

## The models

| Model | Size | Use it for |
|---|---|---|
| `Qwen/Qwen3-ASR-1.7B` | 1.7 billion parameters | The default: the more accurate one |
| `Qwen/Qwen3-ASR-0.6B` | 0.6 billion parameters | Faster, and a quicker test |

The models are downloaded from Hugging Face the first time you use them, and
they run with the Qwen team's `qwen-asr` package (built on Transformers 4.57.6,
installed in the repository's environment).

## 1. Evaluate the ready model

```bash
sbatch qwen/evaluate.sh --data fleurs-fi --models Qwen/Qwen3-ASR-1.7B --quick   # 32 sentences
sbatch qwen/evaluate.sh --data fleurs-fi --models Qwen/Qwen3-ASR-1.7B
sbatch qwen/evaluate.sh --data fleurs-fi --models Qwen/Qwen3-ASR-0.6B Qwen/Qwen3-ASR-1.7B
```

**Look at:** the WER/CER table at the end of the log. The results folder
(`$WORK/results/<name>/`) has `summary.md`, `side_by_side.tsv` and
`transcripts.jsonl`, in the same format as Whisper's.

## 2. Fine-tune

```bash
sbatch qwen/finetune_1gpu.sh --data fleurs-fi --quick     # Qwen3-ASR-1.7B, 64 sentences, 30 steps
sbatch qwen/finetune_1gpu.sh --data fleurs-fi             # Qwen3-ASR-1.7B, 3 epochs
sbatch qwen/finetune_1gpu.sh --data fleurs-fi --model Qwen/Qwen3-ASR-0.6B
sbatch qwen/finetune_8gpu.sh --data fleurs-fi --batch_size 4 --grad_acc 2   # a full node
```
The model to fine-tune is `Qwen/Qwen3-ASR-1.7B` unless you give `--model`, also
with `--quick`.
For a faster run, use `--model Qwen/Qwen3-ASR-0.6B`.

The finetuned model is saved as `$WORK/models/<name>/final`, where the name is
`<model>-<language>-finetuned`, e.g. `qwen3-asr-1.7b-fi-finetuned` or `qwen3-asr-0.6b-fi-finetuned`
(`qwen3-asr-1.7b-fi-finetuned-quick` with `--quick`). Checkpoints are saved every
`--save_steps` steps next to it. `final` is the model after the last step.

With 8 GPUs, `--batch_size` is per GPU: the effective batch is
`batch_size x grad_acc x 8`. When you change the number of GPUs, adjust
`--grad_acc` to keep the effective batch the same.

**Look at:** `'loss'` (training) and `eval_loss` (validation), which should both
go down, and the last lines, which give your model's name.

Continue a stopped run with `--resume`. More options: see the top of `finetune.py`.



### The language tag

Qwen3-ASR expects every training transcript to start with a language tag:

```
language Finnish<asr_text>Hyönteiset olivat ensimmäisiä eläimiä.
```

The prepared data has plain transcripts (Whisper needs them that way).
`finetune.py` adds the tag from the data's `language` column, so you don't
need to do anything.

## 3. Compare the ready and fine-tuned model

```bash
sbatch qwen/evaluate.sh --data fleurs-fi --quick --models Qwen/Qwen3-ASR-1.7B qwen3-asr-1.7b-fi-finetuned
sbatch qwen/evaluate.sh --data fleurs-fi --models Qwen/Qwen3-ASR-1.7B qwen3-asr-1.7b-fi-finetuned
```

## 4. Transcribe your own audio

Steps 1–3 need recordings with correct transcripts, so that WER and CER can be
calculated. To transcribe recordings you don't have transcripts for, copy them
to a folder and run `transcribe.sh` with any model, a ready one or
your fine-tuned one:

```bash
mkdir -p /scratch/project_462001302/$USER/my_audio      # copy your recordings here
sbatch qwen/transcribe.sh --audio /scratch/project_462001302/$USER/my_audio/
sbatch qwen/transcribe.sh --audio /scratch/project_462001302/$USER/my_audio/ --model Qwen/Qwen3-ASR-0.6B
sbatch qwen/transcribe.sh --audio /scratch/project_462001302/$USER/my_audio/ --model qwen3-asr-1.7b-fi-finetuned --language fi
```

- **Audio:** a file or a folder (subfolders too), in any common audio or video
  format (WAV, MP3, M4A, FLAC, MP4, ...).
- **Length:** any. Recordings longer than 5 minutes are split into pieces of at
  most 5 minutes at quiet moments, and the text is joined automatically.
- **Model:** `Qwen/Qwen3-ASR-1.7B` unless you give `--model`. 
- **Language:** leave out `--language` to let the model detect it; the detected
  language is shown with each transcript.

**Look at:** the beginning of each transcript in the log. All transcripts are in
`asr-data/transcripts/<model>/`: one `.txt` file per recording, and
`transcripts.jsonl` with all of them. There is no WER here, so read the
transcripts and listen to parts of the recordings to judge them. Submitting the
same job again skips recordings that are already transcribed.

## Files

| File | What it does |
|---|---|
| `finetune.py` | Fine-tuning, based on the Qwen team's example; `finetune_1gpu.sh` / `finetune_8gpu.sh` run it |
| `evaluate.py` | Scores one or more models on prepared data; `evaluate.sh` runs it |
| `transcribe.py` | Transcribes audio files; `transcribe.sh` runs it |
