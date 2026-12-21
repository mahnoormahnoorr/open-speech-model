# ASR/Speech models on LUMI

**WORK IN PROGRESS!**

Example scripts for speech-to-text with open-source models on LUMI, for Finnish
and English. You can:

- **evaluate** ready models and **fine-tune** them on the FLEURS data, and
  compare them with word and character error rates (WER, CER)
- **transcribe your own recordings** with a ready or fine-tuned model

| Folder | What it does |
|---|---|
| [`whisper/`](whisper/README.md) | OpenAI Whisper on LUMI: evaluate, fine-tune, compare, transcribe your own audio |
| [`qwen/`](qwen/README.md) | Qwen3-ASR on LUMI: the same steps as Whisper |
| [`aitta/`](aitta/README.md) | Whisper through CSC's Aitta API, without a GPU of your own: a notebook on LUMI and a script for your own computer |

## Where to start

| You want to | Do this |
|---|---|
| Fine-tune and evaluate models (the main workflow) | [Set up](#set-up-once) → [Prepare the FLEURS data](#prepare-the-fleurs-data-once) → [`whisper/`](whisper/README.md) or [`qwen/`](qwen/README.md) from step 1 |
| Transcribe your own recordings on LUMI | [Set up](#set-up-once) → step 4 in [`whisper/`](whisper/README.md#4-transcribe-your-own-audio) or [`qwen/`](qwen/README.md#4-transcribe-your-own-audio). No data preparation needed |
| Transcribe your own recordings on your own computer | [`aitta/`](aitta/README.md), Part 2. Nothing here on LUMI is needed |
| Try Aitta with the FLEURS data | [Set up](#set-up-once) → [Prepare the FLEURS data](#prepare-the-fleurs-data-once) → [`aitta/`](aitta/README.md), Part 1 |

## How it works

- **Everything on LUMI runs as Slurm jobs** in the LUMI AI Factory container.
- **Submit every job from this folder** (the repository root), e.g.
  `sbatch whisper/evaluate.sh ...`. A job submitted from anywhere else stops
  with an error. Logs go to `logs/<job name>-<job id>.out`.
- **One set of extra Python packages for everything**: `venv/` in this folder,
  created once from the terminal (see *Set up*). It adds the few packages
  listed in `requirements.txt` on top of the container. Every job script uses it.
- **Everything the jobs produce goes to one folder** on `/scratch`:

```
/scratch/project_462001302/asr-data/
├── data/          prepared datasets, e.g. data/fleurs-fi
├── models/        fine-tuned models, e.g. models/whisper-small-fi-finetuned/final
├── results/       evaluations, e.g. results/fleurs-fi-test-whisper-small/
├── transcripts/   transcripts of your own audio, e.g. transcripts/whisper-large-v3-turbo/
└── hf-cache/      models and datasets downloaded from Hugging Face
```

The project number (`project_462001302`) is written in each job script: in the
`#SBATCH --account` line and in `WORK=...`.

## Set up (once)

**1. Get the repository** into your own folder in the project's `/scratch`:

```bash
mkdir -p /scratch/project_462001302/$USER
cd /scratch/project_462001302/$USER
git clone <repository URL> open-speech-model
cd open-speech-model
```

**2. Create the Python environment.** Run these in the repository folder, on
the login node. It takes a couple of minutes.

```bash
cd /scratch/project_462001302/$USER/open-speech-model    # the repository root
module load Local-LAIF lumi-aif-singularity-bindings
export SIF=/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t211-20260929_104918/lumi-multitorch-full-u24r72f21m50t211-20260929_104918.sif

# Open an interactive shell within the container
singularity shell "$SIF"    # now inside the container (prompt: Apptainer>)

# Create a venv that also sees all the container's packages (PyTorch for ROCm etc.)
Apptainer> python -m venv venv --system-site-packages
Apptainer> source venv/bin/activate
# The extra packages
(venv) Apptainer> pip install --no-cache-dir -r requirements.txt
# qwen-asr without its demo dependencies (gradio etc.; see requirements.txt)
(venv) Apptainer> pip install --no-cache-dir --no-deps qwen-asr==0.0.6
# Leave the container
(venv) Apptainer> exit
```

**How the jobs use it:** at the end of every job script you can see it:

```bash
export PYTHONPATH="$PWD/venv/lib/python3.12/site-packages:$PYTHONPATH"
export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK

srun singularity exec --env PYTHONPATH=$PYTHONPATH:\$PYTHONPATH ${SIF} bash -c "
python whisper/evaluate.py $*"
```

The jobs run the container's own Python and put the venv's packages first on
`PYTHONPATH`. So the packages installed here are used first, and everything
else (PyTorch for ROCm etc.) comes from the container. `$PWD` is the repository
root, because jobs are submitted from there. `$*` is replaced by the options you
give after the script name in `sbatch`, e.g. `--data fleurs-fi --quick`
(option values can't contain spaces).

`SIF` must be the same container as in the job scripts. If you change the
container in the scripts, create the venv again: delete the `venv/` folder and
repeat this step.

## Prepare the FLEURS data (once)

This is needed for evaluating and fine-tuning (steps 1–3 in `whisper/` and
`qwen/`) and for the Aitta notebook. To transcribe your own recordings, you
can skip it.

```bash
sbatch prepare_data.sh --language fi      # -> asr-data/data/fleurs-fi
sbatch prepare_data.sh --language en      # -> asr-data/data/fleurs-en
```

This downloads [FLEURS](https://huggingface.co/datasets/google/fleurs) (read
Wikipedia sentences with their correct transcripts, about 10 hours per
language) and saves it in the format the evaluation and fine-tuning scripts
read. It runs on a CPU node and takes a few minutes.

**Look at:** the end of the log shows how many recordings each split has
(about 2,700 train, 400 validation and 900 test for Finnish) and the data name
to use in the next steps.

**Your own data for fine-tuning:** recordings with correct transcripts can be
prepared in the same format; see the top of `prepare_data.py`.

## Continue in a model folder

The Whisper and Qwen folders have the same steps and the same scripts, so their
results have the same format and can be compared directly:

| Step | Script | What it does |
|---|---|---|
| 1. Evaluate a ready model | `evaluate.sh` | Scores one or more models on the FLEURS test set (WER, CER) |
| 2. Fine-tune | `finetune_1gpu.sh`, `finetune_8gpu.sh` | Fine-tunes on 1 GPU or a full node (8 GPUs) |
| 3. Compare | `evaluate.sh` | Scores the ready and the fine-tuned model side by side |
| 4. Transcribe your own audio | `transcribe.sh` | Transcribes your recordings; no correct transcripts needed, so no WER |

Each step can first be tried with `--quick` (a small part of the data, finishes
in minutes). Quick results never overwrite full ones: their names end in `-quick`.

The [`aitta/`](aitta/README.md) folder uses Whisper through CSC's Aitta API
instead, so no LUMI GPU is needed:

| Part | File | Where it runs | What it does |
|---|---|---|---|
| 1 | `aitta_asr.ipynb` | Jupyter on LUMI | Transcribes FLEURS test sentences and calculates the WER |
| 2 | `transcribe_locally.py` | Your own computer | Transcribes your own recordings |

## Following your jobs

```bash
squeue --me                              # your queued and running jobs
tail -f logs/<job-name>-<job-id>.out     # follow a log (Ctrl+C to stop)
scancel <job-id>                         # cancel a job
```

## How scoring works

WER (word error rate) and CER (character error rate) are computed with
[jiwer](https://github.com/jitsi/jiwer) after lowercasing and removing
punctuation from both the correct text and the transcript. CER matters for
Finnish, where one wrong letter in a long compound word makes the whole word
wrong in WER.

Developed with the help of Claude (Anthropic). Reviewed and tested by the authors.