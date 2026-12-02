# Use Whisper Large v3 model through the Aitta API

Transcribe speech with a Whisper model running on the
[**Aitta**](https://aitta.csc.fi) service, through its OpenAI-compatible API.
The model runs on Aitta's GPUs, so your own code needs no GPU: it only sends
the audio and receives the transcript.

This folder has two parts, which run in **two different places**:

| | Part 1: Notebook | Part 2: Python script |
|---|---|---|
| File | `aitta_whisper_fleur.ipynb` | `transcribe_locally.py` |
| What it does | Tests Aitta quickly with the course's FLEURS data, compares the transcripts with the correct texts and calculates the word error rate (WER) | Transcribes **your own** recordings |
| Where it runs | **In Jupyter on LUMI** | **On your own computer** |
| Audio | FLEURS test sentences, already prepared on LUMI | Your files in `my_audio/` |
| Setup | Nothing to install: LUMI's Jupyter app has everything | A Python virtual environment on your computer (step 2.1) |

Start with the notebook to see how Aitta works, then use the script for your own
recordings.

| File | What it does |
|---|---|
| `aitta_whisper_fleur.ipynb` | Part 1: the notebook |
| `transcribe_locally.py` | Part 2: transcribes your own audio files |
| `aitta_requirements.txt` | Part 2: the Python packages the script needs |
| `.env-example` | Part 2: template for your settings and access token |

## What you need

- **Active LUMI project.** add text
- **An access token.** The token is like a password: keep it to yourself. Link to resources...

---

# Part 1: Test Aitta in a notebook on LUMI

The notebook transcribes sentences from the FLEURS test set, which come with
correct transcripts, so you can see how the model's output differs from the
correct text and measure it with WER.

**The data:** the notebook uses the FLEURS data prepared on LUMI with
`sbatch prepare_data.sh --language fi` in the repository root (see the main
README). It is read from `/scratch/project_462001302/asr-data/data/fleurs-fi/`.

## 1.1 Start Jupyter on LUMI

1. Go to [www.lumi.csc.fi](https://www.lumi.csc.fi), log in and open the **Jupyter** app.
2. Fill in the form:

   | Field | Choose |
   |---|---|
   | Project | `project_462001302` |
   | Partition | `small` (no GPU needed) |
   | CPU cores and memory | 2 cores, 8 GB |
   | Time | e.g. 2 hours |
   | Working directory | this `aitta` folder |
   | Python | **lumi-multitorch** |

3. Click **Launch**, then **Connect to Jupyter**.

The **lumi-multitorch** environment already has every package the notebook
needs, so nothing has to be installed.

## 1.2 Run the notebook

Open `aitta_whisper_fleur.ipynb` and run the cells from the top. The notebook asks for
your access token when it connects to Aitta; the token is not shown or saved in
the notebook.

The notebook transcribes one recording first, then a few more, and shows each
model output next to the correct text before calculating the WER.

**When you're done, delete the session** on the *My Interactive Sessions* page.
It uses billing units for as long as it runs.

---

# Part 2: Transcribe your own recordings on your own computer

The script `transcribe_locally.py` is meant to be run **on your own computer**,
not on LUMI. The model still runs on Aitta, so a normal laptop is enough. The
recordings and transcripts stay in folders on your computer; only the audio is
sent to Aitta for transcription.

**You also need:**

- **Python 3.10 or newer** on your computer.
- To be checked: **ffmpeg**, a program for reading audio and video files (MP3,
  M4A, MP4 and more). Without it, only WAV, FLAC and OGG files can be read.
  - Ubuntu/Debian: `sudo apt install ffmpeg`
  - macOS: `brew install ffmpeg`
  - Windows: download from [ffmpeg.org](https://ffmpeg.org/download.html) and add it to your PATH

## 2.1 Create the Python environment (once)

Get the repository onto your computer (e.g. `git clone <repository URL>`), and
run these in its `aitta` folder. The virtual environment keeps the packages
separate from the rest of your computer.

Linux and macOS:

```bash
cd aitta
python3 -m venv aitta-venv
source aitta-venv/bin/activate
pip install -r aitta_requirements.txt
```

Windows (Command Prompt or PowerShell):

```bash
cd aitta
python -m venv aitta-venv
aitta-venv\Scripts\activate
pip install -r aitta_requirements.txt
```

The prompt now starts with `(aitta-venv)`. In a new terminal, activate the
environment again with the `source` (or `activate`) line before running the
script.

## 2.2 Add your access token to `.env` (once)

Rename `.env-example` to `.env`:

```bash
mv .env-example .env              # Windows: ren .env-example .env
```

Open `.env` and replace `<your token here>` with your token:

```
AITTA_API_KEY=abc123yourtoken
```

Write the token right after `=`, without quotes, `< >` or spaces. The other
lines are optional:

| Setting | What it does |
|---|---|
| `AITTA_API_KEY` | Your access token (required) |
| `AITTA_LANGUAGE` | The language of your recordings, e.g. `fi` or `en`. Empty: the model detects the language |
| `AITTA_MODEL` | The model on Aitta; normally keep `openai/whisper-large-v3` |
| `AITTA_BASE_URL` | Aitta's API address; normally keep as it is |

**Keep `.env` secret.** It is listed in the repository's `.gitignore`, so git
doesn't save it; never send it to anyone or put it online. If no token is found
in `.env`, the script asks for it when it starts.

## 2.3 Put your recordings in `my_audio/`

Copy your recordings to the folder `my_audio`:

```
aitta/
├── transcribe_locally.py
├── .env
└── my_audio/
    ├── interview1.mp3
    ├── meeting.m4a
    └── lectures/              subfolders are fine too
        └── lecture1.wav
```

- **Formats:** common audio and video formats work: WAV, MP3, M4A, FLAC, OGG,
  OPUS, AAC, WMA, MP4, MOV, MKV, WEBM. Other files in the folder are ignored.
- **Sample rate, channels and quality** don't matter: the script converts the
  audio to the format Whisper uses (16 kHz, mono) before sending it.
- **Length:** each recording is sent whole, as one API call. Recordings of a
  few minutes work well. For very long recordings, see *Options* below.
- **Damaged files:** if part of a file is damaged, the script skips that part
  and tells you so in its output.

Your recordings are not saved to git: the repository keeps only the empty
`my_audio` folder.

**Check that you may send your recordings to Aitta.** The audio is processed on
CSC's servers. For recordings with sensitive or personal data, check your
organization's rules first; Sensitive Data Desktop is meant for such data.

## 2.4 Run the script

With the environment active, in the `aitta` folder:

```bash
python transcribe_locally.py
```

This transcribes every recording in `my_audio/`. While it runs, it shows each
file, what it is doing and the beginning of each transcript:

```
[1/2] interview1
    reading audio ...
    sending the recording (84 s) ...
    done: 84 s of audio, 1 API call(s), 6 s
    Hei, tämä on haastattelu, jossa ...
```

**The first file may take a few minutes.** If the model isn't running on Aitta
at the moment, the first request starts it. In the Aitta web interface you can
see the model change from *offline* to *loading* and *online*.

Other examples:

```bash
python transcribe_locally.py --language fi                 # all recordings are in Finnish
python transcribe_locally.py --audio interview.mp3         # one file
python transcribe_locally.py --audio ~/recordings          # another folder
python transcribe_locally.py --output ~/transcripts        # save the transcripts elsewhere
```

## 2.5 Find the transcripts

The transcripts are saved in the folder `transcripts/` next to the script:

```
aitta/transcripts/
├── interview1.txt             the transcript of my_audio/interview1.mp3
├── meeting.txt
├── lectures/
│   └── lecture1.txt           subfolders are kept
└── transcripts.jsonl          all transcripts in one file
```

- **One `.txt` file per recording**, with the same name as the recording.
- **`transcripts.jsonl`** has one line per recording with its file name, length,
  model, language and transcript. It is handy for processing the transcripts
  further with your own code.

**Running the script again** skips recordings that already have a transcript,
so you can add new recordings to `my_audio/` and run it again, or simply rerun
it if it stopped or some files failed. To transcribe everything again, add
`--overwrite`.

## Options

| Option | What it does |
|---|---|
| `--audio` | A recording or a folder of them (default: `my_audio/`) |
| `--output` | Where the transcripts go (default: `transcripts/`) |
| `--language` | Language code, e.g. `fi` or `en` (default: `AITTA_LANGUAGE` in `.env`, or detected by the model) |
| `--overwrite` | Transcribe again recordings that already have a transcript |
| `--chunk_seconds` | Only for very long recordings: split them into pieces of this many seconds, e.g. `600` (10 minutes); each piece is one API call. Default `0`: send each recording whole |
| `--timeout` | Seconds to wait for one answer (default 600) |

Command-line options win over the settings in `.env`.

## Troubleshooting

| You see | What to do |
|---|---|
| `No access token in .../.env` | Check that the file is called exactly `.env`, is in the `aitta` folder, and has the line `AITTA_API_KEY=yourtoken` |
| `The access token was not accepted` | The token is wrong or has expired; get a new one from Aitta |
| `cannot read this format without ffmpeg` | Install ffmpeg (see Part 2, *You also need*) |
| `No audio files found` | Put recordings in `my_audio/`, or give their location with `--audio` |
| The first file takes minutes | The model is starting on Aitta; wait. Later files are faster |
| `FAILED` for some files | Run the same command again: only the failed files are retried |