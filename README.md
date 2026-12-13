<p align="center">
  <img src="web/public/favicon.svg" alt="TunCall logo" width="180">
</p>

<h1 align="center">TunCall: Speech and Language AI for Tunisian Darija</h1>

<p align="center">
  TunCall turns Tunisian Darija phone calls into structured, searchable data:<br>
  who said what, what they wanted, how they felt and how the call ended.
</p>

<p align="center">
  <a href="https://github.com/marzoukimouaid/tuncall/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/marzoukimouaid/tuncall/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="React 19" src="https://img.shields.io/badge/react-19-61DAFB?logo=react&logoColor=black">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green"></a>
</p>

Tunisian Darija mixes Arabic with French and English inside the same sentence ("نحب نبدّل الforfait متاعي"), has no standard spelling, and has very little labelled speech data. General speech models do badly on it: OpenAI's Whisper large-v3-turbo scores a 143.7% word error rate on Tunisian speech, mostly because it gets stuck repeating itself.

TunCall takes a customer-support call as audio and returns a typed record of it. It splits the call by speaker and transcribes each turn with **MouaidASR**, a Whisper model I fine-tuned with LoRA on 128 hours of public Tunisian speech. It then tags every turn with intent, entities and sentiment, guesses which speaker is the agent and which is the customer, and writes a summary card with the call's outcome. Calls are uploaded through a FastAPI service, queued in PostgreSQL, processed by one GPU worker and browsed in a React dashboard.

The whole stack runs on a laptop with an 8 GB GPU and starts with `docker compose up`. Every number in this README is written by a committed script from a pinned config and a hashed, frozen test set.

## Highlights

| What | Result |
|---|---|
| MouaidASR, general Darija | **26.6% WER**, against 37.2% for FarukSTT (the strongest public Darija model, 28% fewer word errors) and 143.7% for base Whisper large-v3-turbo |
| MouaidASR, task-oriented requests | **31.1% WER**, against 38.3% for FarukSTT |
| MouaidASR, simulated phone line | **35.2% WER**, against 40.8% for FarukSTT |
| Decoder loops | **1** of 1,013 test clips, down from 61 for the base model |
| Speaker diarization, two speakers | **10.7% DER** on clean audio, 20.3% on a phone line |
| Speaker-attributed transcription (cpWER) | **34.8%** against 37.5% for FarukSTT on clean audio, **62.5%** against 83.6% on a phone line |
| Intent classification | **85.4% accuracy**, 62.5% macro-F1 (Qwen3 4B with LoRA) |
| Named entities | **67.3% F1** (Qwen3 4B with LoRA) |
| Sentiment | **97.4% macro-F1** (fine-tuned MARBERTv2) |
| Agent and customer roles | **100%** per speaker, also with the call's lines shuffled |
| Call outcome from the summary | **78.6% accuracy** and 0.666 macro-F1, against 70.0% and 0.275 for the same model without fine-tuning |
| Serving speed | **8.5 s of processing per minute of audio** on one laptop GPU, about 7x faster than real time (9.8 s on phone audio) |
| Serving cost | **$0.02 per hour of audio** at a $0.14/h cloud GPU price |

Speech scores come with 95% bootstrap confidence intervals in the [full results](#full-results). If anything, the FarukSTT comparison favours FarukSTT: 3.5% of the general test sentences with four or more words appear word for word in its training data, while every test sentence was removed from mine.

## How it works

```mermaid
flowchart LR
    A[Call audio] --> B[React dashboard]
    B --> C[FastAPI]
    C --> D[(PostgreSQL<br>calls table and job queue)]
    D --> E[GPU worker]
    E --> F[ffmpeg<br>16 kHz mono]
    F --> G[pyannote<br>who spoke when]
    G --> H[MouaidASR<br>what was said]
    H --> I[TunCall NLP<br>intent, entities,<br>sentiment, roles]
    I --> J[TunCall Summary<br>card and outcome]
    J --> K[CallRecord]
    K --> D
```

The worker claims a call with `SELECT … FOR UPDATE SKIP LOCKED`, runs the stages in order and stores the result as a `CallRecord`: a typed Pydantic object that carries every segment, its labels, the exact model version behind each field, and per-stage timings. The same record flows through every stage, so any output can be traced back to the model revision, adapter hash and config that produced it.

| Model | What it is |
|---|---|
| [MouaidASR](https://huggingface.co/mouaidMrz/mouaid-asr) | Whisper large-v3-turbo with a rank-32 LoRA adapter (about 28M trained parameters, 3.5% of the model). In the result tables it is `turbo-lora-r32`. |
| [TunCall NLP](https://huggingface.co/mouaidMrz/tuncall-nlp) | One model per task: Qwen3 4B adapters (4-bit QLoRA) for intent and entities, fine-tuned MARBERTv2 for sentiment and speaker role |
| [TunCall Summary](https://huggingface.co/mouaidMrz/tuncall-summary) | A Qwen3 4B adapter that writes an English card per call: reason, actions, outcome (resolved, unresolved or escalated) and follow-up |

The three models are public on the Hugging Face Hub under CC BY-NC 4.0 (linked in the table). A text dataset (synthetic support calls, reference summaries, the transliteration lexicon) follows once it has its card.

## What I built

### Data

- A training mix of 96,939 clips (128 hours) from four public sources: LinTO Tunisian audio, TEDxTN talks, the Tunisian part of Meta's Omnilingual ASR corpus and SLURP-TN requests. Each source has its own adapter, read at a pinned Hugging Face revision.
- One transcription convention for everything: Arabic script, French and English words included. A hand-reviewed 2,559-word Latin-to-Arabic lexicon applies it the same way to training and test text.
- A leak and duplicate check across every source and split. It removed 49 training clips whose sentences were in a test or validation set, found a dataset listed as independent that was an exact copy of a LinTO subset (5,377 clips), and found 971 sentiment training comments copied word for word into the public test set.

### Speech recognition

- Zero-shot benchmark of Whisper small, medium, large-v3, large-v3-turbo and FarukSTT on three frozen test sets before any training.
- LoRA fine-tuning of Whisper large-v3-turbo on the attention and feed-forward layers of encoder and decoder: bf16, gradient checkpointing, effective batch 32, 3 epochs (9,033 steps) on one 8 GB laptop GPU.
- Every clip is decoded once into a memory-mapped int16 cache (about 15 GB), so each epoch is truly shuffled and a stopped run resumes exactly where it was.
- Checkpoints are picked by beam-search WER on a development set, using the benchmark's own decoding.
- A deterministic landline simulation (8 kHz, 300 to 3,400 Hz band, G.711 A-law) for a phone-quality test set.
- A looping count: zero-shot Whisper got stuck repeating on about 6% of clips, which carried more than half its errors and explains WER above 100%. Fine-tuning brought loops from 61 to 1.

### Diarization and the pipeline

- pyannote `speaker-diarization-community-1`, then each speaker turn transcribed on its own, so each piece of text belongs to one speaker.
- No public Tunisian call audio exists, so I built a benchmark of simulated two-speaker conversations stitched from held-out TEDxTN talks with pauses and overlaps: 36 frozen test and 34 dev conversations, clean and phone-line. The audio is rebuilt byte for byte from a hashed manifest.
- DER, my own cpWER implementation (it handles a wrong speaker count), plain WER and CER, and an oracle row on the true turns that separates recognition errors from diarization errors.

### Language understanding and summaries

- Four tasks: intent (21 labels), entities (33 types), sentiment and speaker role.
- Fine-tuned Arabic encoders (MARBERTv2, CAMeLBERT-DA) compared head to head with Qwen3 4B Instruct in 4-bit QLoRA, one adapter per task hot-swapped on one loaded base. Quality, latency, parameter count and cost are reported side by side.
- The shipping rule was fixed before seeing test results: best validation score per task, or the faster model when within one point. Qwen won intent and entities, MARBERTv2 won sentiment and roles.
- 200 synthetic Darija support calls (telecom, bank, e-commerce) written by a large language model with every line labelled agent or customer, so role labels are right by construction.
- Everything is scored on gold text and on MouaidASR's transcripts of the same audio, which measures what speech errors cost downstream: entity F1 drops from 67.3% to 40.6% while intent barely moves.
- Summaries are scored on their outcome label against 200 frozen reference cards. An LLM judge for faithfulness and coverage is used only after it agrees with an independent rating pass on at least 80% of 30 validation cards.

### Serving

- FastAPI endpoints for upload, list, get, delete, audio streaming, analytics, health and config. A test makes sure the API process never imports PyTorch.
- PostgreSQL is both the database and the job queue: leases with crash recovery, at most two attempts, and an attempt number that fences off a stale worker. Plain SQL with psycopg 3, numbered migrations, records stored as JSONB.
- One GPU worker holds pyannote, MouaidASR, two MARBERTv2 encoders and the 4-bit Qwen base with three adapters in 8 GB of VRAM.
- An optional base-Whisper pass for comparison without a second model in memory: the worker keeps a CPU copy of only the weights the LoRA changed, swaps them in, and restores the fine-tuned weights exactly afterwards.
- A read-only public mode enforced in the API (403 on writes), so it does not depend on hidden buttons.
- A multi-stage Dockerfile and Docker Compose (Postgres, API, CUDA worker). CI builds the images and pushes them to the GitHub Container Registry.
- Load-tested through the API at 1, 4 and 16 simultaneous uploads.

### Dashboard

- A landing page with a demo player on a sample call. A unit test checks its numbers against this README.
- A transcript player: a waveform decoded in the browser and coloured by speaker, used as the seek bar, with right-to-left Arabic turns whose words light up as they are spoken, and intent, entity and sentiment tags under each turn.
- A compare view of base Whisper and MouaidASR on the same call, with word differences marked after the scorer's normalization.
- A call list with search (including normalized Arabic), filters and sorting kept in the URL, plus CSV and JSON export.
- An analytics tab with intent, sentiment and outcome breakdowns per speaker role.
- Dark and light themes, and sentiment shown as a shape as well as a colour. Each turn is a single tab stop, and screen readers hear play, pause and the seek position.

### Evaluation and MLOps

- Frozen test sets verified by the SHA-256 of every file. Evaluation refuses to run on any mismatch.
- 95% bootstrap confidence intervals on every score (1,000 resamples) and paired bootstrap for differences between models.
- Benchmark scripts rewrite the result tables in this README between markers.
- MLflow on DagsHub through my own non-blocking tracker: writes go through a background thread, and a disk buffer replays them after network failures. Every run is tagged with git commit, config, dataset revision and machine.
- YAML configs with inheritance, validated by strict Pydantic models (unknown keys are errors).
- Training, benchmarks and data generation all resume after a crash or a dropped cloud session, and the same code runs on the laptop and on Colab.
- CI on every pull request: lockfile check, Ruff, Pyright, pytest (with a Postgres service and a CPU smoke test that trains, evaluates, checkpoints and resumes a tiny Whisper), the dashboard tests and build, and the API image build.
- Every design choice is logged with its date, its reason and the alternatives I rejected.

## Tech stack

| Area | Tools |
|---|---|
| Language and tooling | Python 3.12, uv, TypeScript |
| Deep learning | PyTorch, Hugging Face Transformers, PEFT (LoRA, QLoRA), Accelerate, bitsandbytes |
| Speech | Whisper, pyannote.audio, pyannote.metrics, soxr, torchaudio, ffmpeg |
| NLP | Qwen3 4B Instruct, MARBERTv2, CAMeLBERT-DA; a large language model for synthetic data and reference summaries |
| Evaluation | jiwer, a custom Arabic normalizer, bootstrap confidence intervals, DER, cpWER, macro-F1 |
| Data and tracking | Hugging Face Hub, PyArrow, NumPy, MLflow on DagsHub, Pydantic v2 |
| Backend | FastAPI, Uvicorn, PostgreSQL, psycopg 3 |
| Frontend | React 19, Vite, Tailwind CSS 4, Vitest, Web Audio API |
| Infrastructure | Docker, Docker Compose, NVIDIA Container Toolkit, GitHub Actions, GitHub Container Registry |
| Compute | Laptop RTX 4070 (8 GB), Google Colab and Kaggle as overflow |

## Working within the limits

| Constraint | What I did |
|---|---|
| 8 GB of GPU memory | LoRA instead of a full fine-tune, turbo instead of large-v3, a 4-bit Qwen base shared by all its adapters, and batch sizes tuned so every serving model fits in one worker |
| 0.68 Mbps home upload | Heavy downloads and dataset processing run in the cloud; only small artifacts (metrics, configs, adapters under 50 MB) leave the laptop; GitHub Actions builds the Docker images |
| Free cloud sessions that die | Every long job checkpoints and resumes, and results are cached per model and test set |
| No call-center audio | Simulated conversations from real speech for diarization, synthetic transcripts for roles and summaries, and each result says what it was measured on |

## Getting started

You need [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync --extra cpu
uv run pre-commit install
uv run pytest
```

The dashboard:

```bash
cd web && npm ci && npm test && npm run build
```

The full stack (PostgreSQL, API and GPU worker) needs an NVIDIA GPU with the NVIDIA Container Toolkit, the fine-tuned weights in `./checkpoints` and a `.env` with `HF_TOKEN` and `HF_HOME` (see `.env.example`). It starts read-only; set `SERVE_CONFIG=configs/phase6/serve.yaml` in `.env` to allow uploads.

```bash
docker compose up
```

The dashboard is then at http://127.0.0.1:8080. The worker reads the fine-tuned weights from `./checkpoints`. Download them from the three Hub repos above into the paths that `configs/phase5/pipeline.yaml` and `configs/phase6/pipeline.yaml` expect.

## Limitations

- The pipeline is evaluated on simulated conversations built from TEDx talks, so real calls will score worse.
- On the simulated phone line, MouaidASR has lower WER than FarukSTT but slightly higher CER (15.7% against 14.5%). Training with telephone-band augmentation is the planned fix.
- Intent labels come from a voice-assistant dataset (SLURP-TN), not from call-center intents.
- Role detection reaches 100% on synthetic calls, which are easier than real ones.
- Summaries are scored on correct transcripts only, so the effect of speech errors on them is not measured.
- Word highlighting in the player uses estimated word times: each turn's time is shared out by word length.
- One GPU worker processes one call at a time, so throughput tops out around 170 to 190 calls per hour.

## Roadmap

| Phase | Status |
|---|---|
| 0. Foundations: repository, tooling, CI, tracking | Done |
| 1. Zero-shot benchmarks and frozen test sets | Done |
| 2. Training data, lexicon and deduplication | Done |
| 3. ASR fine-tuning (MouaidASR) | Done |
| 4. Diarization and end-to-end pipeline | Done |
| 5. Intent, entities, sentiment and roles | Done |
| 6. API, job queue, Docker, dashboard, load test | Done |
| 7. Summaries, transcript player, comparison and analytics screens | Done |
| 8. Hardening and public release of the models and dataset on Hugging Face, demo videos, monitoring | Planned |
| 9. Stretch goal: a real-time Darija voice agent | Planned |

## Full results

The tables below are written by the benchmark scripts; nobody edits them by hand. `turbo-lora-r32` is MouaidASR. The general and domain test sets are frozen, and the domain set is the SLURP-TN test split. The telephone set is the general set passed through the landline simulation. Codes such as D-26 in the notes are internal decision IDs.

### Zero-shot baselines

<!-- baselines:start -->
| Model | test-general WER / CER % | test-domain WER / CER % | telephone WER / CER % |
|---|---|---|---|
| farukstt | 37.2 / 13.2 | 38.3 / 11.0 | 40.8 / 14.5 |
| whisper-large-v3 | 92.5 / 55.4 | 73.2 / 34.9 | 110.1 / 81.5 |
| whisper-large-v3-turbo | 143.7 / 112.0 | 92.9 / 55.3 | 202.6 / 166.2 |
| whisper-medium | 149.8 / 122.1 | 84.7 / 45.4 | 189.1 / 158.5 |
| whisper-small | 153.9 / 110.7 | 107.1 / 67.0 | 202.5 / 161.0 |

**test-general** (1013 utterances, `configs/data/test-general.yaml`)

| Model | WER % [95% CI] | CER % [95% CI] | ΔWER vs farukstt [95% CI] | Raw WER % | Looping |
|---|---|---|---|---|---|
| farukstt | 37.2 [35.1, 39.7] | 13.2 [11.7, 15.5] | — | 40.9 | 1 |
| whisper-large-v3 | 92.5 [79.2, 104.9] | 55.4 [44.1, 66.4] | +55.3 [+41.7, +68.5] | 94.3 | 21 |
| whisper-large-v3-turbo | 143.7 [124.4, 165.1] | 112.0 [92.5, 132.5] | +106.5 [+86.6, +127.9] | 147.4 | 61 |
| whisper-medium | 149.8 [129.8, 170.5] | 122.1 [101.7, 142.2] | +112.6 [+92.8, +133.8] | 153.5 | 62 |
| whisper-small | 153.9 [133.7, 174.0] | 110.7 [91.2, 129.5] | +116.7 [+96.3, +137.1] | 156.9 | 60 |

**test-domain** (893 utterances, `configs/data/test-domain.yaml`)

| Model | WER % [95% CI] | CER % [95% CI] | ΔWER vs farukstt [95% CI] | Raw WER % | Looping |
|---|---|---|---|---|---|
| farukstt | 38.3 [36.5, 40.0] | 11.0 [10.4, 11.6] | — | 47.4 | 0 |
| whisper-large-v3 | 73.2 [65.9, 83.8] | 34.9 [27.2, 45.2] | +34.9 [+27.7, +46.1] | 80.3 | 2 |
| whisper-medium | 84.7 [73.6, 98.3] | 45.4 [33.7, 59.6] | +46.4 [+35.3, +59.6] | 91.1 | 5 |
| whisper-large-v3-turbo | 92.9 [77.7, 109.6] | 55.3 [38.6, 73.5] | +54.6 [+39.9, +71.4] | 99.5 | 9 |
| whisper-small | 107.1 [89.2, 127.2] | 67.0 [48.6, 87.5] | +68.9 [+51.2, +89.4] | 111.6 | 10 |

**telephone** (1013 utterances, `configs/data/test-general.yaml`, telephone channel D-25a)

| Model | WER % [95% CI] | CER % [95% CI] | ΔWER vs farukstt [95% CI] | Raw WER % | Looping |
|---|---|---|---|---|---|
| farukstt | 40.8 [39.1, 42.3] | 14.5 [13.6, 15.4] | — | 45.2 | 0 |
| whisper-large-v3 | 110.1 [95.7, 125.5] | 81.5 [65.4, 97.9] | +69.4 [+55.0, +84.7] | 113.0 | 34 |
| whisper-medium | 189.1 [165.1, 213.7] | 158.5 [136.0, 181.4] | +148.3 [+124.9, +172.5] | 194.5 | 90 |
| whisper-small | 202.5 [179.8, 227.5] | 161.0 [140.2, 183.5] | +161.8 [+138.5, +187.0] | 204.5 | 94 |
| whisper-large-v3-turbo | 202.6 [176.1, 230.3] | 166.2 [140.7, 193.8] | +161.8 [+135.7, +189.2] | 205.4 | 102 |

Latin-script words in references and hypotheses are transliterated with the D-10a lexicon (sha256 `1c28026495c017abbaebcf83a366f866ff2f4854bb58ed42470f1eb74251ba52`) before scoring (D-16c). WER/CER after Arabic normalization (D-10), 95% bootstrap CIs over utterances (1000 resamples), ΔWER is a paired bootstrap (D-73). Raw WER is on unnormalized text. Beam 5, Arabic forced, no temperature fallback (D-26). Looping = utterances where the decoder got stuck repeating (hypothesis over 20 words, under 30% of them distinct; D-15d). They stay in every score: WER above 100% comes from the extra words they add.
Reproduce: `uv run python scripts/benchmark_asr.py --config configs/phase1/baselines.yaml`
<!-- baselines:end -->

<!-- farukstt-overlap:start -->
3.5% of test-general utterances with ≥ 4 words (28/790 eligible, 1013 total) appear verbatim in FarukSTT's training data; 0.0% of test-domain utterances with ≥ 4 words (0/678 eligible, 893 total) appear verbatim in FarukSTT's training data; 0.0% of conversations-test utterances with ≥ 4 words (0/723 eligible, 785 total) appear verbatim in FarukSTT's training data (`FARUKxAUTO/tunisian-asr-cleaned` train split, D-12b, lexicon applied to both sides; `scripts/farukstt_overlap.py`).
<!-- farukstt-overlap:end -->

### Fine-tuned speech recognition

MouaidASR next to its base model and FarukSTT, on the same test sets and scoring as the baselines.

<!-- phase3:start -->
| Model | test-general WER / CER % | test-domain WER / CER % | telephone WER / CER % |
|---|---|---|---|
| turbo-lora-r32 | 26.6 / 10.3 | 31.1 / 8.9 | 35.2 / 15.7 |
| farukstt | 37.2 / 13.2 | 38.3 / 11.0 | 40.8 / 14.5 |
| whisper-large-v3-turbo | 143.7 / 112.0 | 92.9 / 55.3 | 202.6 / 166.2 |

**test-general** (1013 utterances, `configs/data/test-general.yaml`)

| Model | WER % [95% CI] | CER % [95% CI] | ΔWER vs farukstt [95% CI] | Raw WER % | Looping |
|---|---|---|---|---|---|
| turbo-lora-r32 | 26.6 [24.8, 28.5] | 10.3 [8.9, 12.3] | -10.6 [-13.1, -8.5] | 38.1 | 1 |
| farukstt | 37.2 [35.1, 39.7] | 13.2 [11.7, 15.5] | — | 40.9 | 1 |
| whisper-large-v3-turbo | 143.7 [124.4, 165.1] | 112.0 [92.5, 132.5] | +106.5 [+86.6, +127.9] | 147.4 | 61 |

**test-domain** (893 utterances, `configs/data/test-domain.yaml`)

| Model | WER % [95% CI] | CER % [95% CI] | ΔWER vs farukstt [95% CI] | Raw WER % | Looping |
|---|---|---|---|---|---|
| turbo-lora-r32 | 31.1 [29.4, 32.7] | 8.9 [8.3, 9.5] | -7.1 [-8.7, -5.7] | 32.7 | 0 |
| farukstt | 38.3 [36.5, 40.0] | 11.0 [10.4, 11.6] | — | 47.4 | 0 |
| whisper-large-v3-turbo | 92.9 [77.7, 109.6] | 55.3 [38.6, 73.5] | +54.6 [+39.9, +71.4] | 99.5 | 9 |

**telephone** (1013 utterances, `configs/data/test-general.yaml`, telephone channel D-25a)

| Model | WER % [95% CI] | CER % [95% CI] | ΔWER vs farukstt [95% CI] | Raw WER % | Looping |
|---|---|---|---|---|---|
| turbo-lora-r32 | 35.2 [31.9, 39.1] | 15.7 [12.2, 20.0] | -5.6 [-8.8, -1.9] | 45.9 | 3 |
| farukstt | 40.8 [39.1, 42.3] | 14.5 [13.6, 15.4] | — | 45.2 | 0 |
| whisper-large-v3-turbo | 202.6 [176.1, 230.3] | 166.2 [140.7, 193.8] | +161.8 [+135.7, +189.2] | 205.4 | 102 |

Latin-script words in references and hypotheses are transliterated with the D-10a lexicon (sha256 `1c28026495c017abbaebcf83a366f866ff2f4854bb58ed42470f1eb74251ba52`) before scoring (D-16c). WER/CER after Arabic normalization (D-10), 95% bootstrap CIs over utterances (1000 resamples), ΔWER is a paired bootstrap (D-73). Raw WER is on unnormalized text. Beam 5, Arabic forced, no temperature fallback (D-26). Looping = utterances where the decoder got stuck repeating (hypothesis over 20 words, under 30% of them distinct; D-15d). They stay in every score: WER above 100% comes from the extra words they add.
Reproduce: `uv run python scripts/benchmark_asr.py --config configs/phase3/benchmark.yaml`
<!-- phase3:end -->

### Diarized pipeline

Audio in, transcript split by speaker out: pyannote diarization, then each turn transcribed. Scored on simulated two-speaker conversations built from held-out TEDxTN talks, so expect real calls to score worse.

<!-- phase4:start -->
**clean** (36 simulated conversations, 1.2916 h, `configs/data/conversations-test.yaml`)

| System | Speakers | DER % [95% CI] | cpWER % [95% CI] | WER % [95% CI] | CER % [95% CI] |
|---|---|---|---|---|---|
| turbo-lora-r32 | known | 10.7 [9.1, 12.5] | 34.8 [29.4, 41.4] | 30.9 [26.4, 36.9] | 16.7 [13.2, 20.9] |
| farukstt | known | 10.7 [9.1, 12.5] | 37.5 [29.3, 47.6] | 33.6 [26.1, 43.2] | 17.2 [13.0, 22.5] |
| whisper-large-v3-turbo | known | 10.7 [9.1, 12.5] | 204.9 [179.5, 231.4] | 203.4 [177.5, 230.8] | 157.0 [134.1, 180.8] |
| oracle (turbo-lora-r32) | true turns | — | 26.5 [23.6, 29.8] | 26.5 [23.6, 29.8] | 12.8 [10.9, 15.1] |
| turbo-lora-r32 | estimated | 11.3 [9.3, 13.9] | 35.9 [29.8, 43.3] | 30.9 [26.4, 36.9] | 16.7 [13.2, 20.9] |
| farukstt | estimated | 11.3 [9.3, 13.9] | 41.0 [30.7, 52.8] | 35.9 [27.2, 46.2] | 18.1 [13.8, 23.2] |
| whisper-large-v3-turbo | estimated | 11.3 [9.3, 13.9] | 203.5 [177.9, 230.7] | 201.3 [175.9, 228.9] | 155.1 [130.7, 180.0] |

**telephone** (36 simulated conversations, 1.2916 h, `configs/data/conversations-test.yaml`, telephone channel D-25a)

| System | Speakers | DER % [95% CI] | cpWER % [95% CI] | WER % [95% CI] | CER % [95% CI] |
|---|---|---|---|---|---|
| turbo-lora-r32 | known | 20.3 [17.3, 23.7] | 62.5 [53.5, 74.3] | 59.1 [50.3, 70.7] | 34.2 [27.4, 42.9] |
| farukstt | known | 20.3 [17.3, 23.7] | 83.6 [69.3, 100.7] | 80.8 [66.6, 98.3] | 53.9 [42.0, 68.2] |
| whisper-large-v3-turbo | known | 20.3 [17.3, 23.7] | 262.5 [228.2, 296.7] | 260.7 [226.4, 295.5] | 220.6 [188.6, 252.8] |
| oracle (turbo-lora-r32) | true turns | — | 50.0 [43.4, 58.1] | 50.0 [43.4, 58.2] | 27.9 [22.4, 34.2] |
| turbo-lora-r32 | estimated | 28.5 [22.9, 34.8] | 72.1 [59.7, 85.8] | 55.2 [47.6, 63.9] | 29.6 [24.5, 34.9] |
| farukstt | estimated | 28.5 [22.9, 34.8] | 96.3 [82.6, 112.1] | 79.7 [67.4, 93.6] | 52.8 [42.1, 65.2] |
| whisper-large-v3-turbo | estimated | 28.5 [22.9, 34.8] | 250.3 [213.4, 288.0] | 237.8 [198.3, 278.9] | 193.5 [155.7, 230.6] |

Simulated two-speaker conversations stitched from held-out TEDxTN talks (D-13b): expect better numbers than on real calls. Diarization: pyannote `speaker-diarization-community-1` @ `3533c8c`, off the shelf; every ASR row transcribes the same turns. Speakers: known = told there are 2, estimated = pyannote picks the count. Oracle = turbo-lora-r32 on the true turns (no diarization errors). DER with a 0.25 s collar, scored against the placed clips; cpWER = WER with each speaker's words matched to the best reference speaker; WER/CER ignore speakers. Lexicon + Arabic normalization as the ASR tables (D-16c); 95% bootstrap CIs over conversations (D-73).
Reproduce: `uv run python scripts/benchmark_pipeline.py --config configs/phase4/benchmark.yaml --set test`
<!-- phase4:end -->

### Intent, entities, sentiment and roles

The best fine-tuned encoder per task against a 4-bit Qwen3 4B with one LoRA adapter per task.

<!-- phase5:start -->
| Model | Input | Intent macro-F1 % | Intent accuracy % | Entity F1 % |
|---|---|---|---|---|
| encoder | gold text | 56.6 [54.2, 66.3] | 81.9 [79.2, 84.1] | 64.1 [60.7, 67.4] |
| encoder | ASR transcript | 54.7 [52.2, 62.6] | 79.4 [76.7, 82.1] | 39.5 [35.8, 43.1] |
| qwen3-4b-lora | gold text | 62.5 [58.4, 71.0] | 85.4 [83.1, 87.7] | 67.3 [64.2, 70.4] |
| qwen3-4b-lora | ASR transcript | 60.9 [56.6, 69.3] | 83.9 [81.4, 86.1] | 40.6 [37.2, 44.2] |

| Model | Sentiment macro-F1 % | Role accuracy % | Role accuracy, lines shuffled % |
|---|---|---|---|
| encoder | 97.4 [96.6, 98.1] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |
| qwen3-4b-lora | 96.5 [95.5, 97.4] | 100.0 [100.0, 100.0] | 100.0 [100.0, 100.0] |

| Model | ms per input: intent / entities / sentiment / role (per call) | Parameters (M), same order | Cost |
|---|---|---|---|
| encoder | 0.2 / 0.2 / 0.5 / 2.1 | 163 / 109 / 163 / 163 | $0 (local) |
| qwen3-4b-lora | 88.8 / 211.2 / 86.4 / 308.7 | 4055 / 4055 / 4055 / 4055 | $0 (local) |

Test sets: SLURP-TN test (frozen test-domain, 893 utterances) for intent and entities,
TSAC test comments written in Arabic script (1552, D-31a), and 70 frozen
synthetic support calls for roles (D-31a). Every model was trained on gold text only. ASR
transcript = our LoRA ASR's output on the same SLURP-TN test audio
(`outputs/phase1/test-domain/turbo-lora-r32.jsonl`, sha256 `c6509e20f63f`). All text follows the D-34a
convention (D-10a lexicon, harakat stripped). Entity F1 is over (type, value) pairs after
Arabic normalization, positions ignored. Role accuracy is per speaker; shuffled = the call's
lines in a fixed random order, so "the first speaker is the agent" earns nothing (D-70d).
95% bootstrap CIs over the scored unit (D-73). Some test intents have only 1 to 3 examples, so
intent macro-F1 is noisy. Sentiment may be inflated by near-duplicate TSAC comments (only
exact duplicates are removed). The synthetic calls were written by an LLM (D-31c), and roles
in them are easy. Speed: laptop RTX 4070, encoders in bf16, Qwen in 4-bit with greedy
decoding; parameters per task model (encoders differ by task). Labels are SLURP-TN's
voice-assistant intents, not call-centre intents (D-55a).
Reproduce: `uv run python scripts/benchmark_nlp.py --config configs/phase5/benchmark.yaml --set test`
<!-- phase5:end -->

### Call summaries

One English card per call (reason, actions, outcome, follow-up) from a 4-bit Qwen3 4B with a summary LoRA, against the same model zero-shot.

<!-- phase7:start -->
Test set: 70 synthetic calls, scored once on their gold transcripts (the test calls have no audio, so the effect of ASR errors is not measured). The outcome (resolved / unresolved / escalated) is scored as a label against reference cards written by an LLM and spot-checked by the owner; the card's text is not scored. 95% bootstrap CIs.

| Model | Outcome accuracy | Outcome macro-F1 |
|---|---|---|
| Qwen3 4B + summary LoRA | 0.786 [0.69, 0.89] | 0.666 [0.53, 0.79] |
| Qwen3 4B, zero-shot | 0.700 [0.59, 0.80] | 0.275 [0.25, 0.30] |

Reproduce: `uv run python scripts/benchmark_summary.py --set test`
<!-- phase7:end -->

### Serving

Calls uploaded through the API and processed end to end by one worker.

<!-- phase6:start -->
36 simulated conversations (1.2916 h, `configs/data/conversations-test.yaml`), uploaded through the API to one worker on the reference laptop (RTX 4070 Laptop, 8 GB).

| Channel | Diarization | ASR | NLP | Total (worker) | $ per audio hour |
|---|---|---|---|---|---|
| clean | 1.5 | 3.2 | 3.9 | 8.5 | 0.020 |
| telephone | 1.4 | 4.0 | 4.4 | 9.8 | 0.023 |

Seconds of processing per minute of audio. Cost = worker GPU-hours per audio hour x $0.14/h (RTX 4070 12 GB (cloud rental; the reference laptop has the 8 GB mobile part), getdeploying.com/gpus/nvidia-rtx-4070 (lowest on-demand, Theta EdgeCloud), 2026-11-28).

| Channel | Simultaneous uploads | Calls/hour | Queue wait mean / p95 (s) | Time to result p50 / p95 (s) |
|---|---|---|---|---|
| clean | 1 | 168 | 1 / 1 | 21 / 21 |
| clean | 4 | 185 | 24 / 50 | 32 / 78 |
| clean | 16 | 189 | 137 / 291 | 143 / 305 |
| telephone | 1 | 169 | 1 / 1 | 21 / 21 |
| telephone | 4 | 166 | 35 / 69 | 49 / 87 |
| telephone | 16 | 176 | 166 / 311 | 181 / 328 |

One GPU worker takes one call at a time (D-52a), so throughput is capped and queue wait grows with the number of simultaneous uploads.
Reproduce: `docker compose up`, then `uv run python scripts/benchmark_serving.py --config configs/phase6/benchmark.yaml --set test`
<!-- phase6:end -->

## License

The code is under the [MIT License](LICENSE). The models are under CC BY-NC 4.0. The text dataset will be released under CC BY 4.0 once it has its card.

Built by [Mouaid Marzouki](https://mouaid.tech/en).
