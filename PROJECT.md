# Tunisian Darija Call Intelligence — Project Source of Truth

> **Codename:** `tuncall` (placeholder — P-01)
> **Owner:** Mouaid Marzouki
> **Doc version:** v0.35 — 2026-11-27
> **Status:** Phases 0–4 done (Phase 4: diarized pipeline + benchmark, ADR 0008, P-13); Phase 5 (NLP) done (ADR 0009, D-55b, P-15): Qwen3 4B LoRA ships for intent and entities, MARBERTv2 for sentiment and roles. Any technology choice not logged in §9 is still OPEN until decided together.

This file is the single reference for the project. Every decision made gets written into the Decision Log (§9) with the date and reason. If code and this document disagree, update one so they match. Don't leave them drifting apart.

---

## 1. Vision

Build an **end-to-end speech and language intelligence system for Tunisian Darija**, the code-switched mix of Tunisian Arabic, French and English that people actually speak. It turns raw customer-support calls into structured, searchable and measurable information:

> audio in → *who said what, when* → *what they wanted, how they felt, which entities were mentioned* → *summaries, search, analytics, answers*

The project has three goals:

1. **Career:** show AI-engineering skill across the full model lifecycle (data → fine-tuning → evaluation → serving → monitoring), not just API calls.
2. **Contribution:** a Tunisian Darija ASR model of our own that is measurably better than the strongest public Darija baselines, with a reproducible benchmark. (We no longer record or publish our own domain dataset, P-09.)
3. **Commercial:** be something a Tunisian / North African call center, telecom, bank or BPO would pay for, either as a product or as a freelance/consulting engagement.

### 1.1 Why this project, and where the bar is

- Generic Whisper fine-tuning on Darija **already exists**. The best public model, FarukSTT (fine-tuned from Whisper large-v3), reports about 32% WER on its own validation set; base Whisper large-v3 is above 50%. Linagora/LinTO has released CC BY 4.0 Tunisian audio and text datasets, and TunSwitch, IWSLT Tunisian and others are also available.
- FarukSTT is used **only as a baseline to beat**. Our model is trained by us from a general-purpose base model (Whisper large-v3-turbo, D-21a), not continued from FarukSTT.
- So **the novelty can't be "I fine-tuned Whisper."** It has to come from:
  - **A stronger general Darija ASR model**, trained by us on a curated multi-source mix of public Tunisian speech (D-12c), measured on general, task-oriented (test-domain) and telephone-band test sets (P-09). No public customer-support call audio exists, so the original call-center domain target was dropped (D-08v2).
  - A **full system** around the model: diarization, NLP, retrieval, analytics.
  - **Engineering discipline:** evaluation harness, CI gates, reproducibility, serving performance, observability.

### 1.2 Non-goals (proposed, to confirm)

- Training a speech foundation model from scratch.
- Supporting all Arabic dialects (Tunisian first; others only if they come almost for free).
- Handling real customer recordings that contain PII before a privacy story exists (see D-07).

---

## 2. Success Criteria (set 2026-11-22 from the Phase 1 baselines — P-05a)

| Area | Metric | Target |
|---|---|---|
| ASR | ~~WER on our held-out **support-call test set** (test-domain, Phase 2): ≥ 20% lower WER than FarukSTT (relative), with the paired 95% CI of ΔWER entirely below 0~~ | **Superseded by P-05b** |
| ASR | WER / CER on **test-domain** (SLURP-TN test, D-13a) | TBD from its baseline in Phase 2 (P-05b) |
| ASR | WER / CER on **telephone-band test-general** (D-25) | TBD from its baseline in Phase 2 (P-05b) |
| ASR | WER / CER on the **general** Darija set (test-general) | **WER ≤ 40%, CER ≤ 17%** (set to match FarukSTT, then 38.8% / 16.3%; rescored with the D-10a lexicon (D-16c) it is 37.2% [35.1, 39.7] / 13.2%; it may have seen 3% of these clips, D-12b). **Met** by the first LoRA (2026-11-26): 26.6% [24.8, 28.5] / 10.3% |
| ASR | Looping utterances on test-general (D-15d) | **≤ 10 of 1013** (base Whisper large-v3-turbo: 61). **Met** by the first LoRA: 1 |
| Diarization | DER and cpWER on the frozen **simulated conversations** test set (D-13b), clean and telephone, 2 speakers known | **Clean: DER ≤ 11%, cpWER ≤ 35%; telephone: DER ≤ 21%, cpWER ≤ 63%** (P-13: the first pipeline's test numbers rounded up, so later changes must not regress). **Met** (2026-11-27): pyannote community-1 + first LoRA, clean 10.7% [9.1, 12.5] / 34.8% [29.4, 41.4], telephone 20.3% [17.3, 23.7] / 62.5% [53.5, 74.3] |
| NLP | Intent macro-F1 and entity (type, value) F1 on SLURP-TN test (gold text); sentiment macro-F1 on TSAC test (Arabic script); role accuracy on shuffled synthetic calls (D-70d) | **Intent ≥ 62%, entities ≥ 67%, sentiment ≥ 97%, role ≥ 99%** (P-15: the shipped models' test numbers rounded down, so later changes must not regress). **Met** (2026-11-28): Qwen3 4B LoRA intent 62.5% [58.4, 71.0] and entities 67.3% [64.2, 70.4]; MARBERTv2 sentiment 97.4% [96.6, 98.1] and role 100% |
| System | Processing seconds per minute of audio (by stage); throughput, queue wait and p95 time to result at 1, 4 and 16 simultaneous uploads; cost per hour of audio (D-70e) | **Clean ≤ 9 s/min and ≤ $0.02 per audio hour; telephone ≤ 10 s/min and ≤ $0.03 per audio hour** (P-18: the first serving run's test numbers rounded up, so later changes must not regress; load figures are reported, not targeted: one worker caps them). **Met** (2026-11-28): clean 8.5 s/min, $0.020; telephone 9.8 s/min, $0.023 |
| Reproducibility | Someone else can reproduce headline numbers from the repo | Yes |
| Publication | Model card(s) + write-up | Scope TBD (P-04); training-source licenses reviewed before any release (P-04a) |

Rule: **every claim in the README must come with a number and the eval script that produced it.**

---

## 3. System Overview

```
                ┌────────────────────────────────────────────────────────────┐
  audio file /  │  INGESTION                                                 │
  live stream ─►│  format normalization · resampling · VAD · channel split   │
                └───────────────┬────────────────────────────────────────────┘
                                ▼
                ┌────────────────────────────────────────────────────────────┐
                │  SPEECH LAYER                                              │
                │  ASR (domain-adapted, code-switch aware)                   │
                │  + word timestamps / alignment                             │
                │  + speaker diarization (agent vs customer)                 │
                └───────────────┬────────────────────────────────────────────┘
                                ▼  diarized, timestamped transcript
                ┌────────────────────────────────────────────────────────────┐
                │  LANGUAGE LAYER                                            │
                │  text normalization (script / Arabizi handling)            │
                │  intent · sentiment · NER (phones, offers, products, ...)  │
                │  call summary · resolution status · QA checks              │
                └───────────────┬────────────────────────────────────────────┘
                                ▼  structured call record
                ┌────────────────────────────────────────────────────────────┐
                │  KNOWLEDGE & ANALYTICS LAYER                               │
                │  storage · hybrid search over calls · RAG Q&A              │
                │  ("why are customers calling about X this week?")          │
                │  dashboards: volumes, intents, sentiment trends            │
                └───────────────┬────────────────────────────────────────────┘
                                ▼
                ┌────────────────────────────────────────────────────────────┐
                │  INTERFACES                                                │
                │  REST/WebSocket API · dashboard UI · public demo           │
                └────────────────────────────────────────────────────────────┘

  Cross-cutting: evaluation harness · experiment tracking · data/model versioning
                 · CI/CD · observability · security & privacy
  Stretch:       real-time Darija voice agent (ASR → LLM → TTS)
```

### 3.1 Components in detail

**C1 — Data & Annotation**
- Gather public Tunisian audio/text datasets, then clean, dedupe and normalize them to one transcription convention (D-10).
- No own recordings (D-08v2): one adapter per public source (D-16) yields a common record; the training mix is a YAML list (D-12c, D-12d). French/English written in Latin script is transliterated with a reviewed lexicon (D-10a).
- Strictly separated splits: `train / dev / test-domain / test-general`. **The test sets are frozen once created** and never used for training or tuning. test-domain = SLURP-TN test (D-13a).
- Dedupe report: overlap between sources and against both test sets (D-16); train clips matching a test or validation split are excluded from the mix (D-16e).
- Datasheet (`docs/datasheet.md`, P-10): sources, licenses, hours, speakers, script convention, known gaps.

**C2 — ASR**
- First, **benchmark** candidate base models on our test sets with no training (D-20).
- Then fine-tune **Whisper large-v3-turbo** (D-21a) on domain data (method D-21). FarukSTT is a baseline to beat, never a starting checkpoint. Ablations: data mix, augmentation (noise, telephone-band 8 kHz simulation, speed), LoRA rank, etc.
- Metrics: WER, CER, and a **code-switch-aware breakdown** (errors on Arabic vs. French vs. English tokens).
- Export an optimized inference build (D-22).

**C3 — Alignment & Diarization**
- Word-level timestamps.
- Speaker diarization, or channel-based separation if the audio is stereo (D-23).

**C4 — NLP**
- Define the label set: intents, sentiment scale, entity types (D-30).
- Build labels: manual, or LLM-assisted with human review (D-31).
- Compare three approaches: **(a)** prompted large LLM, **(b)** fine-tuned encoder, **(c)** LoRA-fine-tuned small LLM, on quality, latency and cost (D-32). Ship the winner and publish the comparison.
- Summarization and QA checks ("did the agent confirm identity?").

**C5 — Knowledge & Analytics**
- Store structured call records.
- ~~Hybrid search (keyword + vector) over transcripts, then RAG Q&A with citations to call segments (D-40…D-43).~~ Out of scope (P-21): RAG goes to a separate project.
- Aggregate analytics.

**C6 — Serving & Backend**
- API for submitting audio and getting results (sync for short clips, async job queue for long files).
- Model servers separate from the API so they can be scaled on their own (D-50…D-54).

**C7 — Interfaces**
- Dashboard UI and a public demo (D-60, D-61).

**C8 — Evaluation Harness** (first-class component, not an afterthought)
- One command reproduces every headline number.
- Golden sets for every layer; regression gates in CI (D-70…D-73).

**C9 — MLOps & Observability**
- Experiment tracking, model/data versioning, containerization, CI/CD, runtime metrics and traces (D-80…D-86).

**C10 — Stretch: Real-time Voice Agent**
- Streaming ASR → LLM with tools/RAG → Darija/French TTS, with latency budgets (D-90…D-92).

---

## 4. Data Flow & Contracts (draft)

A single **CallRecord** schema travels through the system. Exact fields and the serialization format are decided in D-55.

```
CallRecord
├── call_id, source, created_at, duration_s, sample_rate, channels
├── segments[]            # from C2/C3
│   ├── start, end, speaker (agent|customer|unknown)
│   ├── text_raw, text_normalized
│   ├── words[] {w, start, end, conf, lang_tag?}
│   └── asr_model_version
├── nlp                   # from C4
│   ├── intents[] {label, conf, segment_refs}
│   ├── sentiment {overall, per_segment[]}
│   ├── entities[] {type, value, normalized, segment_ref}
│   ├── summary, resolution_status, qa_checks{}
│   └── nlp_model_versions{}
└── meta {pipeline_version, processing_ms_by_stage{}, cost_estimate}
```

Every output records **which model version produced it**, so any result can be traced and reproduced.

---

## 5. Phases & Milestones (no fixed dates — P-03; tasks tracked in GitHub Issues — D-05)

| Phase | Goal | Exit criteria | Status | Milestone |
|---|---|---|---|---|
| **0. Foundations** | Repo, environment, compute, tracking, this doc finalized | All P-xx and core D-xx decisions logged | Done | [M0](https://github.com/marzoukimouaid/tuncall/milestone/1) |
| **1. Benchmarks first** | Frozen test sets and baseline numbers for existing models | Baseline table in README, reproducible with one command | Done (test-general only, D-13; targets P-05a) | [M1](https://github.com/marzoukimouaid/tuncall/milestone/2) |
| **2. Domain data** | Multi-source training mix and a frozen task-oriented test set from public Tunisian speech (D-08v2) | Adapters for every source + reviewed transliteration lexicon; dedupe report; test-domain frozen, with SLURP-TN and telephone-band test-general columns in the baseline table; `docs/datasheet.md` (P-10) | Done (2026-11-23; noisy sources as private derived repos, D-12h) | [M2](https://github.com/marzoukimouaid/tuncall/milestone/3) |
| **3. ASR fine-tuning** | Domain-adapted ASR beating baselines | ~~Ablation table~~ (deferred, P-11); model card draft (`docs/model-card.md`, D-21f) | Done (2026-11-26, P-12; first LoRA beats FarukSTT on all three test sets, README "Fine-tuned ASR") | [M3](https://github.com/marzoukimouaid/tuncall/milestone/4) |
| **4. Diarization + pipeline** | Audio → diarized transcript, end to end | Pipeline eval (DER + cpWER + WER/CER) on simulated conversations (D-13b, D-70b) | Done (2026-11-27, P-13; README "Diarized pipeline") | [M4](https://github.com/marzoukimouaid/tuncall/milestone/5) |
| **5. NLP** | Intent / sentiment / NER / speaker roles (summaries moved to Phase 7, D-33a) | Encoder vs Qwen LoRA comparison table; chosen model per task shipped | Done (2026-11-28, P-15; README "Intent, entities, sentiment and roles") | [M5](https://github.com/marzoukimouaid/tuncall/milestone/6) |
| **6. Serving & product** | API, job queue, storage, dashboard, demo | ~~Deployed demo; load/latency numbers~~ P-16: `docker compose up` runs the whole stack on an 8 GB GPU; images built by CI and pushed to GHCR; README "Serving" block from a script; §2 System targets set; ~~demo video~~ (moved to Phase 8, P-19) | Done (2026-11-28, P-19; README "Serving", plan: [ADR 0010](docs/adr/0010-phase6-serving.md)) | [M6](https://github.com/marzoukimouaid/tuncall/milestone/7) |
| **7. Summaries & demo UI** | ~~Search + RAG + analytics~~ Summary LoRA, lyrics player, model comparison screen, analytics view (P-21) | ~~RAG eval (retrieval + faithfulness)~~ README summary scores from a script (test run once); the three screens working on the P-17v2 call | In progress (P-22) | [M7](https://github.com/marzoukimouaid/tuncall/milestone/8) |
| **8. Hardening & publish** | CI gates, monitoring, write-up, releases | Public release (scope per P-04), including the demo video (P-17, moved from Phase 6 by P-19) | Not started | [M8](https://github.com/marzoukimouaid/tuncall/milestone/9) |
| **9. Stretch** | Real-time voice agent | Latency budget met | Not started | [M9](https://github.com/marzoukimouaid/tuncall/milestone/10) |

**Release cut:** no deadline (P-03). Phases are quality gates: a phase is done when its exit criteria are met. Each phase has a GitHub milestone, and its status is updated here when it changes.

---

## 5b. Development & MLOps Workflow (decided 2026-11-20, see D-80v2, D-80c, D-80d, B-01c, N-01, S-01)

```
 YOUR LAPTOP (Ubuntu)                                     CLOUD
 ┌──────────────────────────────────────────┐          ┌──────────────────────────────────────┐
 │ Training & eval (RTX 4070, uv, scripts)  │ metrics  │ DagsHub = hosted MLflow              │
 │   │                                      │ + small  │  • run records, metrics, params      │
 │   ├─ logs metrics/params (async) ────────┼────────► │  • small artifacts (plots, preds,    │
 │   │                                      │ artifacts│    LoRA adapters ≤ ~50 MB)           │
 │   └─ full checkpoints stay LOCAL         │ (KB–MB)  │  • model registry                    │
 │                                          │          │                    ▲                 │
 │ Data cache (datasets, base models)       │          │ Colab (overflow) ──┘ logs live too   │
 │ Checkpoints (best + latest, auto-clean)  │          │                                      │
 │                                          │  code    │ GitHub + Actions (CI, image builds,  │
 │ docker compose (later): serving stack    │ ───────► │   release: merge LoRA → HF Hub)      │
 └──────────────────────────────────────────┘          │ HF Hub: datasets & released models   │
                                                       └──────────────────────────────────────┘
```

**Where each thing happens**

| Activity | Where | Notes |
|---|---|---|
| Writing code, unit tests, quick debug runs | Laptop | uv `.venv`; pre-commit (D-84d) |
| Training & evaluation | Laptop (RTX 4070, 8 GB) | Scripts + config files (YAML + Pydantic, D-87); checkpoint & resume built in |
| Jobs needing > 8 GB GPU memory | Colab / Kaggle | Same scripts and configs, run from a clone of the repo; checkpoint often |
| Heavy data processing of public datasets + pushing clean versions | Colab | Data-center bandwidth; result pulled to the laptop once |
| Experiment tracking & small artifacts | DagsHub (hosted MLflow) | Async, batched, buffered logging (D-80d) |
| Full checkpoints, data cache, base models | Laptop disk | Retention: best + latest per run (S-01) |
| CI (lint, types, tests, tiny-sample smoke test) | GitHub Actions | Checks per D-83; smoke test postponed to Phase 3 (D-83a) |
| Docker image builds | GitHub Actions → registry | Never uploaded from home |
| Publishing full models | GitHub Actions or Colab | Only the small LoRA adapter leaves home; merge + push happens in the cloud (runner capacity to verify) |
| Serving stack development (later phases) | Laptop, docker compose | Deployment target TBD (D-86) |

**Rules**
1. Every run must record its git commit, config, dataset version and machine (laptop / Colab / Kaggle) in MLflow.
2. Training code must run unchanged on the laptop and on Colab/Kaggle; only config and environment differ.
3. Nothing over ~50 MB is uploaded from home (N-01).
4. A logging failure must never crash or slow down training (D-80d).
5. Test sets are frozen; their files are hashed and the hashes recorded in this repo.

---

## 6. Repository Layout (decided 2026-11-20, D-03a)

One Python package (`src/tuncall/`), one `pyproject.toml`, one `uv.lock`. Subpackages are added when their first code arrives, not as empty placeholders. If serving later needs its own image and dependencies, split into a uv workspace.

```
tuncall/
├── PROJECT.md · README.md · LICENSE (MIT)
├── pyproject.toml · uv.lock · .python-version (3.12)
├── .pre-commit-config.yaml       # D-84d
├── .env.example                  # token names only; real .env is git-ignored
├── .github/
│   ├── workflows/ci.yml          # D-83
│   ├── ISSUE_TEMPLATE/           # feature / bug / experiment (D-05)
│   └── pull_request_template.md
├── src/tuncall/
│   ├── data/      # C1 (planned)
│   ├── asr/       # C2: Whisper inference (built, D-15a)
│   ├── eval/      # C8 (planned)
│   ├── config.py  # YAML + Pydantic loader, D-87 / D-87a
│   └── tracking.py# non-blocking MLflow tracker, D-80d / D-80e
├── configs/       # YAML run configs
├── scripts/       # entry points (train, eval, data prep)
├── tests/
└── docs/adr/      # ADRs (D-06); 0000-template.md
```

Never in git: `data/`, `checkpoints/`, `outputs/`, `mlruns/`, audio files, model weights, `.env` (B-04).

---

## 7. Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| No public customer-support call audio exists | No call-center benchmark; domain claim limited to task-oriented speech | Multi-source public mix (D-12c) and SLURP-TN as test-domain (D-13a); a call test set (TARIC, LDC, a company's calls) can be added later as a new column (D-08v2) |
| Noisy (AI-generated) transcripts in large sources | Model learns another system's errors | Used only as with/without ablations, kept only if real-test WER improves (D-12d) |
| Inconsistent transcription conventions across datasets | Noisy WER, misleading results | Fix one convention (D-10) and normalize everything before training or eval |
| Test-set contamination (public datasets overlap with model training data) | Inflated numbers | Dedupe report across sources and against both test sets (D-16); FarukSTT overlap measured for each test set (D-12b, D-15e) |
| GPU limits | Slow iteration, can't train large models | Pick model sizes to fit compute (B-01); LoRA; smart scheduling |
| Slow, high-latency home connection | Blocked network, slow logging, failed uploads | Network rules N-01; async buffered logging D-80d; heavy transfers in the cloud |
| DagsHub free-tier limits change (storage listed as 200 GB officially, 20 GB elsewhere) | Tracking or artifacts disrupted | Keep artifacts small; MLflow client is standard, so we can move to self-hosted MLflow by changing the URL |
| A token (HF / DagsHub) gets committed to the public repo | Accounts compromised | Tokens only in environment variables / an untracked `.env`; `.env` in `.gitignore`. Secret-detection hook was not selected (D-84d) and can be added later |
| Scope creep | Nothing finished by internship season | Hard v1 cut; stretch goals stay stretch |
| Privacy / consent | Can't publish data; legal exposure | No own recordings (D-08v2), so D-07 consent applies only if recording ever resumes; no real customer PII unless anonymized |
| Licensing | Can't release a derived dataset or model | Track every source's license in the datasheet |

---

## 8. Open Questions Backlog

Grouped by area. Each one becomes a Decision Log entry once answered. **Only rows marked ✅ are decided** (see §9 for the decision); everything else is open. "Notes" are options or considerations, not choices.

### P — Project & ways of working
| ID | Question | Notes |
|---|---|---|
| P-01 | Project name / codename? | ✅ decided → §9 |
| P-02 | Weekly time budget? | Drives scope; ✅ decided → §9 |
| P-03 | Target date for v1? | Internship applications typically open Jan–Mar; ✅ decided → §9 |
| P-04 | Publication ambition? | HF model + dataset cards / technical blog / workshop paper (e.g. Arabic NLP venues) / demo video; ✅ decided → §9 |
| P-05 | Confirm success metrics and targets (§2)? | ✅ decided 2026-11-22 → §9 (P-05a) |
| P-06 | End-state: portfolio only, open-source + consulting, or SaaS product? | Affects licensing, multi-tenancy, auth; ✅ decided → §9 |
| P-07 | Will anyone else collaborate (friends for recordings/annotation, a professor)? | ✅ decided → §9 |

### D — Repository & workflow
| ID | Question | Notes |
|---|---|---|
| D-01 | Use git at all? Hosted where? | GitHub / GitLab / none; ✅ decided → §9 |
| D-02 | Public from day one or private until v1? | ✅ decided → §9 |
| D-03 | Monorepo or multiple repos? | ✅ decided → §9 |
| D-04 | Branching / commit conventions? | trunk-based vs. GitFlow; Conventional Commits or not; ✅ decided → §9 |
| D-05 | Task tracking? | GitHub Projects / Issues / Notion / none; ✅ decided → §9 |
| D-06 | Architecture Decision Records (ADRs) alongside this file? | ✅ decided → §9 |
| D-07 | Privacy policy for audio (consent, PII redaction, retention)? | ✅ decided 2026-11-21 → §9 |
| D-08 | How do we get domain audio? | Record role-played calls with friends / partner with a company / public content (licensing!) / synthetic TTS / mix; ✅ decided → §9 (D-08 superseded by D-08v2) |
| D-09 | Annotation tool? | Label Studio / Argilla / custom / spreadsheets |
| D-10 | **Transcription convention for code-switching** | Arabic script for Darija + Latin for French/English? All Arabic script? Arabizi? Must match or map to public datasets; ✅ decided → §9 |
| D-11 | Size targets for domain train / test sets (hours)? | Obsolete: nothing is recorded (D-08v2); sizes follow from the chosen sources (D-12c) |
| D-12 | Which public datasets to include? | ✅ decided 2026-11-21 → §9 (LinTO for Phase 1–3); extended 2026-11-22 (D-12c, D-12d, D-12e) |
| D-17 | Which dev set does Phase 3 tune on? | ✅ decided 2026-11-23 → §9 (D-17a) |
| D-10b | Extend the transliteration lexicon to all ~10k Latin words (v1 has the 2,169 used ≥ 5 times, D-16c)? | Quality upgrade; the missing words are listed by `scripts/latin_words.py` in `outputs/lexicon/candidates.tsv`; decide after Phase 3's first results |
| D-10c | Strip Arabic diacritics (harakat) from training targets? | 64% of sampled Deep Confessions transcripts are fully diacritized, other sources mostly not; scoring already removes them (`normalize_arabic`), training targets don't yet. ✅ decided 2026-11-23 → §9 (D-21c: stripped) |

### B — Compute & environment
| ID | Question | Notes |
|---|---|---|
| B-01 | GPU source and monthly budget? | Kaggle/Colab free / Colab Pro / rented (RunPod, Vast, Lambda…) / university GPU / local GPU; ✅ decided → §9 |
| B-02 | Local machine specs (OS, RAM, GPU)? | ✅ decided → §9 |
| B-03 | Python environment tooling? | uv / poetry / conda / pip+venv; ✅ decided → §9 |
| B-04 | Where do large files live (audio, checkpoints)? | HF Hub / S3-compatible (R2, B2, MinIO) / Drive; ✅ decided → §9 |
| B-05 | How is torch installed (CPU vs CUDA)? | ✅ decided 2026-11-21 → §9 |

### ASR
| ID | Question | Notes |
|---|---|---|
| D-20 | Base model candidates to benchmark? | ✅ decided 2026-11-21 → §9 |
| D-21 | Fine-tuning method? | ✅ decided 2026-11-23 → §9 (D-21a base model, D-21b LoRA) |
| D-22 | Inference engine? | faster-whisper (CTranslate2) / whisper.cpp / HF Transformers / ONNX / TensorRT. Benchmarks ✅ decided (D-22a: HF Transformers); serving still open |
| D-23 | Diarization approach? | pyannote / NeMo / WhisperX pipeline / channel split; ✅ decided 2026-11-26 → §9 (D-23, D-23a) |
| D-24 | Streaming ASR in v1 or batch only? | ✅ decided 2026-11-26 → §9 |
| D-25 | Telephone-quality (8 kHz) robustness as an explicit goal? | ✅ decided 2026-11-22 → §9 (codec: D-25a) |
| D-27 | Train the first LoRA (`configs/phase3/lora.yaml`) for more epochs? | Open, deferred 2026-11-26. Dev WER was still falling at the end of epoch 3 (27.4% / CER 11.1% at step 9,033, the best checkpoint), so more epochs may help. Its test WER (2026-11-26): test-general 26.6%, test-domain 31.1%, telephone 35.2%; ΔWER vs FarukSTT −10.6, −7.1 and −5.6 points, every paired 95% CI below 0; telephone CER 15.7% vs FarukSTT's 14.5% (CIs overlap). It can continue from where it stopped: copy `checkpoints/phase3/lora-r32/checkpoint-9033` (adapter + optimizer + scheduler + RNG + trainer state) to a new output dir, point a config that inherits `lora.yaml` at it with a higher `num_train_epochs`, and rerun `scripts/train_asr.py`. The linear schedule is recomputed for the new length, so the learning rate jumps from 0 back to part of its peak (~40% for 5 epochs): record the run as "3 + N epochs, continued", not as an N-epoch run. **Keep `checkpoint-9033`**: it is the only copy with optimizer state (`best/` holds the adapter only) |

### NLP
| ID | Question | Notes |
|---|---|---|
| D-30 | Label taxonomy (intents, sentiment scale, entity types)? | Ideally modelled on a realistic telecom/bank support domain; ✅ decided 2026-11-27 → §9 (D-30a) |
| D-31 | Labelling strategy? | Manual / LLM-assisted pre-labels + human review / weak supervision; ✅ decided 2026-11-27 → §9 (D-31a) |
| D-32 | Models to compare? | Prompted large LLM; encoder (e.g. TunBERT, MARBERT, XLM-R family); small LLM + LoRA; ✅ decided 2026-11-27 → §9 (D-32a) |
| D-33 | Summarization: which model, which output language (Darija / French / English / Arabic)? | Moved to Phase 7 (D-33a); ✅ decided 2026-11-28 → §9 (D-33b) |
| D-34 | Text normalization / transliteration module (Arabizi ↔ Arabic)? | ✅ decided 2026-11-27 → §9 (D-34a) |

### Knowledge layer
| ID | Question | Notes |
|---|---|---|
| D-40 | Vector store? | pgvector / Qdrant / other; out of scope 2026-11-28 (P-21) |
| D-41 | Embedding model? | multilingual options; fine-tune for Darija or not; out of scope 2026-11-28 (P-21) |
| D-42 | Reranker? Fine-tuned or off-the-shelf? | out of scope 2026-11-28 (P-21) |
| D-43 | LLM for RAG answers: hosted API or self-hosted? Which? | out of scope 2026-11-28 (P-21) |

### Serving & backend
| ID | Question | Notes |
|---|---|---|
| D-50 | API framework? | FastAPI / NestJS (you know both) / other; ✅ decided 2026-11-28 → §9 |
| D-51 | Async job processing? | Celery / RQ / Arq / Temporal + Redis/RabbitMQ; ✅ decided 2026-11-28 → §9 |
| D-52 | Model serving? | Plain FastAPI workers / Triton / Ray Serve / BentoML / vLLM (for LLMs); ✅ decided 2026-11-28 → §9 |
| D-53 | Primary database? | PostgreSQL / other; ✅ decided 2026-11-28 → §9 |
| D-54 | Auth & multi-tenancy in scope? | ✅ decided 2026-11-28 → §9 |
| D-55 | Schema format for CallRecord? | Pydantic / JSON Schema / Protobuf; ✅ decided 2026-11-26 → §9 |

### Interfaces
| ID | Question | Notes |
|---|---|---|
| D-60 | Dashboard stack? | React (you know it) / Next.js / Streamlit / Gradio; ✅ decided 2026-11-28 → §9 |
| D-61 | Public demo hosting? | HF Spaces / own VPS / none; ✅ decided 2026-11-28 → §9 |

### Evaluation
| ID | Question | Notes |
|---|---|---|
| D-70 | Eval harness: custom or built on a framework? | ASR metrics ✅ decided (D-70a); rest open |
| D-71 | Run evals in CI? Which ones block a merge? | |
| D-72 | LLM-as-judge for summaries/RAG, calibrated against human ratings? | Summaries ✅ decided 2026-11-28 → §9 (D-72a); RAG out of scope (P-21) |
| D-73 | Statistical rigor: confidence intervals / bootstrap on WER deltas? | ✅ decided → §9 |

### MLOps & infra
| ID | Question | Notes |
|---|---|---|
| D-80 | Experiment tracking? | W&B / MLflow / none; ✅ decided → §9 |
| D-81 | Data & model versioning? | ✅ decided 2026-11-21 → §9 |
| D-82 | Containerization? | Docker + compose / k8s (kind/k3s) / none; ✅ decided 2026-11-28 → §9 |
| D-83 | CI/CD platform? | GitHub Actions / GitLab CI / none; ✅ decided → §9 |
| D-87 | Config system for training? | Plain YAML / Hydra / other; ✅ decided → §9 |
| D-88 | Data versioning beyond HF Hub revisions? | ✅ decided 2026-11-21 → §9 (with D-81) |
| D-84 | Code quality tooling? | ruff, mypy/pyright, pre-commit, pytest coverage targets; ✅ decided → §9 |
| D-85 | Observability? | Prometheus + Grafana, OpenTelemetry, Langfuse (LLM traces); ✅ decided 2026-11-28 → §9 |
| D-86 | Deployment target? | VPS (Hetzner etc.) / cloud (AWS/GCP) / HF / local only; ✅ decided 2026-11-28 → §9 |

### Stretch — voice agent
| ID | Question | Notes |
|---|---|---|
| D-90 | Include it at all? | ✅ decided 2026-11-28 → §9 (D-90b: not built) |
| D-91 | TTS approach? | Fine-tune an open TTS on Darija / French-only TTS / none |
| D-92 | Real-time transport? | WebRTC (e.g. LiveKit) / WebSocket |

---

## 8b. Working Agreements (rules for anyone working on this repo, humans and AI assistants)

1. **Ask, don't assume.** Any choice not recorded in the Decision Log (§9) is asked about before it's implemented, even small ones (tools, libraries, file layout).
2. **Tools do tool work (W-01).** Formatting and lint fixes are done by Ruff, never by hand or by an AI rewriting code. The AI runs the tool and supervises the result.
3. **Every decision is logged** in §9 the moment it's made; superseded decisions are crossed out, not deleted.
4. **Numbers need scripts.** Any metric quoted anywhere must be reproducible from a committed script and config.

---

## 9. Decision Log

Format: `ID | Date | Decision | Reason | Alternatives rejected`

ADRs (`docs/adr/`): [0001 D-10 transcription convention](docs/adr/0001-transcription-convention.md) · [0002 D-80v2 tracking on DagsHub](docs/adr/0002-experiment-tracking-dagshub.md) · [0003 B-01c compute policy](docs/adr/0003-compute-policy.md) · [0004 D-21a ASR base model](docs/adr/0004-asr-base-model.md) · [0005 Phase 1 benchmark protocol](docs/adr/0005-phase1-benchmark-protocol.md) · [0006 D-08v2 Phase 2 data strategy](docs/adr/0006-phase2-data-strategy.md) · [0007 D-21b LoRA fine-tuning](docs/adr/0007-lora-fine-tuning.md) · [0008 Phase 4 simulated conversations and diarize-first pipeline](docs/adr/0008-phase4-simulated-conversations.md) · [0009 Phase 5 NLP plan](docs/adr/0009-phase5-nlp.md) · [0010 Phase 6 serving](docs/adr/0010-phase6-serving.md)

| ID | Date | Decision | Reason | Alternatives rejected |
|---|---|---|---|---|
| — | 2026-11-20 | Work on the speech project (Darija) now; improved document AI later | Resume already covers document AI; speech adds a new, distinctive area | Doc-AI flagship first |
| B-01 | 2026-11-20 | Compute = local RTX 4070 Laptop (8 GB VRAM) + Google Colab free (T4, 16 GB). No paid GPU for now | Available resources | Paid rented GPUs, university GPU |
| D-01, D-02 | 2026-11-20 | GitHub, public from day 1 | Visible build-in-public history for recruiters | Private until v1, GitLab, no repo |
| P-03 | 2026-11-20 | No fixed deadline; build it properly. Phases stay as the quality bar, not a timeline | Owner's choice: depth over speed | Internship-season v1 cut |
| P-04 | 2026-11-20 | Publish: HF model(s) + dataset, demo video, and a technical report (PDF / blog, possibly arXiv) linked from a LinkedIn post | Maximum credibility | — |

| P-02 | 2026-11-20 | Time budget: about 14–20 h/week normally, ≤8 h/week during exams. Quality matters more than speed | Owner is a student | — |
| P-06 | 2026-11-20 | End-state: portfolio + open source. No multi-tenancy or billing; a permissive license (exact license TBD) | Focus on credibility and reach | Open core, SaaS |
| ~~D-08~~ | 2026-11-20 | **SUPERSEDED by D-08v2.** ~~Domain data strategy (owner delegated this to Claude): **(1) Core:** scripted, role-played support calls recorded under signed consent; the only source for the published domain **test set** and the main domain train set. **(2) Train-only augmentation:** telephone-band simulation, noise, speed; synthetic TTS speech only as an ablation, kept only if it measurably helps. **(3) Opportunistic:** if a company shares real calls, use them as a *private* extra eval set and never publish them. **No scraped web audio** in the published dataset (licensing)~~ | Keeps the dataset fully publishable and the test set clean; real-call eval is a bonus, not a dependency | Web-scraped audio as a main source; synthetic-only data |

| D-10 | 2026-11-20 | Transcription convention: **all Arabic script**, including French/English words (transliterated) | Matches LinTO; one script gives the ASR model consistent targets | Arabic + Latin mixed; Arabizi |
| B-02 | 2026-11-20 | Dev machine: i7-13700H (20 threads), 32 GB RAM, RTX 4070 Laptop 8 GB, dual-boot Windows 11 / Ubuntu 24.04 LTS | Owner's hardware | — |
| B-03 | 2026-11-20 | Python tooling: **uv** with a project virtual environment (`.venv`) | Fast, lockfile-based, reproducible | poetry, conda, pip+venv |

| B-02b | 2026-11-20 | Development OS: **Ubuntu 24.04** (Windows not used for this project) | Fewer problems with CUDA, audio libraries and Docker | Windows native, WSL2 |
| B-04 | 2026-11-20 | Large files (audio, datasets, checkpoints) live on the **Hugging Face Hub**; git holds only code and configs | Free, versioned, and where we publish anyway | DVC, S3-compatible storage, Drive |

| ~~D-80~~ | 2026-11-20 | ~~Experiment tracking: MLflow, self-hosted~~ **SUPERSEDED by D-80v2** | Own the infrastructure; shows MLOps skill | W&B, none |
| B-04b | 2026-11-20 | Hugging Face dataset and model repos stay **private until checked** (consent forms, transcript quality, licenses), then made public | Voice data is hard to take back once published | Public from day 1 |

| B-01b | 2026-11-20 | Compute policy: **laptop RTX 4070 is the main machine** for everything; Colab free / Kaggle used **only as overflow** for jobs that don't fit in 8 GB (e.g. Whisper large-v3 fine-tuning). Training code must run unchanged in both places | Laptop is faster and always available; cloud only adds memory | Laptop only; deciding after benchmarks |

| ~~D-80a~~ | 2026-11-20 | **SUPERSEDED by D-80v2.** ~~Cloud (Colab/Kaggle) runs log to a local folder, synced via the HF Hub, then **imported into the laptop's MLflow** afterwards~~ | Cloud runs are rare; simplest setup | Tunnel, always-online server |
| ~~D-80b~~ | 2026-11-20 | **SUPERSEDED by D-80v2.** ~~MLflow run records stored in PostgreSQL running in Docker~~ | Production-style setup; Postgres is already familiar | SQLite |

| D-80v2 | 2026-11-20 | **Experiment tracking = MLflow hosted on DagsHub.** Laptop and Colab runs both log to the same DagsHub MLflow server using the standard MLflow client | One tracker for every machine with live logging, off-site backup, public experiment links, nothing to maintain; logging needs only KB of upload | Self-hosted MLflow + Postgres + S3 store (no off-site backup, Colab import step); W&B |
| D-80c | 2026-11-20 | **Artifact policy:** small artifacts (configs, plots, sample predictions, eval reports, LoRA adapters ≤ ~50 MB) go to DagsHub/MLflow. **Full checkpoints, datasets and base models stay local** and are never uploaded from home | Upload speed is 0.68 Mbps | Uploading checkpoints from home |
| D-80d | 2026-11-20 | **Logging resilience:** async + batched MLflow logging so training never waits on the network; retries with a local disk buffer that syncs when the connection returns. Training must never fail because logging failed | Latency 450–1,000 ms, unstable connection | Synchronous logging |
| B-01c | 2026-11-20 | **Compute policy (confirmed):** all training and evaluation on the laptop RTX 4070. **Colab/Kaggle only** for (a) jobs needing > 8 GB GPU memory, (b) jobs needing data-center bandwidth (e.g. process a 13 GB public dataset and push the clean version to the Hub; merge + publish full models) | Laptop is faster and always available; cloud makes up for the 8 GB limit and the slow home connection | Cloud-first (Colab + DagsHub for everything) |
| N-01 | 2026-11-20 | **Network rules:** home connection measured at ~17.6 Mbps down / **0.68 Mbps up**, latency 447 ms idle → 1,016 ms while uploading. (1) Never upload > ~50 MB from home; bigger transfers go through GitHub Actions or Colab. (2) Large downloads happen once, overnight, with a speed limit. (3) Own recordings are uploaded once (mobile data / university / overnight with a speed limit) | Large uploads make the connection unusable | — |
| S-01 | 2026-11-20 | **Disk:** owner will free up space for a local data cache, base models and checkpoints (target ~50–80 GB, to confirm). Keep only the best + latest checkpoint per run; deleted automatically | Training is local | Cloud-only storage |

| S-01b | 2026-11-20 | Disk space: not a constraint; owner manages it | Owner's call | — |
| N-02 | 2026-11-20 | Connection is **slow but not dropping**. Local log buffering (D-80d) stays as a safety net, not a main feature | Owner's report | — |
| B-04c | 2026-11-20 | **Models go public earlier** (once they beat a baseline on the frozen test set); the **dataset stays private until checked** (B-04b still applies to data) | Build-in-public visibility for models | Everything private until checked |
| P-01 | 2026-11-20 | Working codename: **`tuncall`** (placeholder, can be renamed later) | Owner asked for a placeholder | — |
| P-08 | 2026-11-20 | Code license: **MIT**. Dataset license decided separately (e.g. CC BY 4.0) | Permissive, matches P-06 | Apache-2.0 |

| D-87 | 2026-11-20 | Training config: **plain YAML files validated with Pydantic** (unknown or misspelled keys and wrong types are errors). The full resolved config of every run is logged to MLflow | Simple, explicit, easy to debug | Hydra, OmegaConf |

| D-03 | 2026-11-20 | **Monorepo:** data, training, eval, serving, app and docs in one GitHub repo | Changes that span components happen in one commit; one place to show the project | Multiple repos |
| D-04 | 2026-11-20 | **Trunk-based development:** `main` always works; short-lived branches → PR → CI green → merge. **Conventional Commits** for all commit messages (`feat(asr): …`, `fix(eval): …`) | Modern standard; readable history; changelogs can be automated | GitFlow; free-form messages |

| D-05 | 2026-11-20 | **Task tracking: GitHub Issues + Projects board.** Labels (`area:*`, `type:*`, optional `prio:*`), one milestone per phase, issue templates for Feature / Bug / Experiment, PRs close issues via `Closes #N`, board automation. **Phase-level plan stays in PROJECT.md §5** (status + milestone link); no separate ROADMAP.md | PR-linked, visible planning; one source for the phase plan | TASKS.md only; ROADMAP.md + Issues |

| D-84a | 2026-11-20 | **Ruff** for linting and formatting (replaces flake8/isort/black) | Fast, one tool | — |
| W-01 | 2026-11-20 | **Rule for AI assistants:** an AI assistant must never lint or format code by hand. It runs `ruff check --fix` / `ruff format`, reviews the output, and fixes only what Ruff can't fix automatically. Tools do tool work; the AI supervises | Don't waste effort on mechanical work | Manual formatting by the AI |

| D-83 | 2026-11-20 | **CI = GitHub Actions** running on every PR: (1) Ruff lint + format check, (2) pyright type check, (3) pytest unit tests, (4) CPU smoke test (train + eval a few steps on a tiny audio sample with a tiny model), (5) `uv.lock` consistency check. Merge to `main` only when all are green | Keeps `main` always working; runs in the cloud, so no upload cost | Fewer checks |
| D-84b | 2026-11-20 | Type checker: **pyright** | Faster and stricter | mypy, none |
| D-84c | 2026-11-20 | Tests: **pytest**. **No fixed coverage target for now**; revisit later | Owner's call | 80% enforced target |
| D-06 | 2026-11-20 | **ADR files** (`docs/adr/NNNN-title.md`: context, options, decision, consequences) only for **major** decisions (costly to reverse or needing justification in the report or an interview). PROJECT.md §9 keeps the one-line log for all decisions and links to ADRs. First ADRs to write: D-10 transcription convention, D-80v2 tracking on DagsHub, B-01c compute policy | Shows reasoning without paperwork for every small choice | PROJECT.md only; ADR for every decision |

| D-84d | 2026-11-20 | **pre-commit hooks** on the laptop: Ruff (lint + format), pyright, large-file blocker, basic file hygiene (trailing whitespace, end-of-file newline, YAML/TOML syntax, merge-conflict markers, Unix line endings, case conflicts). **Not selected:** secret detection, notebook output stripping | Catch mistakes before pushing; protect repo size and upload | — |
| D-03a | 2026-11-20 | **Code layout:** one package `src/tuncall/` with subpackages per component, one `pyproject.toml` / `uv.lock` (§6). Split into a uv workspace later only if serving needs it | Least setup; cross-component changes stay simple | uv workspace with one package per component |
| B-03a | 2026-11-20 | **Python 3.12** (`.python-version`, `requires-python = ">=3.12,<3.13"`) | Matches Ubuntu 24.04 and Colab; supported by the ML/audio stack | 3.11 |
| D-84e | 2026-11-20 | Large-file blocker threshold: **500 KB** (`check-added-large-files --maxkb=500`). Anything bigger goes to the HF Hub (B-04) | pre-commit default; nothing large belongs in git | — |
| D-07 | 2026-11-21 | **Privacy:** signed consent per speaker covering recording, training and publication of the audio under the dataset license. Call scripts use **only fictional personal data** (names, phone numbers, IDs), so no real PII is spoken. Speakers can withdraw until the dataset is made public. Only optional coarse metadata is kept (gender, age bracket, region). Audio stays private on the HF Hub until checked (B-04b) | Keeps the dataset publishable (P-04) with no PII to redact; a voice can't be anonymized, so consent must cover publication explicitly | Audio never published (models only) |
| D-20 | 2026-11-21 | **Zero-shot baselines (Phase 1):** Whisper large-v3, large-v3-turbo, medium, small, and FarukSTT | Shows size vs. accuracy and the starting point for fine-tuning; FarukSTT is the strongest public model to beat | CTC models (w2v-BERT 2.0, MMS, wav2vec2) |
| D-21a | 2026-11-21 | **Fine-tuning starts from Whisper large-v3-turbo** (OpenAI, MIT, 809M). The model is the owner's own: **FarukSTT is a baseline only, never a starting checkpoint**. Full fine-tune vs. LoRA stays open (D-21) | Demonstrates our own training rather than reusing someone's fine-tune; multilingual decoder (Arabic + French + English) suits code-switching; LoRA fits the 8 GB laptop GPU (B-01c); fast serving via faster-whisper | Whisper large-v3 (8 GB too tight, most runs would move to Colab); w2v-BERT 2.0 + CTC; two tracks (turbo + CTC); continuing from FarukSTT |
| D-12 | 2026-11-21 | **Public data for Phase 1–3: LinTO audio** (`linagora/linto-dataset-audio-ar-tn`, CC BY 4.0, ~81 h labelled, already all Arabic script). **test-general = LinTO test split** (~1.3 h), frozen after overlap/dedupe checks. Training sources can be added later as Phase 3 data-mix ablations (each needs a license check, D-10 conversion and dedupe against the test sets); **test sets never change**. Text corpora deferred to Phase 5 | Clean license, matches D-10, fully reproducible, keeps the FarukSTT comparison clean | FARUKxAUTO/tunisian-asr-cleaned (no license stated; FarukSTT's own training data); IWSLT Tunisian / LDC2022E02 (LDC agreement, not redistributable, not reproducible by readers); TunSwitch separately (already included in LinTO) |
| D-81, D-88 | 2026-11-21 | **Versioning = HF Hub revisions only.** Each dataset version is a tagged Hub commit (e.g. `v0.1`); every MLflow run records the Hub repo + revision hash; test-set file hashes are committed to git (§5b rule 5). No DVC | One tool, already where data lives (B-04); revision hashes are exact and immutable | DVC with an HF/S3 remote; lakeFS |
| D-87a | 2026-11-21 | **Config loader details:** YAML parsed with **PyYAML** (`safe_load`); a config may name a parent with `base: <relative path>`, which is **deep-merged** (nested mappings merge key by key, lists and other values are replaced); inheritance cycles are errors; config models subclass `StrictModel` (`extra="forbid"`) | PyYAML was already installed; deep merge lets run configs list only what they change | ruamel.yaml; section-level replace |
| D-80e | 2026-11-21 | **Tracking client:** `mlflow-skinny` (official client-only MLflow package). `tuncall.tracking.Tracker` queues all writes and sends them from **one background thread** with `MlflowClient.log_batch`; failed batches go to a local JSON-lines buffer and are replayed on the next successful flush; every error is logged, never raised. Artifacts over 50 MB are refused. Each run is tagged with git commit (+`-dirty`), dataset version and machine (auto-detected) | Meets D-80d fully; skinny client avoids the MLflow server/UI dependency tree | Full `mlflow` package; MLflow built-in async logging (no disk buffer, errors can surface at run end) |
| P-07 | 2026-11-21 | **Solo for now.** Recruiting speakers for role-played calls is decided in Phase 2 | Owner's answer | — |
| P-05 | 2026-11-21 | **Success targets (§2) are set at the end of Phase 1**, from the measured baseline table. Phase 0 closes without them | Targets before any measurement would be guesses | Numeric targets now |
| P-05a | 2026-11-22 | **§2 targets from the Phase 1 baselines:** test-domain WER ≥ 20% lower than FarukSTT (relative) with the paired ΔWER 95% CI below 0; test-general WER ≤ 40% and CER ≤ 17% (match FarukSTT); ≤ 10/1013 looping utterances on test-general. Diarization, NLP and system targets are set when their baselines exist (Phases 4–6) | FarukSTT (38.8% WER) is the strongest public model; base turbo (144%) is too easy a bar to mean anything; matching rather than beating on test-general because FarukSTT may have seen 3% of it | 10% or 30% domain margin; beating FarukSTT on test-general; base Whisper as the bar |
| D-13 | 2026-11-21 | **Phase 1 freezes test-general only** (LinTO test split). test-domain needs our own recordings, so it is frozen in Phase 2 and added as a column to the same baseline table by the same command | test-domain can't exist before Phase 2 | Recording a pilot domain set in Phase 1 |
| D-14 | 2026-11-21 | **Freezing test-general:** configs pin LinTO's Hub commit (`99796bfd5e8b48febaac60633d1ec97a658fa511`); `configs/data/test-general.yaml` records the sha256 of each test parquet plus a per-utterance digest; eval refuses to run on any mismatch | Exact and provable with no upload from home (N-01) | Mirroring the split to our own HF repo |
| D-22a | 2026-11-21 | **Phase 1 baselines run on HF Transformers** (torch). D-22 (serving engine) stays open | Loads every candidate as-is, incl. FarukSTT; same library as Phase 3 training, so before/after numbers come from the same code | faster-whisper (needs CTranslate2 conversion; output can differ) |
| D-26 | 2026-11-21 | **Benchmark decoding:** `language="ar"`, `task="transcribe"`, `num_beams=5`, temperature 0 only (no fallback) | Deterministic; matches the Whisper paper's setup; forcing Arabic stops language-ID errors and translation | Greedy decoding |
| D-70a, D-73 | 2026-11-21 | **ASR metrics:** WER/CER with **jiwer** after our own Arabic normalizer (`tuncall.eval`, D-10 rules: alef/hamza, ta marbuta, alef maqsura, diacritics, tatweel, digits, punctuation, whitespace). **95% bootstrap CIs**, 1000 resamples over utterances; **paired** bootstrap for model-vs-model deltas. Raw (unnormalized) WER is reported for reference | Small dependency, rules under our control and tested; CIs are required by D-12 (test-general is ~1.3 h) | HF `evaluate` + pyarabic/camel-tools |
| D-83a | 2026-11-21 | **CI smoke test postponed to Phase 3** (amends D-83 item 4). All real runs are on the laptop; the benchmark script has `--limit N` / `--models` for a quick local pre-flight | Low value with no training code; keeps CI fast | Eval-only smoke test in Phase 1; dropping it |
| D-15 | 2026-11-21 | **Phase 1 defaults:** model revisions pinned by Hub commit sha in configs; FarukSTT downloads root weights only (never `last-checkpoint/`); per-model predictions and reports go to MLflow via `Tracker`; the only results in git are the README table, rewritten by the benchmark script between `<!-- baselines:start/end -->` markers. New runtime deps: `torch`, `transformers`, `huggingface_hub`, `pyarrow`, `soundfile`, `jiwer` (no `datasets`: we read the exact files we hash) | Reproducible to the byte; git stays code + configs | `results/` folder in git; `datasets` library |
| D-14a | 2026-11-21 | **test-general utterances:** one utterance = one LinTO timestamped segment (recordings run up to ~3 min; segments ≤ 15 s), reference = the segment's cleaned `transcript` field; stereo averaged to mono; resampled to 16 kHz with **soxr** (source audio is 16 / 44.1 / 48 kHz). Result: 1013 utterances, 1.239 h | Whisper takes ≤ 30 s; `transcript` is LinTO's cleaned text; soxr is small, deterministic, high quality | Whole recordings; `transcript_raw`; torchaudio; scipy |
| B-01d | 2026-11-21 | **Phase 1 baselines (#19) run on Colab** (T4), under B-01c(b): ~15 GB of model downloads need data-center bandwidth. Same script and config as on the laptop; runs are tagged `machine=colab`; the README table comes back as a small file and is committed through a normal PR. Determinism checks (rerun → identical WER) are done on the same machine. The laptop installs torch/transformers later for Phase 3 | Saves ~2 h of home download and ~15 GB of disk for one-off runs | Laptop run (2 h download, disk 21 GB → ~3 GB free) |
| B-05 | 2026-11-21 | **torch packaging:** `torch` only through two conflicting optional extras, using uv's PyTorch-index pattern. `cpu` uses the PyTorch CPU index and is installed by CI and the laptop (~200 MB, so pyright can resolve imports). `gpu` uses the CUDA wheels (`cu126` index) and is used on Colab. `transformers` goes in the main dependencies (small). Install with `uv sync --extra cpu` (laptop/CI) or `uv sync --locked --extra gpu` (Colab) | Laptop disk is tight (B-01d) and CI shouldn't download ~3 GB of CUDA libs per PR | torch in main deps; one CUDA-only optional group |
| D-15a | 2026-11-21 | **Benchmark layout and defaults:** inference in `src/tuncall/asr/transcribe.py` (reused in Phase 3); orchestration, scoring and the table in `scripts/benchmark_asr.py`. Predictions are one JSONL per model with one line per utterance `{id, ref, hyp, ref_norm, hyp_norm, word_errors, word_len, char_errors, char_len}`, also logged to MLflow. `batch_size: 16` (config), `max_new_tokens: 440`. MLflow experiment `phase1-baselines`, run name = model key. README columns: model, WER [95% CI], CER [95% CI], ΔWER vs FarukSTT [paired 95% CI], raw WER, sorted by WER. Speed/RTF numbers and the per-language error breakdown are left to later phases | Owner accepted the proposed defaults | Everything in the script |
| D-15b | 2026-11-21 | **Resume:** each model's predictions are written to `<out>/<model>.jsonl` (write `.tmp`, then rename, only once the model has finished). A model whose file exists is skipped unless `--force`. The table is built from the cached files. `--out` (default `outputs/phase1`) can point at Google Drive on Colab. `--limit N` runs write to `<out>/limit-N/` and never touch the README | Colab sessions die; a 1.5–2 h run shouldn't restart from zero | No resume |
| D-15c | 2026-11-21 | **Benchmark `batch_size: 4` for every model** (amends D-15a's 16). One value for all models | With beam 5, each sequence keeps its own cross-attention cache: at 16 that is ~20 GB for whisper-large-v3 (and FarukSTT if large-sized), over a T4's 15 GB; at 4 it is ~5 GB. Batch size changes memory and speed, not transcripts (clips are padded to 30 s, beams are independent). Run takes longer (~2.5–3 h) | Per-model batch sizes (16 for small models); keeping 16 |
| D-15d | 2026-11-22 | **Baseline table gets a "Looping" column:** number of utterances whose normalized hypothesis has **> 20 words with < 30% distinct** (decoder stuck repeating). Looping utterances stay in every score; decoding (D-26) is unchanged | Zero-shot Whisper loops on ~6% of test-general and those clips carry 55–58% of its errors, pushing WER over 100%; the column explains that without touching the frozen test set or tuning decoding on it | Temperature fallback (changes D-26 after seeing test results, less reproducible); dropping looping clips (different test set per model); publishing unexplained |
| D-12a | 2026-11-21 | **#18 (LinTO train/test overlap) moves to Phase 3.** It only filters training data, and test-general can't change whatever it finds | Nothing is trained in Phase 1 | Doing it in Phase 1 |
| D-12b | 2026-11-21 | **FarukSTT contamination is measured in Phase 1.** Each test-general reference is normalized with `normalize_arabic`. It counts as "seen" if it has **≥ 4 words** and appears **exactly** among FarukSTT's normalized training transcripts (`FARUKxAUTO/tunisian-asr-cleaned`, pinned by Hub commit sha). Report the % of eligible utterances seen, how many were eligible, and the total. The script runs on Colab | Turns "may be contaminated" into a number next to FarukSTT's score; the 4-word minimum stops common short replies (ايه, باهي) from counting as matches by chance | Note only; any-length matches |
| D-08v2 | 2026-11-22 | **Domain data strategy (replaces D-08): no own recordings and no synthetic speech.** Phase 2 builds a multi-source training mix (D-12c, D-12d) and a frozen task-oriented test set (D-13a) from public Tunisian speech. A real call test set (TARIC, LDC2025S05, a company's calls) can be added later as a new column. D-07 (consent) and P-07's speaker recruiting apply only if recording ever resumes. ADR 0006 | Recording ~120 role-played calls with ~20 volunteers isn't feasible for the owner; no public Tunisian call-center audio exists (searched the HF Hub, the LDC catalog and recent papers) | Role-played recordings (D-08); TARIC-SLU (railway-desk dialogues, CC BY-NC 4.0; download site down, access means emailing the authors); LDC2025S05 (210 h Tunisian telephone conversations; LDC membership or fee, not redistributable; not pursued, no access expected) |
| D-08b | 2026-11-22 | **Synthetic speech dropped.** Pilot kept for reference: Habibi-TTS Unified (`SWivid/Habibi-TTS`, F5-TTS, dialect ID `TUN`, CC BY-NC-SA 4.0) spoke Tunisian support-call lines the owner judged good enough, at RTF 0.26 and 2 GB VRAM on the RTX 4070. Pilot files and downloads deleted | Its only purpose was call-center vocabulary; without a call test set its effect can't be measured, and real data grew to ~140 h clean + ~300 h noisy | 10 h synthetic ablation with LLM-written dialogues; other Tunisian TTS (silma-tts-derja, Tunisian XTTS fine-tunes: smaller or gated, all non-commercial) |
| D-12c | 2026-11-22 | **Core training sources** (each read through an adapter, D-16; only train splits are trained on): **LinTO** (D-12, ~81 h); **SLURP-TN train** (`Elyadata/SLURP-TN`, CC BY-NC-ND 4.0, 2,677 utterances, task-oriented requests by 55 speakers); **Omnilingual ASR corpus, Tunisian only** (`facebook/omnilingual-asr-corpus`, config `aeb_Arab` and nothing else, CC BY 4.0, 2,925 spontaneous answers, ~20 h estimated); **TEDxTN** via the segmented mirror `Hediske/tedxtn-tunisian-segmented` (108 TEDx talks, ~25 h, professional transcripts; upstream `fbougares/TEDxTN` annotations are CC BY-NC-ND 4.0 and ship without audio); **senior_tunisian_voice** (`Fares11/senior_tunisian_voice`, Apache-2.0 as stated, 5,377 records). Owner listened to TEDxTN and senior_tunisian_voice and judged both good quality | Owner's goal is a general Darija model of our own; more varied clean speech (~140 h total) | TuniSpeech-21h (transcripts + YouTube/Facebook links only); TunArTTS (3 h, one speaker reading dictionary entries); TuniFra (no download found); Bulbul (0.11 h Tunisian); OpenSLR 46 (MSA read speech); FarukSTT's training data (no license, D-12) |
| D-12d | 2026-11-22 | **Noisy-label sources are ablations only:** **Deep Confessions** (`oddadmix/arabic-audio-collection-tunisian-deep-confessions`, ~175 h podcast, AI-assisted transcripts, license "other") and **TunSwitch weakly labelled** (Zenodo 8370566 `weakly_labeled_tn.zip`, CC BY 4.0, automatic labels). Phase 3 trains once with and once without them; they stay only if WER on the real test sets improves. Both are downloaded and shrunk **on Colab** (16 kHz mono, compressed, non-speech tags such as `<laugh>` stripped) and pushed to **private derived HF repos of ours** that record the upstream revision (B-01c b) | Machine transcripts can teach the model another system's errors; 36 GB can't be downloaded from home (N-01) | Adding them to the core mix; skipping them; downloading them at home |
| D-12e | 2026-11-22 | **TuDiCoI** (SNCFT railway customer-service dialogues, text only) is used **only in Phase 5** (NLP), after checking the original corpus's license | Text only, no audio; a second domain adds little to ASR | TTS scripts from it |
| D-13a | 2026-11-22 | **test-domain = SLURP-TN test split** (893 utterances, ~1 h, real speakers making task-oriented requests; amends D-13). Its README label is "task-oriented requests", not "support calls". Caveat: SLURP-TN's Hub data has no speaker IDs, so speaker overlap with SLURP-TN train (D-12c) can't be ruled out; it's stated next to the score | The only real task-oriented Tunisian speech available; owner delegated the choice | LDC2025S05 test (no access); TARIC test (no access) |
| D-14b | 2026-11-22 | **Freezing test-domain:** the D-14 recipe: config `configs/data/test-domain.yaml` pins SLURP-TN's Hub commit, records the sha256 of each test parquet and a per-utterance digest of the **transliterated** references (D-10a); the transliteration lexicon's hash is recorded too; eval refuses to run on any mismatch | Same guarantees as test-general; the references we score against are the transliterated ones | Mirroring the split to our own repo |
| D-10a | 2026-11-22 | **Latin → Arabic-script transliteration lexicon:** every unique Latin-script word in sources that write French/English in Latin (SLURP-TN: 38 of 40 sampled test rows; TEDxTN: about half; senior_tunisian_voice) is mapped to Arabic script (e.g. `mail` → `ميل`) in one committed lexicon file, **reviewed once by the owner**, and applied identically to train and test | Keeps D-10 (all Arabic script, matching LinTO and the model's targets); the step D-10's implications anticipated | Mixed-script D-10 (inconsistent targets vs LinTO); script-insensitive scoring (hard to explain) |
| D-16 | 2026-11-22 | **Source adapters:** one module per source in `src/tuncall/data/sources/`, each yielding the same record `{id, source, split, audio (float32 16 kHz mono), text (D-10), speaker (optional), duration}`. Adapters **read each source at a pinned upstream revision**; only data we derive ourselves (D-12d) gets an HF repo of ours. The training mix is a YAML list of `{source, revision, weight}`. A **dedupe report** (normalized-text match) measures overlap between sources and against both frozen test sets before any training | Adding a source (e.g. LDC later) is one adapter + one config line; no re-hosting or uploads from home (N-01); exact versioning (D-81) | Re-hosting every source in our own repo; the `datasets` library (D-15) |
| D-25 | 2026-11-22 | **Telephone robustness is an explicit goal.** A telephone-band version of test-general (same frozen utterances through a fixed, seeded 8 kHz codec simulation, reproducible from code) becomes a benchmark column. The codec (G.711, AMR, …) is decided when it's built | Real customer audio is mostly phone audio; costs no new data | No telephone evaluation |
| D-15e | 2026-11-22 | **Benchmark columns for Phase 2:** `scripts/benchmark_asr.py` scores every baseline model on test-general, **test-domain** (SLURP-TN) and **telephone-band test-general** with the same command and metrics (D-70a, D-73, D-15d). FarukSTT's training data is checked for SLURP-TN overlap with the D-12b rule | One table, one command (D-13); contamination stated next to each FarukSTT score | Separate scripts per test set |
| P-05b | 2026-11-22 | **Domain and telephone targets are set from their baselines** (the P-05 rule), once the D-15e columns exist; supersedes P-05a's "≥ 20% below FarukSTT on test-domain". The test-general targets stay | The 20% margin assumed real in-domain training data, which no longer exists | Keeping the 20% margin unmeasured |
| P-09 | 2026-11-22 | **Goal restated:** the end product is an ASR model of our own that understands Tunisian Darija in general (code-switching included), beating the public baselines; the customer-support call domain is no longer the ASR target. Later phases (diarization, NLP, search) are unchanged and re-scoped when they start | Owner's direction; no call data exists | Call-center-only ASR |
| P-04a | 2026-11-22 | **Licensing set aside for now:** sources are chosen for model quality, even under NC/ND licenses (SLURP-TN, TEDxTN). Every source's license is reviewed before any model or dataset release | Owner's call: "worry about publishing later" | Excluding NC/ND sources from training |
| P-10 | 2026-11-22 | **Phase 2 exit criteria** (§5): adapters for every D-12c/D-12d source + the reviewed lexicon (D-10a); dedupe report (D-16); test-domain frozen (D-14b) with the D-15e columns in the baseline table; **`docs/datasheet.md`** following the "Datasheets for Datasets" questions (motivation, composition, collection, preprocessing, uses, distribution), with its numbers generated by a script | Each criterion is checkable; numbers need scripts (8b.4) | "Datasheet written; splits frozen" (written for own recordings) |
| S-01c | 2026-11-22 | **Disk before downloads:** core sources ≈ 14 GB (LinTO 5.7, Omnilingual `aeb_Arab` 2.9, TEDxTN 2.8, senior_tunisian_voice 2.4, SLURP-TN 0.3); 21 GB were free. The owner frees ~50 GB before large downloads start; downloads follow N-01 (once, overnight, rate-limited) | Phase 3 checkpoints need room too | Streaming sources at training time |
| D-16a | 2026-11-22 | **Adapter details (#33):** pinned revisions = each repo's Hub commit on 2026-11-22 (LinTO `99796bf…` as test-general, SLURP-TN `a5c2ec0…`, Omnilingual `8648ba8…`, TEDxTN mirror `8eef268…`, senior_tunisian_voice `670ed90…`), full shas in `configs/data/train-mix.yaml`; all weights 1.0 (every clip once; weight use set in Phase 3). Text fields: LinTO and senior_tunisian_voice `transcript` (cleaned, as D-14a, one record per segment), SLURP-TN `tun_transcription`, Omnilingual `raw_text`, TEDxTN `sentence`; punctuation is left to `normalize_arabic`. Adapters yield the source's text unchanged; the D-10a lexicon (#34) is applied after them, so `Record.text` is D-10 only once #34 lands. Record ids are `<source>/<split>/<upstream key>` (upstream file name for SLURP-TN and TEDxTN, `speaker/prompt/segment` for Omnilingual, `[subset/]audio_id/segment` for LinTO and senior_tunisian_voice); segments are cut exactly as test-general (D-14a). Revisions live only in `train-mix.yaml` (adapters take them as an argument). Per-source hours/utterances come from `scripts/source_stats.py` | Owner accepted the proposed defaults | Weights by quality now; `transcript_raw` |
| D-16b | 2026-11-22 | **Phase 2 data work runs from one Colab export:** `scripts/source_stats.py` runs once on Colab, decodes every split of every core source, prints hours per source/split and writes `outputs/sources/<source>-<split>.jsonl` (`{id, text, duration, speaker}`, a few MB) that the owner downloads. The lexicon word list (`scripts/latin_words.py`, #34) and the dedupe report (`scripts/dedupe_report.py`, #38) run at home from that export, with no audio. **Lexicon:** `configs/data/lexicon.tsv`, one `latin<TAB>arabic` line per word; a Latin word is a run of Latin letters (accents included, French elisions such as `c'est` kept whole), looked up lowercased; digits untouched. **Dedupe:** texts transliterated, then `normalize_arabic`, counted only with ≥ 4 words (D-12b rule); exact match; report in `docs/data/dedupe.md`, matching ids in git-ignored `outputs/dedupe/matches.jsonl`. Home disk is only needed from Phase 3 (training), so S-01c applies then | Phase 2 trains nothing; Colab has the disk and bandwidth, the exported text is small; owner chose this plan | Downloading 14 GB at home now; doing the word list and dedupe on Colab too; YAML lexicon; any-length dedupe matches |
| D-12f | 2026-11-22 | **senior_tunisian_voice dropped from the core mix (amends D-12c).** The Colab export (D-16b) showed it is a copy of LinTO's TunSwitchCS train subset: all 5,377 clips have the same audio id, text and duration. Adapter and mix entry removed | Training on both would count those clips twice; LinTO already has them | Keeping it (double weight for TunSwitchCS) |
| D-12g | 2026-11-22 | **Omnilingual non-speech tags are stripped in its adapter:** every `<…>` tag (`<hesitation>`, `<unintelligible>`, `<noise>`, `<laugh>`, malformed `<<…>` / `…>>`, empty `<>`) and stray `<`/`>` are removed, whitespace collapsed; clips left with no text (51) are skipped. Clips over 30 s (91) are left for Phase 3 | Same rule as D-12d; the model must not learn to write tags | Keeping tags |
| D-16c | 2026-11-22 | **Lexicon scope and test-general:** LinTO is not all Arabic script (D-12 assumed it was): 315 of 1,013 test-general references and 4,842 LinTO train clips contain Latin words. test-general's frozen files and digest stay unchanged; `scripts/benchmark_asr.py` transliterates **both reference and hypothesis** with the lexicon before `normalize_arabic` (config key `lexicon`), records the lexicon's sha256 with every score, and re-scores cached predictions so the table always uses the current lexicon. The Phase 1 README numbers are re-scored when the lexicon is final (#37). **Lexicon v1** covers the 2,169 Latin words used ≥ 5 times (82% of 74,277 Latin tokens); spellings drafted from written rules (seed of 60 by hand, the rest by helper agents); **reviewed and approved unchanged by the owner on 2026-11-22**. Extending it to all ~10k words is a later quality upgrade (D-10b) | Keeps the frozen set untouched while applying D-10a to train and test alike; ≥ 5 uses covers most tokens at a reviewable size | Re-freezing test-general with transliterated references; scoring Latin as-is; all ~10k words now |
| D-16d | 2026-11-22 | **Lexicon v1.1** = v1 + every Latin word still left in the two frozen test sets' references (390 words: 164 from SLURP-TN test, 226 from test-general), drafted with the D-16c rules; both test sets then have 0 Latin tokens. Listed in `outputs/lexicon/review-v1.1.tsv`; **reviewed and approved unchanged by the owner on 2026-11-22**. test-domain is frozen with v1.1 (`configs/data/test-domain.yaml`) | Leftover Latin would count as an error for every model; spelling words is not tuning (the entries apply to training text too) | Freezing with v1 (185 Latin tokens left in test-domain) |
| D-14c | 2026-11-22 | **test-domain storage (implements D-14b):** the test-general `Manifest` and `load_test_set` gain `layout: clips` (one utterance per parquet row, id = the audio file name, e.g. `16501-9`; reference = `text_column`, here `tun_transcription`) and `lexicon: {path, sha256}`; references are transliterated before the digest is taken, and loading refuses a changed parquet file, lexicon or digest. test-general's manifest is unchanged. `scripts/freeze_test_domain.py` writes `configs/data/test-domain.yaml` reproducibly. Any later lexicon change (e.g. D-10b) needs a re-freeze, logged as a new row | One verification path for both test sets; owner chose it | A separate test-domain loader |
| D-25a | 2026-11-22 | **Telephone channel (implements D-25):** a landline simulation in `tuncall.data.telephone`: 16 kHz → 8 kHz (soxr), 300–3400 Hz band (FFT), G.711 A-law 8-bit companding (continuous A-law curve), back to 16 kHz at the same length. No added noise and no seed, so it is deterministic. `scripts/benchmark_asr.py` applies it to any test set marked `channel: telephone` (D-15f). Owner chose both | A-law is Tunisia's landline standard; numpy + soxr only, same output on every machine; no noise keeps the column a pure channel effect | AMR-NB (needs an ffmpeg build with the encoder, output varies by build); both codecs as two columns; white noise at 20 dB SNR |
| D-15f | 2026-11-22 | **Benchmark over several test sets (implements D-15e):** the benchmark config lists `test_sets` (name → manifest + channel): test-general, test-domain and telephone (test-general through D-25a). Predictions are cached in `<out>/<test set>/<model>.jsonl`; `--test-sets` runs a subset, so Colab runs only the missing sets. The README gets a summary table (WER / CER per test set, sorted by test-general) and the full per-set tables. The Phase 1 test-general predictions are reused from MLflow and re-scored with the lexicon. The FarukSTT overlap check covers test-general and test-domain, with the lexicon applied to both sides (D-16c) | One command, one README block; no model re-run for test-general | One config per test set; re-running test-general |
| D-15g | 2026-11-22 | **Laptop batch-size fallback (amends D-15c):** `scripts/benchmark_asr.py --batch-size N` overrides the config, and `scripts/overnight_baselines.sh` runs each model at batch 4, retrying at 2 then 1 if the 8 GB laptop GPU runs out of memory. The batch size used is logged with every run. Models and datasets download to `HF_HOME` (an external drive on the laptop, set in `.env`); the script refuses to run if it isn't mounted | Batch size changes memory and speed, not transcripts (D-15c), apart from possible float rounding; Colab GPU runs kept failing. Owner chose it | Batch 2 for every model |
| D-16e | 2026-11-23 | **Dedupe exclusions (#38):** a train clip is never trained on if its normalized text (D-12b rule: lexicon, `normalize_arabic`, ≥ 4 words) appears in **any test or validation split** of any source. `scripts/dedupe_report.py` writes the ids to `configs/data/exclude.txt` (generated, one id per line), which `configs/data/train-mix.yaml` names with `exclude:`. First run: **49 clips** (46 LinTO train vs test-general, 1 SLURP-TN train vs test-domain, 2 SLURP-TN train vs its validation split). Sentences repeated only across or within train sets are kept (e.g. 7,546 repeated LinTO train texts, 1 LinTO/TEDxTN pair) | Keeps test scores and checkpoint selection free of leaked sentences; a generated file keeps the mix config readable and the list reproducible | Test sets only (validation leak would bias checkpoint choice); also dropping train-only duplicates (same sentence by different speakers is useful training data); the id list inline in train-mix.yaml |
| D-16f | 2026-11-23 | **Datasheet (#40, implements P-10):** `docs/datasheet.md` follows the Datasheets for Datasets questions with hand-written prose; its two tables (per source/split: utterances, hours, mean/max clip length, clips over 30 s, speakers, clips with Latin words, D-16e exclusions; and the training mix after exclusions) are rewritten between `<!-- name:start/end -->` markers by `scripts/datasheet.py` from the D-16b export. The D-12d noisy-label sources get their prose now and a "pending #39" table row until their export exists | One readable file, numbers from a script (8b.4), same marker mechanism as the README | A separate fully generated tables file; leaving the D-12d sources out until #39 |
| D-12h | 2026-11-23 | **Noisy-source preprocessing (#39, implements D-12d):** `scripts/prepare_noisy.py` runs on Colab per source: strips non-speech tags as D-12g (also TunSwitch's `<eps>`), drops clips left empty, **drops broken transcripts** (looping by the D-15d rule, or **> 25 characters per second**, both measured on `normalize_arabic` text because Deep Confessions is often fully diacritized), re-encodes audio as **16 kHz mono 16-bit FLAC** in ~300 MB parquet shards (`key, audio, text, duration`) and pushes **private** repos `mouaidMrz/tuncall-deep-confessions` and `mouaidMrz/tuncall-tunswitch-weak`; each card records the upstream (Deep Confessions Hub commit `73dcdff…`, TunSwitch `weakly_labeled_tn.zip` md5 `2316744…`) and the kept/dropped counts. The script also writes the D-16b text export, so dedupe and the datasheet cover them. Adapters `deep_confessions` and `tunswitch_weak` read the derived repos; they are registered sources but not in the core mix. Pre-flight on 200 real Deep Confessions clips: 2 dropped, both transcriber loops; normalized rate p99 17 chars/s. **Deep Confessions pushed 2026-11-23** at commit `364ea8516d0a109c36bd4f19b24a302f6df9d937`: 37,104 clips kept (174.4 h, 12.95 GB), 52 dropped (44 looping, 7 too dense, 1 empty); no text overlap with any test or other set; 1,225 clips over 30 s, longest 339 s. **TunSwitch weakly labelled pushed 2026-11-23** at commit `932da084fa55e1e33ca3b4e5c32d445ce1c973c1`: 121,104 clips kept (158.7 h, 11.3 GB in 38 shards), 3 dropped (1 looping, 2 too dense); no overlap with any test or validation split; longest 15 s. Its text export was rebuilt from the repo's `key`/`text`/`duration` columns (identical to the script's export) | Lossless audio keeps the ablation about labels, not compression; looping transcripts teach looping; ~68 MB per audio hour (≈ 12 + 11 GB to download at home) | Opus 32 kbps (~5x smaller, lossy); keeping every clip; rate on raw text (drops ~1% good diacritized clips) |
| D-21b | 2026-11-23 | **Fine-tuning method (closes D-21): LoRA on the laptop RTX 4070** with `peft`, through the **HF `Seq2SeqTrainer`** (new deps `peft`, `accelerate`). First run (`configs/phase3/lora.yaml`): rank 32, alpha 64, dropout 0.05 on `q/k/v/out_proj, fc1, fc2` of encoder and decoder; lr 1e-4, 500 warm-up steps, linear decay; effective batch 32 (8 × 4 accumulation); bf16; gradient checkpointing; 3 epochs; ~~dev pass every 1,000 steps~~ (every 500, D-21e); best + latest checkpoint kept (S-01). Trainer logs go to MLflow through a `Tracker` callback (`report_to: none`). Owner chose all | Fits 8 GB, so every run stays on the laptop (B-01c); the adapter is small; the trainer brings checkpoint/resume, accumulation and mixed precision | Full fine-tune on Colab T4 (every run on Colab); frozen encoder + full decoder; own PyTorch loop |
| D-21c | 2026-11-23 | **Training data feed and cleaning (closes D-10c):** `scripts/prepare_asr_data.py` decodes every train/dev clip once into a local cache under `${HF_HOME}/tuncall-cache/phase3` (one 16 kHz int16 file + `index.jsonl`, ~15 GB), read in random order through a memory map. Targets = D-10a lexicon transliteration with **harakat stripped**; **clips over 30 s are dropped**, as are clips left with no text. All mix weights must be 1.0 until weighting is decided | True shuffling each epoch and exact resume; diacritics are scored away anyway and only some sources have them; splitting long clips would need word timings we don't have | Streaming with a shuffle buffer; keeping harakat; splitting long clips |
| D-21d | 2026-11-23 | **Scoring fine-tuned models:** a benchmark model entry may add `adapter: <local dir>`; `asr.transcribe.load` merges that LoRA adapter into the base weights (`merge_and_unload`) before decoding, and the adapter's sha256 is logged with the run. `configs/phase3/benchmark.yaml` (base model, FarukSTT, LoRA models; same test sets, decoding and scoring as Phase 1, cached baseline predictions reused) writes the Phase 3 ablation table into its own README block (`phase3`). Owner chose all | Adapters stay local (111 MB, over the upload limit); merged weights are what serving runs, so the score describes the shipped model; accuracy is the same either way up to fp16 rounding | Hub repo@revision for adapters; keeping the adapter unmerged; LoRA rows in the baseline table |
| D-21e | 2026-11-24 | **Checkpoint and dev pass every 500 steps** (was 1,000 in D-21b; `eval_steps` = `save_steps` = 500 in `configs/phase3/lora.yaml`). The first run resumes from `checkpoint-1000` with the new interval: the trainer restores intervals from the checkpoint on resume, so the `IntervalsFromConfig` callback in `asr/train.py` re-applies the config's. Owner chose this | The first run hung after its step-1000 checkpoint (GPU wait, likely VRAM shared with the desktop); at ~19.6 s/step a stop lost up to ~5.5 h, now ~2.7 h. Saves stay on dev-pass steps, so the trainer's built-in best-checkpoint tracking keeps working. Costs ~9 more dev passes (~16 min each, ~+2.5 h) | Keeping 1,000; saving every 250 with a dev pass every 1,000 (needs our own best-checkpoint logic) |
| D-16g | 2026-11-24 | **Downloads retry on network errors:** every Hub download of a source or test set goes through `tuncall.data.hub.retrying`: wait 30 s, doubling up to 10 min between tries, give up after 12 h. 4xx answers other than 408/429 (wrong repo, revision, file or token) are raised at once. Finished and partial files are kept by the Hub cache, so a retry fetches only what is missing. Owner chose the 12 h limit | Overnight downloads (N-01) must survive a dropped connection without someone rerunning them | Retrying forever; giving up after 1 h; manual reruns |
| D-17a | 2026-11-23 | **Dev set (closes D-17):** LinTO has no validation split, so **500 LinTO train clips are held out by whole recording** (`<subset>/<file>`, taken in sha256 order of the recording name; `scripts/linto_dev_holdout.py` → `configs/data/dev-linto.txt`, never trained on) + **SLURP-TN validation** + **TEDxTN validation** (~1,800 clips). Decoded during training with **beam 5** as the benchmark (D-26) and scored with its normalization; the checkpoint with the lowest dev WER is kept. Owner chose all | Covers test-general's style (LinTO) and task-oriented speech; dev numbers in the benchmark's own decoding | Only the sources' validation splits (nothing LinTO-like); greedy dev decoding |
| D-83b | 2026-11-23 | **CPU smoke test (implements D-83a):** `tests/test_asr_train.py` trains a LoRA on a tiny randomly initialised Whisper built in the test from `openai/whisper-tiny`'s config, tokenizer and generation settings (pinned sha, no weights downloaded) with four synthetic clips: train → beam-search eval → checkpoint → resume, in plain `pytest`, so CI runs it | Checks the whole training path in seconds. `hf-internal-testing`'s tiny random Whisper was the first pick, but its config doesn't match its tokenizer (vocabulary of 50,257 vs Arabic token ids above 50,300) | Real `openai/whisper-tiny` weights (150 MB per CI run); skipping |
| P-11 | 2026-11-26 | **Phase 3 ablations deferred until the rest of the project is done:** Phase 3 closes with the first LoRA (`configs/phase3/lora.yaml`) and a model card draft; the ablation table is no longer an exit criterion. Deferred, to revisit if time allows: the D-12d with/without noisy-sources run (Deep Confessions, TunSwitch weakly labelled), telephone-band augmentation, LoRA rank, and more epochs (D-27). D-12d still holds: the noisy sources join the mix only if a with/without run shows a test WER gain. Owner chose this | The first LoRA already beats FarukSTT on WER on all three test sets and meets the test-general targets; each ablation takes the laptop GPU for 2 to 7 days | Running the D-12d ablation before Phase 4; dropping the ablations |
| D-21f | 2026-11-26 | **Model card draft (Phase 3 exit, P-11):** `docs/model-card.md`, hand-written Markdown next to the datasheet. Results are quoted from the README's generated "Fine-tuned ASR" table, with the command that produces them; it covers the base model, LoRA setup, training data and cleaning, test sets, results, comparison caveats (D-13a speaker overlap, D-12b FarukSTT contamination, simulated telephone channel), limitations and licensing status. It becomes a Hugging Face card only if released (P-04) | No new code; the generated README table stays the single source for the numbers | Hugging Face card with a results block written by the benchmark script |

**Implications of D-12:**
- test-general is small (~1.3 h), so every WER/CER on it is reported with bootstrap confidence intervals (D-73).
- FarukSTT's training data has unknown sources and may include LinTO test audio. Check for overlap where possible and state the risk next to any test-general comparison. The domain test set (our own recordings) is the uncontaminated headline comparison.
- Model cards must credit LinTO (CC BY 4.0) and the sources it bundles, as their licenses require.

**Implications of D-87:** ablation sweeps need a small script (e.g. generate configs or loop over overrides), and some duplication between configs is accepted. Keep shared defaults in a base file to limit it.

**Implications of B-04c:** a public model trained partly on a not-yet-public dataset can't be fully reproduced until the dataset is released, so the model card must say so. Model cards must credit every training source as its license requires (e.g. CC BY 4.0 attribution for LinTO), and the license of the starting checkpoint must allow redistribution (Whisper large-v3-turbo is MIT, D-21a). Check both before the first public model.
| P-12 | 2026-11-26 | **Phase 3 closed:** PR #47 merged (LoRA pipeline, benchmark rows, model card draft); Phase 4 starts from `main` | Exit criteria met under P-11 | Branching Phase 4 off the open PR |
| D-24 | 2026-11-26 | **Batch only in v1.** Phase 4 builds one function and one script: audio file in, `CallRecord` out. No streaming; the API and job queue stay in Phase 6 | Nothing in Phases 4–5 needs streaming; streaming Whisper is a project of its own | Streaming ASR in v1 |
| D-13b | 2026-11-26 | **Phase 4 test material = simulated conversations** (amends the Phase 4 exit criterion "test calls"): two-speaker recordings stitched from real TEDxTN clips, with talk = speaker (the clip file names carry the talk title and speaker; one talk has one speaker). Recipe: 2 speakers from different talks; each turn is 1–3 *consecutive* clips of one talk; ~2 min per conversation; pauses 0.2–1.0 s; ~10% of turn changes overlap by up to 0.5 s; fixed seed. **Dev** set from TEDxTN validation (5 talks; used to tune pipeline settings), **frozen test** set from TEDxTN test, ~40 conversations each (numbers adjusted once the test split's talk count is known). Each comes in a clean and a telephone (D-25a) version. What is frozen is a committed manifest TSV (clip, start time, speaker per conversation) plus the pinned TEDxTN revision; audio is rebuilt from code, and its hash is recorded like the other test sets. Results always say "simulated". ADR 0008 | No real Tunisian call audio exists (D-08v2); of the held-out sources only TEDxTN identifies speakers (LinTO, SLURP-TN: no ids; Omnilingual has ids but is in the training mix). Exact reference labels for free. Known bias: DER looks better than on real calls (each speaker keeps their own microphone and room, no backchannels, stage speech not dialogue) | Hand-labelling 5–10 real talk shows or podcasts (hours of owner labelling, unclear licensing; can become a later column); an English public diarization benchmark such as VoxConverse (not Tunisian; can become a later DER-only column); clips without speaker ids (labels could be wrong) |
| D-23 | 2026-11-26 | **Diarization = pyannote `speaker-diarization-community-1`** (pyannote.audio 4.x), used off the shelf, no fine-tuning in Phase 4. Gated on the Hub: the owner accepts its terms once; it reads `HF_TOKEN`. Headline rows pass `num_speakers=2` (a support call is two people); a second row lets it estimate the count. `pyannote.audio` goes in the `cpu`/`gpu` extras next to peft (it needs torch; torchaudio/torchcodec follow the same CPU/CUDA indexes) | Standard open tool, fits 8 GB VRAM, handles overlap, ships `pyannote.metrics` | NVIDIA NeMo Sortformer (huge dependency, ≤4 speakers); WhisperX (needs the LoRA converted to CTranslate2, breaks D-22a's same-code property) |
| D-23a | 2026-11-26 | **Diarize first, then transcribe each turn** with `asr.transcribe` (turns over 30 s use Transformers' long-form decoding). **Turn-level times only:** `words[]` is left out of the schema until a later phase needs it | Each text piece belongs to one speaker by construction; fine-tuned Whisper word timestamps are unreliable and no Darija/code-switch aligner exists; nothing in Phase 4 scores word times | Transcribe the whole recording then assign words to speakers by timestamp; forced alignment with an Arabic wav2vec2 model |
| D-23b | 2026-11-26 | **Pipeline implementation (implements D-23, D-23a, D-24, #51):** `pyannote.audio` 4.1 in both torch extras, with `torchaudio`/`torchcodec` pinned to the same CPU/CUDA indexes as torch (torchaudio stops at 2.11 on them); diarization revision pinned in `configs/phase4/pipeline.yaml`. `tuncall.diarize` returns pyannote's overlap-aware regions (scored for DER) and its exclusive turns with consecutive same-speaker turns merged (what gets transcribed); speakers are renamed `S1`, `S2`, … by first speech. `asr.transcribe` batches clips up to 30 s as before and decodes each longer clip alone with Transformers' long-form decoding (attention mask + timestamps), so ≤ 30 s benchmark decoding is unchanged and no clip's text depends on its batch or the batch size (amended 2026-11-27: a batch holding one long clip used to switch every clip in it to long-form). `ModelRef` moved to `tuncall.asr` (shared by the benchmark and the pipeline). `CallRecord.meta` also records `diarization_model_version`, since speaker labels come from that model. Entry point: `scripts/run_pipeline.py` | Merging needs no threshold (nothing to tune before dev numbers exist); the record stays traceable | Transcribing pyannote's raw overlapping regions (overlap transcribed twice); a gap threshold for merging |
| D-55 | 2026-11-26 | **`CallRecord` is a Pydantic model** in `src/tuncall/record.py`, grown one phase at a time: Phase 4 adds only call info, segments (start, end, speaker, text, model versions) and meta. Speakers are anonymous (`S1`, `S2`, …) with role always `unknown`; agent/customer is revisited in Phase 5 | Pydantic is already used for configs (D-87); no call data exists to learn roles from | JSON Schema; Protobuf; defining every §4 field up front |
| D-70b | 2026-11-26 | **Phase 4 metrics:** DER (`pyannote.metrics`, 0.25 s collar), **cpWER** (our own few lines over `tuncall.eval`'s normalizer and jiwer: with 2 speakers there are only two matchings) and plain WER/CER, all with D-73 bootstrap CIs. Rows, all with the same pyannote diarization: our LoRA, base Whisper large-v3-turbo, FarukSTT, and an **oracle** row (our LoRA on the true turns) that separates ASR errors from diarization errors; each × clean/telephone × known/estimated speaker count. The §2 targets are set from these numbers. Code: `src/tuncall/data/conversations.py`, `src/tuncall/diarize.py`, `src/tuncall/pipeline.py`, `scripts/build_conversations.py`, `scripts/benchmark_pipeline.py`, `configs/phase4/` | Plain WER ignores who said what; the oracle row shows where errors come from | meeteval (extra dependency for one formula); WER only |
| D-70c | 2026-11-26 | **Pipeline benchmark implementation (implements D-70b, #52):** `scripts/benchmark_pipeline.py --set dev|test` + `configs/phase4/benchmark.yaml`. pyannote runs once per channel × speaker count and every ASR model transcribes those same turns; everything is cached under `outputs/phase4/<set>/`. Each cache file has a `.key.json` next to it (diarization: revision + speaker count; ASR: model, decoding settings and the sha256 of the diarization its turns came from), and a file whose key does not match the config is recomputed, so stale results are never mixed in. `batch_size_by_model` overrides the batch size per model (FarukSTT: 1, since large-v3 with 5 beams × 4 does not fit in the laptop's 8 GB); batch size changes speed, not transcripts. **DER is scored against the placed clips** (not whole turns, whose 0.2–1.0 s inner pauses are silence) over the whole conversation, 0.25 s collar (pyannote's collar is the total width). **cpWER** tries every matching of hypothesis to reference speakers, padding the smaller side with empty speakers, so an extra estimated speaker's words are insertions and a missed one's are deletions. WER/CER join each conversation's turns in time order and ignore speakers. CIs resample conversations. One MLflow run per `--set` call (experiment `phase4-pipeline`). Only a complete, unlimited run on `readme_set` (test) writes the README `phase4` block | Turns would charge pyannote for correctly finding silence; one diarization shared by all ASR rows keeps them comparable | Scoring DER against whole turns; cpWER over a fixed 2×2 matching only (breaks for estimated counts) |
| D-13c | 2026-11-26 | **Simulated conversation sets (implements D-13b, #49):** TEDxTN test has 6 talks (842 clips, ~75 min) and validation 5 (731 clips, ~68 min), too little for 40 × 2 min, so **each clip is used at most once** and the count follows from the audio: **dev 34 conversations (1.20 h, 10 talk pairs), frozen test 36 (1.29 h, 13 talk pairs)**, each 120–146 s. Each conversation pairs the two talks with the most audio left; clips are taken in talk order; clips inside a turn are also 0.2–1.0 s apart; overlapping clips are summed. Seed 0. Frozen files: `configs/data/conversations-{dev,test}.tsv` (conversation, clip, start, speaker) and `.yaml` (TEDxTN revision from `train-mix.yaml`, lexicon sha256, TSV sha256, sha256 of the rebuilt clean audio); `load_conversations` refuses any mismatch. References get the D-10a lexicon like test-domain (D-14b). Code: `src/tuncall/data/conversations.py`, `scripts/build_conversations.py` (rerun reproduces both files byte for byte). Owner chose no reuse | Conversations share no audio, so bootstrap CIs over conversations stay honest | 40 shorter (~1.5 min) conversations; 40 × 2 min reusing clips (shared audio, CIs too narrow) |
| P-13 | 2026-11-27 | **Phase 4 closed; diarization targets set (P-05 rule):** the targets are the first pipeline's frozen-test numbers (pyannote community-1, first LoRA, 2 speakers known) rounded up to the next whole percent: clean DER ≤ 11%, cpWER ≤ 35%; telephone DER ≤ 21%, cpWER ≤ 63%. Test run once, 2026-11-27 (`scripts/benchmark_pipeline.py --set test`). Findings: the LoRA beats FarukSTT on cpWER (clean 34.8 vs 37.5, telephone 62.5 vs 83.6) and FarukSTT saw none of the conversation clips (D-12b: 0/723); base turbo loops on many turns (cpWER > 200%); diarization costs the LoRA 8 points of cpWER on clean (oracle 26.5%); on telephone pyannote's speaker-count estimate is unreliable (DER 28.5% estimated vs 20.3% known), which matters because D-23 assumes 2 speakers | No earlier diarization baseline exists to set a margin from; the targets guard against regression, as for test-general (P-05a) | A margin below the baseline (no evidence for how much is reachable); leaving them TBD |
| P-14 | 2026-11-27 | **Phase 5 plan (ADR 0009, `docs/phase5-plan.md`):** exit criterion = a comparison of four contenders on intent, entities, sentiment and speaker roles (quality, speed, cost), with the chosen local models wired into the pipeline. Work goes in four issues/PRs in order: data → prompted rows → training → benchmark + pipeline. The §2 NLP targets are set from the one test run (P-05 rule, as P-13). Summaries are out (D-33a) | No call data exists (D-08v2); each criterion is checkable | Phase 5 with summaries scored; one big PR |
| P-15 | 2026-11-28 | **Phase 5 closed; NLP targets set (P-05 rule, as P-13):** the targets are the shipped models' frozen-test numbers rounded down to the whole percent: intent macro-F1 ≥ 62%, entity F1 ≥ 67% (gold text), sentiment macro-F1 ≥ 97%, role accuracy on shuffled calls ≥ 99%. Test run once, 2026-11-28 (`scripts/benchmark_nlp.py --set test`), during the owner's unattended overnight run. Findings: Qwen beats the encoder on intent (62.5 vs 56.6) and entities (67.3 vs 64.1) at ~400–1000x the latency; the encoder is slightly better on sentiment (97.4 vs 96.5); both reach 100% on roles, so the synthetic calls cannot separate them. ASR errors cost entities ~25 F1 points (67.3 → 40.6) but intent under 2 | Higher is better, so rounding down keeps the targets met by what ships | Rounding to the nearest percent; targets on ASR-transcript input |
| D-30a | 2026-11-27 | **Label sets:** intent and entities = SLURP-TN's own labels as they are (21 intents, 33 entity types in train; the intent labels are voice-assistant commands); sentiment = TSAC positive/negative; roles = agent/customer | The only labelled Tunisian data that exists (search of 2026-11-27); no taxonomy work | A telecom/bank taxonomy (no data to label with it) |
| D-31a | 2026-11-27 | **No manual labelling.** Roles come from about 200 Darija support calls **written by Gemini (free tier)** with every line marked agent/customer, so the answers are true by construction; fixed prompt and seed, replies cached and committed; split 100 train / 30 validation / 70 frozen test (hashed). TSAC's Arabizi train comments are converted to Arabic script by Gemini (cached). The owner spot-checks about 20 calls and 50 conversions. Synthetic *text* is allowed; D-08v2 rejected synthetic *speech* only | Owner wanted roles judged against flagship-model data; writing calls with known roles gives real right answers instead of one model's guesses | Roles left `unknown`; an LLM guessing roles on unlabelled text; LLM-written calls labelled for every task (owner review hours) |
| D-32a | 2026-11-27 | **Contenders:** (a) Llama 3.3 70B on Groq's free tier (headline rival, known size) and Gemini 2.5 Flash on its free tier (ceiling), both prompted only; (b) the best on validation of MARBERTv2 / CAMeLBERT-DA / TunBERT (TunBERT dropped if loading it takes over an hour), one fine-tune per task; (c) Qwen3 4B Instruct with 4-bit LoRA, one LoRA per task. Both LLM rows are always computed; which go into public write-ups is decided later | Owner wants a rival weaker at Darija but with a published size ("same results at 1/17 the size"); Gemini's size is unpublished, so it is the ceiling row; no paid API budget | A paid API; a local 7B as the "large" LLM; Gemini as the only rival |
| D-32b | 2026-11-27 | **Prompting protocol:** one fixed prompt per task (label list, one train example per label, JSON output), written once, checked on validation and never edited after seeing test; invalid JSON counts as wrong, with no retry. Model ids pinned in config; every raw reply cached by (model, prompt hash, input). One `openai` client talks to Gemini and Groq through their OpenAI-compatible endpoints (`GEMINI_API_KEY`, `GROQ_API_KEY`); `bitsandbytes` joins the torch extras for 4-bit Qwen | Reproducible scores from cached replies even after free models are retired; one small dependency | Provider SDKs (two dependencies); retries on bad JSON |
| D-33a | 2026-11-27 | **Summaries move out of Phase 5 to Phase 7**, together with the LLM-as-judge question (D-72) | No Tunisian summary data exists and SLURP-TN sentences are one-line commands | LLM summaries shown unscored; owner writing about 30 reference summaries |
| D-34a | 2026-11-27 | **Text convention for NLP:** gold text and every entity value go through the D-10a lexicon + harakat stripping (`asr.cache.target_text`) before training and scoring, so gold text looks like our ASR's output. Entity markup is parsed before transliteration | Models trained on Latin `mail` would never see the `مايل` our ASR writes | Training on raw SLURP-TN text |
| D-55a | 2026-11-27 | **`CallRecord` Phase 5 fields** (amends D-55's roles): per segment intent, entities {type, value} and sentiment; per speaker a `role` guess (agent/customer); `nlp_model_versions`. Per task, the shipped model is the **local** contender (encoder or Qwen LoRA) with the best validation score, the faster one if within 1 point; the API models never ship. The intent field keeps voice-assistant labels, and the model card says so | The pipeline must run offline and reproducibly; validation keeps test honest | API models in the pipeline; leaving intent out until real call intents exist |
| D-70d | 2026-11-27 | **Phase 5 metrics:** intent macro-F1 + accuracy; entity F1 over (type, value) pairs after `normalize_arabic`, positions ignored; sentiment macro-F1; role accuracy on plain and line-shuffled calls; D-73 bootstrap CIs over the scored unit. SLURP-TN tasks are scored on gold text **and** on our LoRA's transcripts of the test audio (the gap = cost of ASR errors). Columns: ms per input (local, laptop GPU), wall-clock per input (APIs, network included), parameter count, $ (0 for all, plus the paid-tier price per 1,000 inputs from the pricing pages on the run date). TSAC test is scored only on comments originally in Arabic script. Stated bias: Gemini wrote the calls, so its role score has a home advantage | Pair-based entity F1 works on ASR text where positions shift; shuffling stops "first speaker = agent" from scoring | Span-exact entity F1; gold-only scoring |
| D-32c | 2026-11-27 | **Model ids replaced before any run (amends D-32a, D-31a):** Llama 3.3 70B is gone from Groq (`model_not_found`) and Gemini 2.5 Flash is closed to new keys, both checked 2026-11-27. The known-size rival is **`openai/gpt-oss-120b` on Groq** (117B open weights, reasoning effort low) and the Gemini model is **`gemini-3.5-flash`**, used for the ceiling row, the synthetic calls and the Arabizi conversion. Arabizi conversion sends **25 comments per request** (numbered list in, JSON list out); a reply with the wrong count is retried one comment at a time. Groq free tier: 1,000 requests/day and 8,000 tokens/min per model | The pinned models no longer answer; gpt-oss-120b keeps a published size for the size claim; batching keeps ~6,400 conversions within a few free-tier days | Qwen3.8 27B or ALLaM 2 7B on Groq (smaller or no size claim); gemini-3.8-flash (overloaded when tested); one comment per request (weeks of free-tier quota) |
| D-31c | 2026-11-27 | **Claude Sonnet (`claude-sonnet-5-5`) makes the Phase 5 data instead of Gemini (amends D-31a, D-32c):** Gemini's free tier turned out to be **20 requests per day per model** (`gemini-3.5-flash` is also served as `gemini-3.6-flash`, so the id is not a pin), too few for ~450 data requests, and Groq's models wrote visibly worse Darija in a side-by-side sample (Moroccan words, garbled conversions). The owner chose Claude on their paid plan, with Sonnet to save usage. The scripts write the work lists (`outputs/phase5/claude/*-todo.jsonl`, same fixed prompts and seed) and read the replies back from files (`provider: claude` in `configs/phase5/data.yaml`), then check, split and hash them as before. A pilot (50 calls, 523 comments, ~95k tokens each) measured cost; the owner then chose **all 200 calls but only 2,523 of the 6,125 Arabizi comments**: the pilot's 523 (TSAC's first ids, all positive) plus 2,000 drawn with seed 0 so the total matches the pool's sentiment mix (1,454 positive / 1,069 negative), ids in `configs/data/tsac-arabizi-ids.txt`. Result: 2,504 converted (19 were emojis or links only); 200 valid calls, split 100/30/70. Call lines may hold digits (phone numbers) but no Latin letters; 9 pilot lines that spelled emails, codes or sizes in Latin letters were respelled by hand. TSAC train is then 7,636 comments (2,440 converted). No contender wrote the data, so no row has a home advantage | Free tier too small; owner has a paid Claude plan; quality over Groq | Gemini at 20/day (3+ weeks); bigger Gemini batches (still days); paid Gemini; Groq models |
| D-32d | 2026-11-27 | **The Gemini ceiling row is dropped (amends D-32a, D-70d):** thousands of single-input requests cannot run at 20 per day. The prompted-LLM row is `openai/gpt-oss-120b` on Groq only. The home-advantage caveat of D-70d no longer applies (D-31c) | Owner's choice | Gemini on roles only (~a week); batched Gemini inputs (breaks the same-prompt rule) |
| D-31b | 2026-11-27 | **Phase 5 data implementation (implements D-31a, D-34a, #57):** TSAC is read from the Hub's parquet conversion (`refs/convert/parquet` commit `dea79d1`, of main `80e5de3`). **971 TSAC train comments are word-for-word copies of a test comment; they are dropped from train and validation.** Repeats inside train are kept. Validation = 10% of each sentiment of what remains, seed 0, ids in `configs/data/tsac-validation.txt` (1,269 ids). At load time, matching is also done after `target_text` + casefolding: train and validation drop any comment matching test, and train drops any comment matching validation (TSAC repeats comments, 167 train rows shared a validation text), leaving 1,254 validation comments, 569 in Arabic script. A comment is "in Arabic script" when it has more Arabic letters than Latin ones; only those are scored, and only the others are sent to Gemini. Converted comments: `configs/data/tsac-arabizi.tsv` + `.yaml` (sha256, model, prompt hash, failed count, `complete`); loading refuses an unfinished or edited file. Synthetic calls: domain in turn (telecom, bank, e-commerce), scenario from 8 per domain and line count 6–20 drawn with seed 0; a reply is asked again (up to 3 times) if it is not JSON, lacks either role or has a non-Arabic line; `configs/data/synthetic-calls.jsonl` + `.yaml` (split, sha256, checked on load); the split is drawn over the 200 planned ids, so a failed call leaves a gap instead of moving the others. Code: `src/tuncall/nlp/{data,llm}.py`, `scripts/transliterate_tsac.py`, `scripts/make_synthetic_calls.py`, `configs/phase5/data.yaml` | Memorized test comments would inflate the sentiment score; the stratified 10% keeps ~11,400 comments for training | Keeping TSAC as published (inflated test); also deduplicating inside train; a validation set the size of test's Arabic part |
| D-32e | 2026-11-27 | **The prompted-LLM rival row is dropped (amends D-32a, D-32b, D-32d, D-70d):** Phase 5 compares the two local contenders only (best encoder vs Qwen3 4B LoRA). Step 2 (#58) shrinks to what they need: the JSON output parsers, the Phase 5 metrics with bootstrap CIs, and the plain/shuffled role inputs. The cached `openai` client stays for data generation only | Groq's free tier for `openai/gpt-oss-120b` allows 200,000 tokens per day and does not cache the fixed prompt (checked 2026-11-27): ~1.6M tokens for validation and ~4.5M for test meant about a month of daily runs; the row never ships (D-55a) | Paid Groq tier (~$1–2); free tier on a validation subsample; free tier in full (~1 month) |
| D-32f | 2026-11-27 | **Phase 5 training settings (implements D-32a, #59):** standard settings, no search, the same for every task. **Encoders** (MARBERTv2 `fe88db9`, CAMeLBERT-DA `231698e`; **TunBERT dropped**: its only Hub copy runs custom code and is already fine-tuned on TSAC, possibly on its test comments): lr 2e-5, batch 32, up to 10 epochs, the epoch with the best validation score kept (macro-F1; pair F1 for entities; role accuracy for roles), 128 tokens. Entities are BIO tags built by finding each gold value as words in the text. **Roles (encoder):** every line is labelled agent/customer, and a speaker gets the role its lines lean to (mean probability), so shuffling cannot change its score. **Qwen3 4B Instruct** (`Qwen/Qwen3-4B-Instruct-2507` `cdbee75`), 4-bit NF4 + LoRA r 16 / alpha 32 on all attention and MLP projections, lr 2e-4, effective batch 16, 3 epochs, the last kept; loss on the answer only; greedy decoding; each role training call is used twice, as written and line-shuffled (seed 0). `bitsandbytes` joins the torch extras (D-32b). Code: `nlp/{tasks,encoder,qwen}.py`, `scripts/train_nlp.py`, `configs/phase5/{encoder,qwen}.yaml` | Owner's choice: a fair, cheap comparison where both contenders get the same treatment; per-line roles give ~1,300 training examples instead of ~200 | A learning-rate search (~3x GPU time); one example per speaker for the encoder |
| D-55b | 2026-11-27 | **Phase 5 benchmark and pipeline implementation (implements D-55a, D-70d, #60):** `nlp/predict.py` runs the trained models for both the benchmark and the pipeline (encoders in bf16 on the GPU; Qwen as one 4-bit base with the four adapters switched per task, each adapter saving the label list its prompt names). `CallRecord` segments gain `intent`, `entities[] {type, value}`, `sentiment` and a `role` (agent/customer/unknown) that holds the speaker's guess; `meta.nlp_model_versions` maps task to model id@revision+path. Each speaker's role is guessed on its own, so a call can get two customers (no one-agent constraint). The pipeline feeds the NLP models `target_text(text_raw)` (D-34a); a speaker the role model gives no role keeps `unknown`. `scripts/benchmark_nlp.py --set dev|test`: ms per input after a warm-up batch (role: per call); the ASR-transcript input is the Phase 1 test-domain output of our LoRA ASR, put through `target_text`. The D-55a shipping rule compares intent macro-F1, entity pair F1, sentiment macro-F1 and role accuracy **on shuffled lines** (the plain order is a free answer). `configs/phase5/pipeline.yaml` is the new default of `scripts/run_pipeline.py`. Role trains at batch 1 × 16 accumulation (`task_trainer`) and the other Qwen tasks at 2 × 8 (effective batch 16 throughout; batch 4 ran out of 8 GB). Known limit: like training, a turn is cut at 128 encoder tokens (1,536 for Qwen), so the end of a long real-call turn is not read | Unattended overnight run (owner asleep, asked for the recommended option when in doubt); every choice above is reversible | A one-agent-one-customer constraint per call; plain-order role accuracy for the shipping rule; fp32 encoder inference |
| P-16 | 2026-11-28 | **Phase 6 exit criterion** (replaces "Deployed demo; load/latency numbers"): (1) `docker compose up` on a machine with an 8 GB NVIDIA GPU runs the whole stack (upload → queue → CallRecord in the dashboard); (2) API and dashboard images built by CI and pushed to GHCR; (3) README "Serving" block (latency per stage, load, cost per hour) from a script; (4) §2 System targets set from that run (P-05 rule); ~~(5) demo video~~ (moved to Phase 8, P-19). Public live demo and HF weights → Phase 8 | Deploy locally now, but nothing may block a public deployment by the end of the phases (owner, Q2) | Public demo in Phase 6 |
| D-61a / D-86a | 2026-11-28 | **Deployment = local Docker Compose** on the laptop, which is the reference machine for all numbers. Public live demo moved to Phase 8, after the license review (P-04a). The project must be ship-ready by the end of the phases: config via files and env vars, images from a registry, no weights in images, auth added later | No budget for a GPU host (B-01); licenses not yet reviewed | Free CPU HF Space with reduced pipeline; paid GPU (ZeroGPU / rented, breaks B-01) |
| D-54a | 2026-11-28 | **No auth**, single user, one local instance (P-06). Compose publishes the API on **`127.0.0.1` only**; exposing it is a Phase 8 change together with auth | Local only, one user | Login in Phase 6 |
| D-50a | 2026-11-28 | **API = FastAPI** | Reuses the `CallRecord` Pydantic model: one schema, one language | NestJS (schema in two languages) |
| D-52a | 2026-11-28 | **One GPU worker process** loads all models once (`pipeline.load_models`), takes one call at a time and runs `pipeline.process`. The API process never imports torch | All shipped models fit together in 8 GB; one GPU, one call at a time | Triton / vLLM / BentoML model servers |
| D-53a | 2026-11-28 | **PostgreSQL** | Concurrent API + worker, JSONB, and the queue (D-51a) in one service; needed later anyway (Phase 7) | SQLite |
| D-51a | 2026-11-28 | **Postgres is the job queue**: `calls.status`, the worker claims with `SELECT … FOR UPDATE SKIP LOCKED` | One less service; the queue state is the call state | Redis + RQ / Arq / Celery |
| D-22b | 2026-11-28 | **Serving keeps HF Transformers** (the engine the README numbers come from). A faster engine (faster-whisper, CTranslate2, merged LoRA) is a later experiment and must pass the benchmark before it ships | Served numbers must match the benchmarked model | Switching engines in Phase 6 |
| D-55c | 2026-11-28 | **Call status model** (§11): a Call has `status` ∈ queued / processing / done / failed, an attempt count and at most one CallRecord. No "Job" concept; reprocessing a call with a new model is not in Phase 6 | Simplest model that covers upload → result | Separate Job entity |
| D-55d | 2026-11-28 | **Crash recovery = lease**: a claim sets `claimed_at` and counts as an attempt; any worker may reclaim a `processing` call whose lease is older than a timeout (≈ 3× the expected time for a 30-minute call). After **2 attempts** → `failed` with the error message | Correct with any number of workers, unlike a reset at startup | Reset stuck rows at worker startup (only safe with one worker) |
| D-50b | 2026-11-28 | **API shape, always async**: `POST /calls` (multipart file + optional `num_speakers`, default 2; pyannote's count estimate is unreliable on telephone, P-13) → `202 {call_id}`; `GET /calls`; `GET /calls/{id}` (status + CallRecord when done); `GET /calls/{id}/audio`; `DELETE /calls/{id}`; `GET /health`. The dashboard polls every few seconds | One path for short and long calls; polling is enough for one user | Sync endpoint; WebSockets |
| D-50c | 2026-11-28 | **Audio input:** ffmpeg in the worker image, so M4A/AAC phone formats work as well as WAV/FLAC/OGG/MP3; **max 30 minutes** per call | Phones record M4A/AAC; soundfile cannot read them | soundfile formats only |
| D-50d | 2026-11-28 | **Audio storage:** uploads go to a Docker volume, the path in the DB; kept until the call is deleted, no automatic expiry | Local, single user | Expiry / object storage |
| D-80f | 2026-11-28 | **Fine-tuned weights** (~1.6 GB) are **mounted from the local `checkpoints/`** (paths in `configs/phase5/pipeline.yaml`). Published to the HF Hub in Phase 8 after the license review (overnight upload, N-01). Images never contain weights; base models download by pinned revision (pyannote needs `HF_TOKEN`) | ~5 h upload at 0.68 Mbps; licenses not yet reviewed (P-04a) | Private HF upload now |
| D-82a | 2026-11-28 | **Containers:** Compose with `db` (Postgres), `api` (FastAPI, also serves the built dashboard), `worker` (CUDA image, GPU via NVIDIA Container Toolkit). Built locally for development; GitHub Actions builds and pushes to **GHCR** on `main`, so nothing large is uploaded from home. If the worker image does not fit the runner disk, its build becomes a manual workflow | Ship-ready images without uploading from home | Kubernetes; pushing images from home |
| D-03b | 2026-11-28 | **One package, new `serve` extra** (fastapi, uvicorn, psycopg, python-multipart). API code imports only `record.py` + the DB module, never torch. API image: `--extra serve`; worker image: `--extra serve --extra gpu` | Keeps the single-package layout (D-03a) | uv workspace split |
| D-53b | 2026-11-28 | **DB code:** psycopg 3 + plain SQL; CallRecord stored as **JSONB**, validated by the Pydantic model in and out; numbered `.sql` migrations applied at startup | One table; no ORM needed | SQLAlchemy + Alembic |
| D-60a | 2026-11-28 | **Dashboard:** React + Vite + TypeScript + Tailwind in `web/`. Three screens: upload, call list with status, call view (transcript by speaker with timestamps, each speaker's role guess, each segment's intent / entities / sentiment, audio playback that jumps to a segment). Search and analytics are Phase 7. UI text in English; transcript shown **right-to-left** (D-10) | Owner knows React; a real product UI | Gradio / Streamlit |
| D-85a | 2026-11-28 | **Observability in Phase 6:** the per-stage timings in `CallRecord.meta.processing_ms_by_stage`, structured (JSON) logs, and `GET /health`. Prometheus + Grafana → Phase 8 | Enough for one local user | Full metrics stack now |
| D-87b | 2026-11-28 | **Serving config:** `configs/phase6/serve.yaml` (YAML + Pydantic, D-87) points at the pipeline config and sets limits, storage path and polling interval. Secrets and the database URL come from environment variables (`.env`; names in `.env.example`) | Same config system as training | — |
| D-70e | 2026-11-28 | **Serving metrics** (§2 System row): latency = processing seconds per minute of audio, by stage (diarization, ASR, NLP); load = N simultaneous uploads with N = 1, 4, 16, giving throughput (calls/hour), queue wait and p95 time to result (one worker, so throughput is capped, reported honestly); cost per hour of audio = GPU-hours × hourly rental price of a comparable GPU (price, date and source in the config). Measured **end to end through the API**. Knobs tuned on the **dev** simulated conversations; README numbers from **one run on the frozen test** conversations, clean and telephone. Targets set from that run (P-05 rule) | Numbers a user would see; same dev/test discipline as P-13/P-15 | In-process timing only; electricity as cost |
| D-83c | 2026-11-28 | **CI additions:** a Postgres service for the serving tests; the dashboard type-check + build; PRs build the API image without pushing (the CUDA worker image is built only on `main`); `images.yml` pushes both images to GHCR on `main`. Everything a PR needs stays in the required `checks` job, so branch protection doesn't change | — | — |
| D-71a | 2026-11-28 | **Serving tests:** API tests against a real Postgres; worker tests with a stub `process` returning a fixed CallRecord (claim, lease reclaim, retry, failure, delete). One manual end-to-end run on the laptop with the real models before the PR | Real SQL semantics (SKIP LOCKED, leases) need a real Postgres | — |
| ~~P-17~~ | 2026-11-28 | **SUPERSEDED by P-17v2.** ~~**Demo video audio:** a simulated test conversation (TEDxTN clips stitched together). The owner records the video~~ | No real calls (D-08v2) | Owner role-playing a call; TTS |
| P-18 | 2026-11-28 | **Serving targets set (P-05 rule, as P-13):** the targets are the first serving run's frozen-test numbers rounded up: worker time ≤ 9 s per minute of audio on clean, ≤ 10 s on telephone; cost ≤ $0.02 / $0.03 per audio hour at $0.14/h. Test run once, 2026-11-28 (`scripts/benchmark_serving.py --set test`, Compose stack on the laptop, 36 conversations, 1.29 h). Findings: 6–7x faster than real time; NLP (Qwen) is the slowest stage, then ASR; one worker caps throughput at ~170–190 calls/hour, so 16 simultaneous uploads wait up to ~5 minutes for a result (p95 305 s clean, 328 s telephone). Two 8 GB fixes came from the dev run: pyannote embedding batch 8 (default 32) and Qwen generation batch 4 for serving (`configs/phase6/qwen.yaml`; Phase 5 keeps 16); the desktop holds ~1 GB of the GPU | Lower is better, so rounding up keeps the targets met by what ships | Load-based targets (they measure the single-worker cap, not the code); rounding to the nearest unit |
| P-19 | 2026-11-28 | **Phase 6 closed; demo video moved to Phase 8:** P-16 items 1–4 are met (stack verified end to end with the real models, images built by CI on `main`, README "Serving" block, P-18 targets). The demo video (P-17 audio unchanged) becomes part of the Phase 8 public release | It shows the release, so it is recorded next to the other publish artifacts (P-04); nothing in Phases 7–8 depends on it | Keep Phase 6 open until the video is recorded |
| P-17v2 | 2026-11-28 | **Demo audio = a real simulated call** recorded by the owner with real people: written consent from everyone recorded (it will be public), recorded mono over a real phone line, improvised from an outline (complaint, amounts, offer names, French words, an angry turn) rather than read. **Showcase only:** no metric is ever quoted from it; numbers come from the frozen test sets | Stitched TEDxTN talks don't look like a customer call, and RAG over them can't answer call questions | TEDxTN conversations (P-17); TTS-voiced synthetic calls; two clean mics |
| D-60b | 2026-11-28 | **Lyrics-style call player** in the existing `web/` dashboard: the current line in the middle, the next one takes over on time; speakers on two sides with the role guess as a label; background colour follows the line's sentiment; entities shown as chips in the line and intent as a tag; a summary card at the end (D-33). Long turns are split into short lines (method still open) | Shows the ASR and NLP output in sync with the audio rather than hiding it | Plain scrolling transcript; a separate demo site |
| D-60c | 2026-11-28 | **Model comparison screen** in the app: base Whisper next to the fine-tuned model on the same clip (right-to-left, differences highlighted), with the frozen-test WER/CER bars read from the benchmark output | Strongest proof of the project's own work; real screen, so the video shows real output | Comparison animated in a video editor; no comparison |
| ~~D-90a~~ | 2026-11-28 | **SUPERSEDED by D-90b.** ~~**Voice agent included, as voice Q&A over the uploaded calls:** the user asks in Darija, it answers aloud using RAG over the calls, shows the transcript of the question and cites call segments that open the lyrics player (D-60b) at that moment; animated orb UI. Built **last in Phase 7**, after search + RAG + summaries + eval. TTS (D-91) and transport (D-92) still open~~ | Uses the project's own ASR and call data; a generic support bot would need an invented knowledge base and would show mostly third-party models | Generic customer-support voice bot; no voice agent |
| ~~P-20~~ | 2026-11-28 | **SUPERSEDED by P-20v2.** ~~**Two demo videos in Phase 8** (P-19): a ~45–60 s commercial (comparison hook from D-60c → test-set number → lyrics player → voice Q&A → end card) and a 3–5 min single-take browser walkthrough (upload the P-17v2 call → pipeline → lyrics player → questions → citation jump). Both filmed from the real app, no mocked footage~~ | The commercial grabs attention, the walkthrough proves it works end to end | One video; mocked-up transcripts |
| D-33b | 2026-11-28 | **Summaries (closes D-33):** a **summary LoRA on Qwen3 4B Instruct** (same base, revision and 4-bit setup as the Phase 5 adapters, switched per task), trained on the 100 synthetic train calls; plain Qwen3 4B prompted zero-shot is the baseline row. Reference summaries are written by Claude Sonnet from each call's gold text, the D-31c way (work lists, fixed prompt, replies checked, hashed, split 100 / 30 / 70 like the calls); the owner spot-checks about 20. Output is a **structured English card**: reason, what was done, outcome (resolved / unresolved / escalated), follow-up. Input = the call's turns with the role guess as speaker name. Tuned on validation; the 70 test calls run once | D-55a keeps shipped models local, and Qwen is already loaded in the worker, so it costs one adapter and no extra VRAM; a fixed structure renders as the D-60b card and makes outcome scoreable; English matches the UI (D-60a) and the video audience | API model for summaries; Qwen3 8B (doesn't fit next to Whisper + pyannote in 8 GB); free-paragraph summaries; French or Darija output; owner-written references |
| D-72a | 2026-11-28 | **Summary scoring (closes D-72 for summaries; RAG is decided with D-40–43):** **outcome** scored as a label (accuracy + macro-F1 with bootstrap CIs, `nlp/metrics.py`); the text fields rated by an **LLM judge** (Claude Sonnet, D-31c way) for **faithfulness** (nothing invented) and **coverage** (nothing important missing). The judge is **calibrated** against the owner's own ratings of about 30 validation summaries, and its scores count only if it agrees with the owner (threshold set before rating). No ROUGE. Scores are on gold transcripts only: the test calls have no audio, so the effect of ASR errors on summaries isn't measured, and the README says so | Only the owner can check Darija; a calibrated judge scales that to 70 calls; ROUGE rewards wording, not correctness | ROUGE / BERTScore; uncalibrated judge; owner rating every test summary |
| P-21 | 2026-11-28 | **Phase 7 rescoped to "Summaries & demo UI"; RAG and search dropped from the project:** Phase 7 = the summary LoRA and its eval (D-33b, D-72a), the lyrics player (D-60b), the model comparison screen (D-60c) and an **analytics view** (counts of intent, sentiment and outcome across calls, plain SQL over stored CallRecords). Exit: README summary scores from a script (test run once) and the three screens working on the P-17v2 call. D-40–D-43 are out of scope | The project showcases Darija speech and NLP; RAG would be another month of work and is better shown in its own project, where it's the main subject | Full search + RAG + eval (D-40–43); keyword search only |
| D-90b | 2026-11-28 | **Voice agent dropped (supersedes D-90a):** stays a stretch goal (C10), not built in Phase 7 | Its premise was voice Q&A over the calls via RAG (P-21 drops RAG); what's left (one-call Q&A, plain Darija chat) repeats the summary card or shows mostly third-party models | Voice Q&A over one call in context; plain Darija voice chat |
| P-20v2 | 2026-11-28 | **Two demo videos in Phase 8** (P-19, amends P-20): a ~45–60 s commercial (comparison hook from D-60c → test-set number → lyrics player → summary card / analytics view → end card) and a 3–5 min single-take browser walkthrough (upload the P-17v2 call → pipeline → lyrics player → summary → analytics). Both filmed from the real app, no mocked footage | Same as P-20, without the voice agent (D-90b) | Keeping a voice shot |
| P-22 | 2026-11-28 | **Phase 7 order:** the screens first (lyrics player, then the comparison screen, then the analytics view with intent and sentiment), the summary LoRA after. The summary references and training wait for the owner's go-ahead on usage and GPU time | The screens need no API spend or training, and the summary card slots into a finished player | Summaries first |
| D-60d | 2026-11-28 | **Lyric lines (method for D-60b):** each turn is cut in the browser at sentence ends (`. ! ? … ؟`; not commas, which made one-word lines), then into even lines of at most 8 words; each line gets a share of the turn's time in proportion to its length in characters. The CallRecord is unchanged. The turn's intent tag goes on its first line; an entity is marked inside the line whose text contains its value (with its type), else shown as a chip on the first line. That fallback also catches values split across two lines and values that differ from the raw text, because the NLP models read the lexicon-transliterated, harakat-free text (D-34a) | No word timings (D-23a); no new model; drift of about a second inside a long turn is fine for a demo | Whisper segment timestamps per turn (changes the ASR step and the record; LoRA timestamp quality untested) |
| D-60e | 2026-11-28 | **Player colour:** the player's background follows the current line's sentiment: green for positive, red for negative, neutral grey when the model gave none (also before the first line). Split lines keep their turn's sentiment | The sentiment model has two classes (TSAC labels); no fake third class | Carry the previous line's colour |
| D-60f | 2026-11-28 | **Comparison source (D-60c):** the worker transcribes each turn a second time with the LoRA adapter switched off (= base Whisper large-v3-turbo, same weights, no extra VRAM), on the uploaded call | Shows the difference on the P-17v2 call itself; no second model in memory | Stored test-set outputs from the benchmark files |
| D-84f | 2026-11-28 | **Dashboard unit tests with Vitest** (dev dependency in `web/`, `npm test`), run in CI next to the dashboard build | Reuses the Vite config; the line-splitting logic needs tests | No web tests |
| D-60g | 2026-11-28 | **Comparison implementation (implements D-60f, D-60c):** the base pass is **asked for per upload** (a checkbox, off by default; `calls.compare_base`), so normal calls keep the measured serving speed (README "Serving"). The worker keeps the merged model and, at load time, a CPU copy of only the base weights the adapter changed; a requested base pass swaps them in and restores the merged weights exactly afterwards (tested), so the fine-tuned output stays the benchmarked one. Cost of enabling it in the serving config: the r32 adapter touches about 735M of the 809M weights, so the worker holds ~1.5 GB of base weights in CPU RAM, loads a second base copy once at start-up, and a compared call copies ~3 GB between GPU and CPU. Each segment gets `text_base` and the meta `base_asr_model_version`; the extra time is its own stage (`asr_base`). The bars come from `scripts/benchmark_asr.py --config configs/phase3/benchmark.yaml`, which also writes the scores as JSON for the dashboard, each model named by the version string the pipeline records | Serving numbers stay valid; no second model in VRAM; exact on both sides | Always on in serving (README serving numbers go stale); a demo-only worker config; peft `disable_adapter` on an unmerged model (changes the shipped output and speed); fp16 unmerge (drifts on every call) |
| D-60h | 2026-11-28 | **Analytics view (implements the P-21 analytics view):** `GET /analytics` counts the **turns** of every done call by speaker role (agent / customer / unknown) and intent or sentiment label, with one SQL `GROUP BY` over the stored CallRecords (`jsonb_array_elements`); turns without a label are counted as "No label". The dashboard's Analytics tab draws one bar list per role with plain Tailwind bars, no chart library. Intent and sentiment only; outcome joins with the summaries (D-72a) | The models label turns, not calls, and agent and customer turns mean different things; bars need no dependency | Counting calls; all turns together; a chart library (Recharts); entity-type counts |
| D-33c | 2026-11-28 | **Summary implementation plan (implements D-33b; `docs/phase7-summary-plan.md`):** the card is JSON with `reason`, `actions`, `outcome` (resolved / unresolved / escalated) and `follow_up`, one per call, stored as a call-level `summary` in the CallRecord with `nlp_model_versions["summary"]`. References come from Sonnet helpers in a Claude Code session on the owner's plan (D-31c work-list flow, ~250k tokens), are checked and hashed in `configs/data/summaries.jsonl`, and the owner spot-checks 20 in a committed sheet. `summary` is a fifth Qwen task with the D-32f settings. The GPU is taken only after the owner says yes to stopping the Docker worker. The lyrics player shows the card at the end; the analytics view adds outcome counts per call | Same data flow and settings as Phase 5, so the summary adapter is a like-for-like addition | API calls from scripts; a dashboard page for the owner's ratings |
| D-72b | 2026-11-28 | **Judge scale (implements D-72a):** the judge (Sonnet, ~300k tokens) and the owner answer two yes/no questions per summary: *faithful* (nothing contradicts or goes beyond the call) and *covers* (reason, actions and next step all present). The owner rates 30 validation summaries (15 LoRA, 15 zero-shot baseline, shuffled, model hidden) in `docs/data/summary-calibration.tsv` before seeing the judge's answers. The judge's scores count only if it agrees with the owner on **at least 80%** of the answers for each question | Yes/no answers are quicker to give and easier to agree on than a scale; the threshold is fixed before any rating | A 1–5 scale scored within 1 point |

**Effect of D-80v2:** no MinIO and no local MLflow/Postgres containers for tracking. Docker is still used for the serving stack in later phases. Infrastructure skills are shown there (API, Postgres, job queue, monitoring, CI/CD).

**Implications of D-10:**
- Datasets that write French/English in Latin script will need a **Latin → Arabic-script transliteration step** before training. This is its own small component in C1 and needs its own tests.
- French loanwords have **no standard Arabic spelling** (e.g. كونكسيون vs كونيكسيون). That inflates WER for reasons that don't matter. Plan: (a) an Arabic orthographic normalizer (alef/hamza variants, ta marbuta/ha, alef maqsura/ya, remove diacritics and tatweel, numerals); (b) always report **CER next to WER**; (c) possibly a loanword spelling lexicon to standardize frequent words.
- Downstream (NER, search), product and offer names appear in Arabic script, so the entity normalizer must map them to canonical forms (e.g. "فورفي" → *forfait*).
- An Arabizi/Latin display converter stays an optional later feature (D-34).

**Finding for D-10 (2026-11-20):** the LinTO audio dataset writes **everything in Arabic script, including French/English words** (e.g. "اللوجسيل" = *le logiciel*). Other datasets (TunSwitch, FarukSTT's data) still need checking.

**Implications of B-01 (to keep in mind):**
- 8 GB VRAM makes Whisper large-v3 (1.55B params) fine-tuning tight even with LoRA + 8-bit + gradient checkpointing. Whisper large-v3-turbo (~809M) and smaller models fit comfortably. The base model choice (D-20) must be benchmarked against this limit.
- Colab free sessions time out and GPUs aren't guaranteed, so training scripts must checkpoint often and resume cleanly.
- Kaggle (free, about 30 GPU h/week, sessions up to about 12 h) is a third free option to consider.

**Implications of P-04:** a technical report needs rigorous experiments from day one: frozen test sets, seeds, confidence intervals, an ablation log. First-time arXiv submitters usually need an endorsement from an existing author in that category, so plan for that (e.g. a professor).

---

## 10. References

- FarukSTT — Whisper large-v3 fine-tuned on Tunisian Derja: https://huggingface.co/medyas/FarukSTT
- LinTO Tunisian datasets (paper): https://arxiv.org/abs/2504.02604
- LinTO audio dataset: https://huggingface.co/datasets/linagora/linto-dataset-audio-ar-tn
- Tunisian ASR / TunSwitch: https://huggingface.co/SalahZa/Tunisian_Automatic_Speech_Recognition
- tunis-ai collection (Tunisian text datasets): https://huggingface.co/tunis-ai
- TunSwitch on Zenodo (CC BY 4.0): https://zenodo.org/records/8370566
- IWSLT 2022 dialect task (Tunisian–English, LDC2022E02): https://iwslt.org/2022/dialect
- Whisper large-v3-turbo: https://huggingface.co/openai/whisper-large-v3-turbo

## 11. Glossary

- **WER / CER:** word / character error rate (lower is better).
- **DER:** diarization error rate: the share of speech time given to the wrong speaker, missed, or falsely detected.
- **cpWER:** concatenated minimum-permutation WER: each speaker's words joined, hypothesis speakers matched to reference speakers in the best way, then WER. Wrong-speaker words count as errors.
- **Call:** any multi-speaker recording the system processes. The product's unit; its structured output is a CallRecord.
- **Utterance:** one single-speaker clip, the unit Phases 1–3 scored.
- **Turn:** a stretch of a call where one speaker talks.
- **Simulated conversation:** a recording built from utterances of known speakers, used to test the pipeline (D-13b). Never called a "call" in results.
- **Oracle (row):** a result that uses the true answer for one stage (e.g. true speaker turns) to isolate the errors of the others.
- **Code-switching:** switching languages within an utterance (Darija ↔ French ↔ English).
- **Arabizi:** Arabic written in Latin characters and digits (e.g. "3aslema").
- **LoRA / QLoRA:** parameter-efficient fine-tuning (QLoRA = on a quantized base model).
- **VAD:** voice activity detection.
- **RAG:** retrieval-augmented generation.
- **ADR:** architecture decision record.
- **Gold text:** the human-written transcript of a clip, as opposed to our ASR's transcript of the same audio.
- **Synthetic call:** a support-call transcript written by an LLM, with each line's role (agent or customer) set by the writer, so the role is the right answer by construction (D-31a). Text only, never audio.
- **Prompted LLM:** a large language model used with only instructions and examples in its prompt, without training.
- **Contender:** one of the approaches compared in Phase 5 (prompted LLM, fine-tuned encoder, small LLM with LoRA).
- **Encoder:** a BERT-style model that reads text and outputs labels; it cannot write text.
- **Macro-F1:** F1 computed per label and averaged, so rare labels count as much as common ones.
- **Call status:** where a Call is in processing: *queued* (uploaded, waiting), *processing* (claimed by a worker), *done* (has its CallRecord), *failed* (2 attempts used; error kept).
- **Attempt:** one worker's try at processing a Call. A crash or lease timeout ends it; a Call gets at most 2.
- **Lease:** the time a worker may hold a claimed Call before another worker may reclaim it.
- **Worker:** the GPU process that holds the models and processes Calls one at a time.
- **Real-time factor:** processing time divided by audio duration (here: seconds per minute of audio).
