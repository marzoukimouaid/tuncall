# Phase 7: summary LoRA plan

The last Phase 7 piece (P-21, P-22). The design is set by D-33b (model, data, card) and
D-72a (scoring); this plan adds D-33c and D-72b. The three screens are done (D-60d–D-60h).

## The card

One summary per call, in English (D-33b):

| Field | Content |
|---|---|
| `reason` | why the customer called, one sentence |
| `actions` | what the agent did, one or two sentences |
| `outcome` | `resolved`, `unresolved` or `escalated` |
| `follow_up` | what happens next, or empty |

The model reads the call's turns with each line's role as the speaker name (gold roles in
training and scoring, the role guess in the pipeline). It replies in JSON, like the Phase 5
tasks.

## Steps

**1. Reference summaries (Claude usage, ~250k tokens).**
- `scripts/make_summaries.py` writes the work list `outputs/phase7/claude/summaries-todo.jsonl`: one fixed prompt per synthetic call, over its gold lines.
- Sonnet helpers in a Claude Code session write `summaries-*.out.jsonl`, the D-31c way.
- The script checks each reply (valid JSON, all four fields, a known outcome; up to 3 retries). It writes `configs/data/summaries.jsonl` with its hash in a `.yaml`.
- The split follows the calls: 100 / 30 / 70.
- **Owner:** spot-check 20 references in `docs/data/summary-spot-check.tsv` (call, card, an OK column, a note column).

**2. Training (GPU, ~20–40 min; ask before stopping the worker).**
- `summary` becomes a fifth Qwen task in `nlp/tasks.py` / `nlp/qwen.py`, with the D-32f settings: Qwen3 4B 4-bit, LoRA r 16, lr 2e-4, effective batch 16, 3 epochs, loss on the answer only, greedy decoding.
- Run with `scripts/train_nlp.py --task summary`, after a `--limit` pre-flight.
- The zero-shot baseline is the same base model and prompt with no adapter.

**3. Scoring (Claude usage, ~300k tokens; owner ~30 ratings).**
- **Outcome:** accuracy and macro-F1 with bootstrap CIs (`nlp/metrics.py`).
- **Judge:** Sonnet answers two yes/no questions per summary (D-72b):
  - *faithful*: nothing in the card contradicts or goes beyond the call.
  - *covers*: the reason, the actions and the next step are all there.
- **Calibration:** you answer the same two questions in `docs/data/summary-calibration.tsv` for 30 validation summaries (15 from the LoRA, 15 from the baseline, shuffled, model hidden). You do this **before** seeing the judge's answers. The judge's scores count only if it agrees with you on at least 80% of the answers for each question.
- `scripts/benchmark_summary.py --set dev|test` gives a row per model. The test run happens once and writes the README block.
- Scores are on gold transcripts only (D-72a), and the README says so.

**4. Pipeline and screens.**
- `CallRecord` gets a call-level `summary` (the card, or none without the model) and `meta.nlp_model_versions["summary"]`.
- The pipeline runs it after the other NLP tasks, on ASR text with the role guesses. The serving config enables it.
- The lyrics player shows the card after the last line (D-60b).
- The analytics view adds outcome counts per call (P-21).

## Owner work

| When | What | Time |
|---|---|---|
| After step 1 | Spot-check 20 references | ~30 min |
| Before step 2 runs | Say yes to stopping the Docker worker | — |
| Step 3 | Rate 30 validation summaries, two yes/no each | ~45 min |
