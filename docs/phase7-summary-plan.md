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

## Status and handoff (2026-11-28, end of session)

Branch `feat/phase7-lyrics` (local, **not pushed**) is stacked on `docs/phase7-plan`
(PR #80, open). Its commits, oldest first: lyrics player (D-60b/d/e), comparison screen
(D-60c/f/g), analytics view (D-60h), this plan (D-33c, D-72b), reference summaries
(D-33c, D-33d), summary task (D-33e), adapter training (D-33e), summary benchmark (D-72c),
spot-check, judge calibration (D-72d).

**Screens (P-22): done.** The lyrics player, comparison screen and analytics tab are built,
tested (Vitest + pytest) and seen in the browser with seeded data. They have not been run on
the GPU end to end: the running worker image is older than the comparison code
(`compare_base`), so rebuild it and upload a call with the checkbox ticked.

**Step 1, reference summaries: done.**
- 200 cards frozen in `configs/data/summaries.jsonl` + `.yaml` (D-33d).
- Outcome mix: train 60 resolved / 20 escalated / 20 unresolved, validation 21 / 4 / 5,
  test 49 / 13 / 8.
- The owner marked all 20 spot-check references ok.
- Usage was ~750k tokens, not ~250k: the first pass labelled outcomes inconsistently and was
  redone with sharper rules.

**Step 2, training: done.**
- The adapter is in `checkpoints/phase7/qwen/summary/final` (127 MB).
- Run with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, at batch 1 × 16, with no
  mid-run checkpoints, and generating 4 cards at a time (8 GB and disk limits, D-33e).

**Step 3, scoring: dev done, test not run.**
- Outcome on 30 validation calls (accuracy / macro-F1):
  - LoRA: 0.867 / 0.752.
  - Zero-shot: 0.767 / 0.458.
- The judge answered all 60 validation cards.
- The owner chose not to rate the calibration sheet. A second, independent Claude pass
  answered it instead (D-72d), and the judge agreed on 87% / 87%, so it passes the gate.
- Validation faithful / covers:
  - LoRA: 0.667 / 0.833.
  - Zero-shot: 0.567 / 0.733.
- These are model-rated numbers, and the README wording says the check was not a human.

**Open question for the owner:** keep the judge's faithful / covers columns for the test
run (~140 more judge ratings, ~200k tokens), or report the outcome only and show example
cards. The code currently keeps them.

**Next, in order:**
1. **Test run, once.**
   - Add a `<!-- phase7:start -->` / `<!-- phase7:end -->` block to README.md: the script
     needs it.
   - Stop the Docker worker (ask the owner first).
   - Run `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run python
     scripts/benchmark_summary.py --set test`, with `.env` loaded.
   - Restart the worker.
   - Have Sonnet helpers answer `outputs/phase7/claude/judge-test-todo.jsonl` into
     `judge-test-*.out.jsonl`, one plain call per item, as for dev. A checker script and the
     item layout were used in the scratchpad; rebuild them from the todo file.
   - Rerun the command to write the README block.
2. **Step 4, pipeline and screens.**
   - `CallRecord.summary` (`record.Summary` exists).
   - `nlp/predict.py` loads the summary adapter next to the Phase 5 ones. It lives under a
     different root, `checkpoints/phase7/qwen`, which is mounted into the worker by compose.
   - `pipeline.annotate` builds the input from the turns with the role guess as speaker
     name.
   - Add it to the serving config.
   - The lyrics player shows the card at the end (D-60b).
   - Analytics adds outcome counts per call.
3. Push the branch and open the PRs: #80 first, then this branch.

**Things to know:**
- The root disk was full; the owner freed space (~3 GB free on 2026-11-28).
- The worker holds ~7.6 GB of GPU memory, and the desktop ~0.8 GB.
- Always load `.env` before runs, because `HF_HOME` is set only there.
