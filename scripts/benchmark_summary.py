"""Phase 7 summary benchmark (D-33b, D-72a, D-72b): the summary LoRA vs zero-shot Qwen3 4B.

    uv run python scripts/benchmark_summary.py --set dev   # validation: calibration + scores
    uv run python scripts/benchmark_summary.py --set test  # once: writes the README phase7 block

1. Generates one card per call on the gold transcripts, with the adapter and with it switched
   off (the baseline: same base model and prompt), into ``outputs/phase7/summary-<set>.json``.
   Kept on rerun; delete the file to generate again (needs the GPU).
2. Scores the outcome as a label (accuracy + macro-F1 with bootstrap CIs; a card that does not
   parse counts as wrong).
3. Writes the judge's work list ``<judge_dir>/judge-<set>-todo.jsonl``: the call and the card
   under an id that hides the model. Sonnet helpers write ``judge-<set>-*.out.jsonl`` rows
   ``{"id", "faithful": bool, "covers": bool}`` (the D-31c flow).
4. dev: writes the calibration sheet (30 calls, 15 cards from each model, shuffled) unless it
   exists. It is answered by a second, independent Claude pass that never sees the judge's
   answers (D-72d; the owner was to answer it, D-72b).
5. With all judgements in: faithful / covers rates per model with CIs (a card that does not
   parse fails both), and on dev the judge's agreement with the calibration sheet. The judge's
   rates count only if it agrees on at least ``agreement`` of the sheet's answers per question.

Scores are on gold transcripts only: the test calls have no audio (D-72a).
"""

import argparse
import csv
import hashlib
import json
import random
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from tuncall.config import StrictModel, load_config
from tuncall.data.lexicon import load_lexicon
from tuncall.data.testsets import REPO_ROOT
from tuncall.eval.report import replace_block
from tuncall.nlp.data import Call, CallSet, dumps
from tuncall.nlp.metrics import Score, bootstrap, classification, parse_summary
from tuncall.nlp.tasks import SUMMARY, Example, label_set, load_task
from tuncall.record import Summary

SPLIT = {"dev": "validation", "test": "test"}
MODELS = ("lora", "baseline")
NAMES = {"lora": "Qwen3 4B + summary LoRA", "baseline": "Qwen3 4B, zero-shot"}
QUESTIONS = ("faithful", "covers")
OUT = REPO_ROOT / "outputs/phase7"
README = REPO_ROOT / "README.md"
JUDGE = """You are checking an English summary card of a phone call to a Tunisian \
customer-support line. The call is in Tunisian Darija (Arabic script), one line per turn, \
each starting with the speaker's role.
Answer two yes/no questions about the card's reason, actions and follow_up (ignore the \
outcome field; it is scored separately):
- faithful: does everything the card says agree with the call, with nothing invented or \
contradicted?
- covers: does the card give the reason for the call, what the agent did, and the next step \
(or say nothing follows when nothing does)?
Reply with only a JSON object: {{"faithful": true or false, "covers": true or false}}

The call:
{call}

The card:
{card}"""


class SummaryBenchmark(StrictModel):
    """``configs/phase7/summary-benchmark.yaml``."""

    qwen_config: Path  # configs/phase7/qwen-summary.yaml: data, base model, batch size
    adapter: Path
    judge_dir: Path
    judge_model: str
    calibration: Path  # the owner's sheet (dev)
    agreement: float  # judge vs owner, per question (D-72b)
    seed: int


def item_id(split: str, model: str, call_id: str) -> str:
    """An id that keeps the model hidden from the judge and the owner."""
    return hashlib.sha256(f"{split}:{model}:{call_id}".encode()).hexdigest()[:12]


def call_text(call: Call) -> str:
    return "\n".join(f"{x.role}: {x.text}" for x in call.lines)


def calibration_rows(
    cards: Mapping[str, Mapping[str, Summary | None]], calls: list[Call], seed: int
) -> list[dict[str, Any]]:
    """One card per call, half from each model (the other if a card did not parse), shuffled."""
    order = [c.id for c in calls]
    random.Random(seed).shuffle(order)
    rows = []
    for n, cid in enumerate(order):
        first = MODELS[n % 2]
        for model in (first, *(m for m in MODELS if m != first)):
            if card := cards[model].get(cid):
                rows.append({"id": item_id("dev", model, cid), "call": cid, "card": card})
                break
    return rows


def write_sheet(path: Path, rows: list[dict[str, Any]], calls: list[Call]) -> None:
    by_id = {c.id: c for c in calls}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        # answer columns first: empty trailing cells would end each row in whitespace
        w.writerow(["id", *QUESTIONS, "note", "reason", "actions", "outcome", "follow_up", "call"])
        for r in rows:
            card = r["card"].model_dump()
            text = " / ".join(f"{x.role}: {x.text}" for x in by_id[r["call"]].lines)
            w.writerow([r["id"], "", "", "", *card.values(), text])


def read_sheet(path: Path) -> dict[str, tuple[bool, bool]]:
    """The owner's yes/no answers by id; rows with either answer blank are skipped."""
    answers = {}
    with path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            got = [row[q].strip().lower() for q in QUESTIONS]
            if all(a in ("yes", "no") for a in got):
                answers[row["id"]] = (got[0] == "yes", got[1] == "yes")
            elif any(got):
                raise ValueError(f"{path}: row {row['id']} answers must be yes or no: {got}")
    return answers


def judgement(row: dict[str, Any]) -> tuple[bool, bool] | None:
    values = tuple(row.get(q) for q in QUESTIONS)
    return values if all(isinstance(v, bool) for v in values) else None  # pyright: ignore[reportReturnType]


def agreement(
    owner: dict[str, tuple[bool, bool]], judge: dict[str, tuple[bool, bool]]
) -> dict[str, float]:
    """Share of the owner's answers the judge matches, per question."""
    if missing := sorted(set(owner) - set(judge)):
        raise ValueError(f"no judgement for calibration rows {missing}")
    return {
        q: sum(owner[i][k] == judge[i][k] for i in owner) / len(owner)
        for k, q in enumerate(QUESTIONS)
    }


def text_scores(
    split: str,
    model: str,
    cards: dict[str, Summary | None],
    judged: dict[str, tuple[bool, bool]],
) -> dict[str, Score]:
    """Faithful / covers rates over the calls; a card that does not parse fails both."""
    answers = []
    for cid, card in cards.items():
        if card is None:
            answers.append((False, False))
        elif (got := judged.get(item_id(split, model, cid))) is None:
            raise ValueError(f"no judgement for {model} {cid}")
        else:
            answers.append(got)
    out = {}
    for k, q in enumerate(QUESTIONS):
        hits = [a[k] for a in answers]
        out[q] = bootstrap(lambda idx, h=hits: sum(h[i] for i in idx) / len(idx), len(hits))
    return out


def generate_cards(cfg: Any, labels: list[str], examples: list[Example]) -> dict[str, list[str]]:
    """Raw replies per model: the adapter, then the same base with the adapter off."""
    from peft import PeftModel

    from tuncall.nlp.qwen import MAX_NEW_TOKENS, chat, generate, load_base

    base, tok = load_base(cfg)
    model = PeftModel.from_pretrained(base, str(REPO_ROOT / cfg_adapter(cfg)))
    prompts = [chat(SUMMARY, labels, ex)[0] for ex in examples]
    n, batch = MAX_NEW_TOKENS[SUMMARY], cfg.eval_batch_size
    replies = {"lora": generate(model, tok, prompts, n, batch)}
    with model.disable_adapter():
        replies["baseline"] = generate(model, tok, prompts, n, batch)
    return replies


def cfg_adapter(cfg: Any) -> Path:
    return cfg.output_root / SUMMARY / "final"


def read_judgements(folder: Path, split: str) -> dict[str, tuple[bool, bool]]:
    judged = {}
    for path in sorted(folder.glob(f"judge-{split}-*.out.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if (got := judgement(row)) is not None:
                judged[row["id"]] = got
    return judged


def cell(score: Score) -> str:
    return f"{score['value']:.3f} [{score['lo']:.2f}, {score['hi']:.2f}]"


def readme_block(results: dict[str, Any]) -> str:
    rows = [
        "| Model | Outcome accuracy | Outcome macro-F1 | Faithful | Covers |",
        "|---|---|---|---|---|",
    ]
    for m in MODELS:
        r = results["models"][m]
        text = r.get("text") or {}
        rows.append(
            f"| {NAMES[m]} | {cell(r['outcome']['accuracy'])} | {cell(r['outcome']['macro_f1'])} "
            f"| {cell(text['faithful']) if text else 'n/a'} "
            f"| {cell(text['covers']) if text else 'n/a'} |"
        )
    return "\n".join(
        [
            f"Test set: {results['calls']} synthetic calls, scored once on their gold transcripts "
            "(the test calls have no audio, so the effect of ASR errors is not measured). "
            "Outcome is a label; faithful and covers are a Claude Sonnet judge's yes/no answers. "
            "The judge was checked against a second, independent Claude pass (not a human) on "
            f"30 validation cards and agreed on {results['calibration']} (faithful / covers), "
            "so these two columns are model-rated. 95% bootstrap CIs.",
            "",
            *rows,
            "",
            "Reproduce: `uv run python scripts/benchmark_summary.py --set test`",
        ]
    )


def main() -> None:
    from tuncall.nlp.qwen import QwenConfig

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", choices=SPLIT, required=True)
    parser.add_argument(
        "--config", type=Path, default=REPO_ROOT / "configs/phase7/summary-benchmark.yaml"
    )
    args = parser.parse_args()
    bench = load_config(args.config, SummaryBenchmark)
    cfg = load_config(REPO_ROOT / bench.qwen_config, QwenConfig)
    if cfg_adapter(cfg) != bench.adapter:
        sys.exit(f"adapter {bench.adapter} is not the config's {cfg_adapter(cfg)}")
    split = SPLIT[args.set]
    lexicon = load_lexicon(REPO_ROOT / cfg.data.lexicon)
    examples = load_task(SUMMARY, split, cfg.data, lexicon)
    labels = label_set(SUMMARY, examples)
    # the judge and the owner read the calls as written, not transliterated
    manifest = CallSet.model_validate(yaml.safe_load((REPO_ROOT / cfg.data.calls).read_text()))
    written = {
        c.id: c
        for c in (
            Call.model_validate_json(x)
            for x in (REPO_ROOT / manifest.calls).read_text(encoding="utf-8").splitlines()
        )
    }
    calls = [written[ex.id] for ex in examples]

    out = OUT / f"summary-{args.set}.json"
    OUT.mkdir(parents=True, exist_ok=True)
    if out.exists():
        replies = json.loads(out.read_text(encoding="utf-8"))["replies"]
    else:
        ids = [ex.id for ex in examples]
        generated = generate_cards(cfg, labels, examples)
        replies = {m: dict(zip(ids, r, strict=True)) for m, r in generated.items()}
        out.write_text(json.dumps({"replies": replies}, ensure_ascii=False, indent=1) + "\n")
    cards = {m: {ex.id: parse_summary(replies[m][ex.id]) for ex in examples} for m in MODELS}
    results: dict[str, Any] = {"set": args.set, "calls": len(examples), "models": {}}
    for m in MODELS:
        pred = [c.outcome if c else None for c in cards[m].values()]
        results["models"][m] = {
            "outcome": classification([ex.gold.outcome for ex in examples], pred),
            "unparsed": sum(c is None for c in cards[m].values()),
        }

    folder = REPO_ROOT / bench.judge_dir
    folder.mkdir(parents=True, exist_ok=True)
    todo = [
        {
            "id": item_id(args.set, m, c.id),
            "prompt": JUDGE.format(
                call=call_text(c), card=json.dumps(card.model_dump(), ensure_ascii=False)
            ),
        }
        for m in MODELS
        for c in calls
        if (card := cards[m][c.id])
    ]
    random.Random(bench.seed).shuffle(todo)  # the two models' cards interleaved
    (folder / f"judge-{args.set}-todo.jsonl").write_text(
        "".join(dumps(t) + "\n" for t in todo), encoding="utf-8"
    )
    sheet = REPO_ROOT / bench.calibration
    if args.set == "dev" and not sheet.exists():
        write_sheet(sheet, calibration_rows(cards, calls, bench.seed), calls)
        print(f"calibration sheet -> {sheet}")

    judged = read_judgements(folder, args.set)
    missing = [t["id"] for t in todo if t["id"] not in judged]
    if missing:
        print(f"{len(missing)} of {len(todo)} cards await the judge: {folder}", file=sys.stderr)
    else:
        for m in MODELS:
            results["models"][m]["text"] = text_scores(args.set, m, cards[m], judged)
        owner = read_sheet(sheet) if sheet.exists() else {}
        if args.set == "dev" and owner:
            results["agreement"] = agreement(owner, judged)
            results["owner_rows"] = len(owner)
            results["judge_counts"] = len(owner) == 30 and all(
                v >= bench.agreement for v in results["agreement"].values()
            )
    (OUT / f"summary-{args.set}-scores.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))

    if args.set == "test" and not missing:
        dev = json.loads((OUT / "summary-dev-scores.json").read_text())
        if not dev.get("judge_counts"):
            sys.exit("the judge has not passed calibration on dev (D-72b); README not written")
        results["calibration"] = " / ".join(f"{v:.0%}" for v in dev["agreement"].values())
        README.write_text(
            replace_block(README.read_text(), "phase7", readme_block(results)), encoding="utf-8"
        )
        print("README phase7 block updated")


if __name__ == "__main__":
    main()
