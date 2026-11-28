"""Reference summaries of the synthetic calls, written by Claude Sonnet (D-33b, D-33c).

Writes one fixed prompt per call (its gold lines, as written) to
``<cache_dir>/summaries-todo.jsonl``. Sonnet helpers in a Claude Code session write the
replies to ``<cache_dir>/summaries-*.out.jsonl``, one ``{"id", "summary": {...}}`` per line
(the D-31c flow). A reply must be the four-field English card with a known outcome; invalid
or missing ones are listed and nothing is written until all calls have a valid card. Then
writes configs/data/summaries.jsonl, its manifest (sha256; the split is the calls' split) and
the owner's spot-check sheet docs/data/summary-spot-check.tsv (train calls only).

    uv run python scripts/make_summaries.py [--config configs/phase7/summary-data.yaml]
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from tuncall.config import StrictModel, load_config
from tuncall.data.testsets import REPO_ROOT, sha256_file
from tuncall.nlp.data import Call, CallSet, dumps, file_sha256
from tuncall.record import Summary

SUMMARIES = REPO_ROOT / "configs/data/summaries.jsonl"
SPOT_CHECK = REPO_ROOT / "docs/data/summary-spot-check.tsv"
PROMPT = """Summarize this phone call to a Tunisian customer-support line. The call is in \
Tunisian Darija; write the summary in English.
Reply with only a JSON object with these four keys:
- "reason": why the customer called, one sentence.
- "actions": what the agent did during the call, one or two sentences.
- "outcome", one of:
  - "resolved": by the end of the call the customer's request is done or granted and nothing \
waits on anyone's decision (a delivery or replacement that only has to arrive counts);
  - "escalated": the case is handed to someone else who still has to decide or act: another \
team, a technician, a supervisor, another bank, the courier, or a dispute or claim opened for \
review;
  - "unresolved": anything else: the request is refused, an outage goes on with no hand-off, \
the customer has to do it themselves elsewhere, or the call ends without an answer.
- "follow_up": what happens next (who does what, and when if it is said), one sentence; "" if \
nothing.
Use only what is said in the call. Write names, numbers and amounts as said, in Latin letters.

The call:
{lines}"""


class SummaryGen(StrictModel):
    """``configs/phase7/summary-data.yaml``."""

    model: str
    cache_dir: Path
    calls: Path
    seed: int
    spot_check: int


class SummarySet(StrictModel):
    """``configs/data/summaries.yaml``: the frozen references."""

    model: str
    prompt_sha256: str
    calls_sha256: str  # the calls they summarize; the split is theirs
    summaries: str
    summaries_sha256: str


def prompt(call: Call) -> str:
    return PROMPT.format(lines="\n".join(f"{x.role}: {x.text}" for x in call.lines))


def valid(reply: object) -> Summary | None:
    try:
        card = Summary.model_validate(reply)
    except ValidationError:
        return None
    text = card.reason + card.actions + card.follow_up
    english = not any("؀" <= c <= "ۿ" for c in text)  # D-33b: no Arabic script
    return card if english and card.reason.strip() and card.actions.strip() else None


def collect(folder: Path, calls: list[Call]) -> tuple[dict[str, Summary], list[str]]:
    """Write the work list; return the valid cards by call id and the ids still missing."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summaries-todo.jsonl").write_text(
        "".join(dumps({"id": c.id, "prompt": prompt(c)}) + "\n" for c in calls), encoding="utf-8"
    )
    replies = {}
    for path in sorted(folder.glob("summaries-*.out.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            replies[row["id"]] = row.get("summary")
    cards = {c.id: card for c in calls if (card := valid(replies.get(c.id)))}
    return cards, [c.id for c in calls if c.id not in cards]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=REPO_ROOT / "configs/phase7/summary-data.yaml"
    )
    cfg = load_config(parser.parse_args().config, SummaryGen)
    manifest = CallSet.model_validate(yaml.safe_load((REPO_ROOT / cfg.calls).read_text()))
    path = REPO_ROOT / manifest.calls
    if (actual := sha256_file(path)) != manifest.calls_sha256:
        sys.exit(f"{path} sha256 {actual} != frozen {manifest.calls_sha256}")
    calls = [Call.model_validate_json(x) for x in path.read_text(encoding="utf-8").splitlines()]

    cards, missing = collect(REPO_ROOT / cfg.cache_dir, calls)
    if missing:
        print(f"{len(missing)} calls lack a valid summary: {' '.join(missing)}", file=sys.stderr)
        sys.exit(1)
    SUMMARIES.write_text(
        "".join(dumps({"id": c.id, "summary": cards[c.id].model_dump()}) + "\n" for c in calls),
        encoding="utf-8",
    )
    out = SummarySet(
        model=cfg.model,
        prompt_sha256=file_sha256(PROMPT),
        calls_sha256=manifest.calls_sha256,
        summaries=str(SUMMARIES.relative_to(REPO_ROOT)),
        summaries_sha256=sha256_file(SUMMARIES),
    )
    SUMMARIES.with_suffix(".yaml").write_text(
        "# Generated by scripts/make_summaries.py. Do not edit; test is frozen (D-33c).\n"
        + yaml.safe_dump(out.model_dump(mode="json"), sort_keys=False),
        encoding="utf-8",
    )
    print(f"{len(cards)} summaries -> {SUMMARIES}")

    by_id = {c.id: c for c in calls}
    sample = random.Random(cfg.seed).sample(manifest.splits["train"], cfg.spot_check)
    SPOT_CHECK.parent.mkdir(parents=True, exist_ok=True)
    with SPOT_CHECK.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        # answer columns first: empty trailing cells would end each row in whitespace
        w.writerow(["id", "ok", "note", "reason", "actions", "outcome", "follow_up", "call"])
        for cid in sorted(sample):
            call = " / ".join(f"{x.role}: {x.text}" for x in by_id[cid].lines)
            w.writerow([cid, "", "", *cards[cid].model_dump().values(), call])
    print(f"spot-check sheet -> {SPOT_CHECK}")


if __name__ == "__main__":
    main()
