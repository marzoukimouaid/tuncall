from pathlib import Path

import pytest
from benchmark_summary import (
    agreement,
    calibration_rows,
    item_id,
    judgement,
    read_sheet,
    readme_block,
    text_scores,
    write_sheet,
)

from tuncall.nlp.data import Call, CallLine
from tuncall.record import Summary

CARD = Summary(reason="Slow internet.", actions="Reset the line.", outcome="resolved", follow_up="")


def call(i: int) -> Call:
    return Call(
        id=f"call-{i:03d}",
        domain="telecom",
        scenario="x",
        lines=[CallLine(role="agent", text="ألو"), CallLine(role="customer", text="عسلامة")],
    )


def test_item_ids_hide_the_model_but_are_stable() -> None:
    a = item_id("dev", "lora", "call-001")
    assert a == item_id("dev", "lora", "call-001")
    assert a != item_id("dev", "baseline", "call-001")
    assert "lora" not in a and "call" not in a


def test_calibration_takes_each_call_once_half_from_each_model() -> None:
    calls = [call(i) for i in range(30)]
    cards = {m: {c.id: CARD for c in calls} for m in ("lora", "baseline")}
    rows = calibration_rows(cards, calls, seed=0)
    assert len(rows) == 30 and len({r["call"] for r in rows}) == 30
    models = [
        m for m in ("lora", "baseline") for r in rows if r["id"] == item_id("dev", m, r["call"])
    ]
    assert models.count("lora") == models.count("baseline") == 15
    assert rows == calibration_rows(cards, calls, seed=0)


def test_calibration_uses_the_other_model_when_a_card_did_not_parse() -> None:
    calls = [call(i) for i in range(4)]
    cards = {"lora": {c.id: None for c in calls}, "baseline": {c.id: CARD for c in calls}}
    rows = calibration_rows(cards, calls, seed=0)
    assert {r["id"] for r in rows} == {item_id("dev", "baseline", c.id) for c in calls}


def test_sheet_round_trip_keeps_only_answered_rows(tmp_path: Path) -> None:
    rows = calibration_rows({"lora": {"call-000": CARD}, "baseline": {}}, [call(0), call(1)], 0)
    path = tmp_path / "sheet.tsv"
    write_sheet(path, rows, [call(0), call(1)])
    assert read_sheet(path) == {}  # nothing answered yet
    text = path.read_text(encoding="utf-8").replace(
        f"{rows[0]['id']}\t\t\t", f"{rows[0]['id']}\tyes\tNo\t"
    )
    path.write_text(text, encoding="utf-8")
    assert read_sheet(path) == {rows[0]["id"]: (True, False)}


def test_judgement_needs_two_booleans() -> None:
    assert judgement({"id": "x", "faithful": True, "covers": False}) == (True, False)
    assert judgement({"id": "x", "faithful": "yes", "covers": False}) is None
    assert judgement({"id": "x", "faithful": True}) is None


def test_agreement_is_per_question_over_the_owner_answers() -> None:
    owner = {"a": (True, True), "b": (False, True)}
    judge = {"a": (True, False), "b": (False, True), "c": (True, True)}
    assert agreement(owner, judge) == {"faithful": 1.0, "covers": 0.5}
    with pytest.raises(ValueError, match="b"):
        agreement(owner, {"a": (True, True)})


def test_text_scores_count_a_missing_card_as_failing_both() -> None:
    cards = {"call-000": CARD, "call-001": None}
    judged = {item_id("dev", "lora", "call-000"): (True, True)}
    got = text_scores("dev", "lora", cards, judged)
    assert got["faithful"]["value"] == got["covers"]["value"] == 0.5
    with pytest.raises(ValueError, match="no judgement"):
        text_scores("dev", "lora", {"call-000": CARD}, {})


def test_readme_block_has_outcome_columns_only() -> None:
    score = {"value": 0.8, "lo": 0.7, "hi": 0.9}
    outcome = {"outcome": {"accuracy": score, "macro_f1": score}}
    block = readme_block({"calls": 70, "models": {"lora": outcome, "baseline": outcome}})
    assert "| Model | Outcome accuracy | Outcome macro-F1 |" in block
    assert "0.800 [0.70, 0.90]" in block
    assert "Faithful" not in block
