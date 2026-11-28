import json
from pathlib import Path

from make_summaries import collect, prompt, valid

from tuncall.nlp.data import Call, CallLine

CARD = {
    "reason": "Roaming does not work in France.",
    "actions": "The agent checked the line and turned roaming on.",
    "outcome": "resolved",
    "follow_up": "",
}
CALL = Call(
    id="call-000",
    domain="telecom",
    scenario="roaming",
    lines=[CallLine(role="agent", text="ألو"), CallLine(role="customer", text="عسلامة")],
)


def test_a_card_needs_four_fields_a_known_outcome_and_english() -> None:
    assert valid(CARD) is not None
    assert valid({**CARD, "outcome": "solved"}) is None
    assert valid({**CARD, "reason": ""}) is None
    assert valid({k: v for k, v in CARD.items() if k != "follow_up"}) is None
    assert valid({**CARD, "extra": "x"}) is None
    assert valid({**CARD, "actions": "The agent said باهي."}) is None  # D-33b: English card
    assert valid("not a dict") is None


def test_prompt_names_each_line_by_its_role() -> None:
    assert prompt(CALL).endswith("agent: ألو\ncustomer: عسلامة")


def test_collect_writes_the_work_list_and_reads_valid_replies(tmp_path: Path) -> None:
    other = CALL.model_copy(update={"id": "call-001"})
    (tmp_path / "summaries-00.out.jsonl").write_text(
        json.dumps({"id": "call-000", "summary": CARD})
        + "\n"
        + json.dumps({"id": "call-001", "summary": {**CARD, "outcome": "?"}})
        + "\n",
        encoding="utf-8",
    )
    cards, missing = collect(tmp_path, [CALL, other])
    todo = [json.loads(x) for x in (tmp_path / "summaries-todo.jsonl").read_text().splitlines()]
    assert [t["id"] for t in todo] == ["call-000", "call-001"]
    assert todo[0]["prompt"] == prompt(CALL)
    assert list(cards) == ["call-000"] and cards["call-000"].outcome == "resolved"
    assert missing == ["call-001"]
