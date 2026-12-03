"""Tests for scoring the LLM review against labelled findings."""

import json
from pathlib import Path

import pytest

from llm_extract import Problem, Review
from review_eval import LABELS, classify, last_review_in_log, matches, score_runs
from llm_extract import normalise

FINDINGS = [
    {"id": "mdd", "verdict": "real", "match": [["93/42"]]},
    {"id": "cat3", "verdict": "false", "match": [["category iii"], ["questionable", "inconsistent"]]},
    {"id": "notified", "verdict": "real", "match": [["notified body"]]},
    {"id": "aql", "verdict": "unsure", "match": [["aql"]]},
]


def p(problem, quote="", other=None):
    return {"problem": problem, "quote": quote, "other_quote": other, "page": 1}


def test_every_group_needs_a_word_and_text_is_normalised():
    finding = FINDINGS[1]
    assert matches(finding, normalise("PPE Category III is QUESTIONABLE here"))
    assert not matches(finding, normalise("PPE Category III is fine"))
    assert matches({"match": [["non-sterile"]]}, normalise("the glove is nonsterile"))


@pytest.mark.parametrize(("problem", "verdict", "ids"), [
    (p("Directive 93/42/EEC was replaced"), "real", ["mdd"]),
    (p("Category III is questionable"), "false", ["cat3"]),
    # one false claim makes the whole problem false, even next to a real one
    (p("Category III is inconsistent and no notified body is named"), "false", ["cat3", "notified"]),
    (p("Exceeds 1.5 AQL"), "unsure", ["aql"]),
    (p("Something nobody labelled"), "unlabelled", []),
    (p("The reference is outdated", quote="EU directive 93/42/EEC"), "real", ["mdd"]),  # quote counts
])
def test_classify(problem, verdict, ids):
    assert classify(problem, FINDINGS) == (verdict, ids)


def test_precision_ignores_unsure_and_recall_counts_each_finding_once_per_run():
    runs = [
        {"problems": [p("93/42 replaced"), p("93/42 again"), p("Category III questionable"), p("AQL")]},
        {"problems": [p("no notified body"), p("new thing")]},
    ]
    s = score_runs(runs, FINDINGS)
    assert (s["real"], s["false"], s["unsure"], s["unlabelled"]) == (3, 1, 1, 1)
    assert s["precision"] == pytest.approx(3 / 4)
    assert s["recall"] == pytest.approx((1 / 2 + 1 / 2) / 2)  # 2 real findings; one per run
    assert s["found_per_finding"] == {"mdd": 2, "cat3": 1, "aql": 1, "notified": 1}
    assert [u["problem"] for u in s["unlabelled_problems"]] == ["new thing"]


def test_last_valid_review_in_a_debug_log(tmp_path):
    good = Review(problems=[Problem(quote="q", page=1, other_quote=None, other_page=None,
                                    kind="other", severity="minor", problem="x")])
    log = tmp_path / "doc.llm.raw.txt"
    log.write_text("--- ProseFacts attempt 1 ---\n{}\n--- Review attempt 1 ---\n{\"problems\": [\n"
                   f"--- Review attempt 2 ---\n{good.model_dump_json()}\n", encoding="utf-8")
    assert last_review_in_log(log) == good


@pytest.mark.parametrize("path", sorted(Path(__file__).resolve().parent.parent.joinpath(LABELS).glob("*.json")),
                         ids=lambda p: p.stem)
def test_label_files_are_valid(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    ids = [f["id"] for f in data["findings"]]
    assert len(ids) == len(set(ids)), "finding ids must be unique"
    for f in data["findings"]:
        assert f["verdict"] in {"real", "false", "unsure"}, f["id"]
        assert f["match"] and all(group and all(isinstance(w, str) and w for w in group)
                                  for group in f["match"]), f["id"]
        assert f.get("note"), f"{f['id']}: say why, so the verdict can be checked"
