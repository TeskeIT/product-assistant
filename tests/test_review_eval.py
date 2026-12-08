"""Tests for scoring the LLM review against labelled findings."""

import json
from pathlib import Path

import pytest

from product_assistant.extract.llm_prose import Problem, Review
from product_assistant.evaluate.review import LABELS, classify, last_review_in_log, matches, score_runs
from product_assistant.text import normalise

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


# --- Verify step -------------------------------------------------------------------

from product_assistant.evaluate import review as review_eval
from product_assistant.evaluate.review import Check, Verification, apply_verification


def test_apply_verification_drops_only_refuted_and_keeps_unchecked():
    problems = [p("a"), p("b"), p("c"), p("d")]
    verification = Verification(checks=[
        Check(number=1, evidence="stated on p2", verdict="refuted"),
        Check(number=2, evidence="p1 vs p2", verdict="confirmed"),
        Check(number=3, evidence="needs the current edition", verdict="outside_knowledge"),
    ])  # number 4 skipped by the verifier
    kept, dropped = apply_verification(problems, verification)
    assert [x["problem"] for x in kept] == ["b", "c", "d"]
    assert [x["problem"] for x in dropped] == ["a"]
    assert kept[2]["verdict"] == "not_checked"
    assert dropped[0]["verify_evidence"] == "stated on p2"


def test_verify_runs_writes_a_scorable_run_with_summed_cost(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stem = "SW EcoTek PF-95BK glove"
    monkeypatch.setattr(review_eval, "DOCUMENTS", {stem: "sw_ecotek_pf_95bk"})
    monkeypatch.setattr(review_eval, "page_texts", lambda pdf: ["page one"])
    (tmp_path / "data" / "reviews").mkdir(parents=True)
    run = {"model": "claude-sonnet-5-5", "document": stem, "run": 1,
           "usage": {"calls": 1, "input_tokens": 3000, "output_tokens": 1000, "seconds": 10.0, "cost_usd": 0.02},
           "problems": [p("REACH is outdated"), p("EN 455 malformed")]}
    review_eval.run_path(stem, "claude-sonnet-5-5", 1).write_text(json.dumps(run), encoding="utf-8")

    answer = Verification(checks=[Check(number=1, evidence="current", verdict="refuted"),
                                  Check(number=2, evidence="EN 455-2000-2015", verdict="confirmed")])

    def fake_make_call(model, usage=None, *a, **k):
        def call(system, user, schema):
            assert "Problems to check:\n1. [other] REACH is outdated" in user
            usage.add(4000, 300, 2.0)
            return answer.model_dump_json()
        return call
    monkeypatch.setattr(review_eval, "make_call", fake_make_call)

    review_eval.verify_runs("claude-sonnet-5-5", "claude-haiku-5-5")
    name = review_eval.verified_name("claude-sonnet-5-5", "claude-haiku-5-5")
    out = json.loads(review_eval.run_path(stem, name, 1).read_text(encoding="utf-8"))
    assert [x["problem"] for x in out["problems"]] == ["EN 455 malformed"]
    assert [x["problem"] for x in out["dropped"]] == ["REACH is outdated"]
    assert out["usage"]["calls"] == 2 and out["usage"]["input_tokens"] == 7000
    assert out["usage"]["cost_usd"] == pytest.approx(0.02 + (4000 * 0.10 + 300 * 0.50) / 1e6)

    # the original reviewer's runs are not mixed up with the verified ones
    originals = sorted(review_eval.REVIEWS.glob(f"{stem}.{review_eval.model_slug('claude-sonnet-5-5')}.run*.json"))
    assert len(originals) == 1


def test_verify_with_thinking_is_its_own_model_and_asks_for_room(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    stem = "SW EcoTek PF-95BK glove"
    monkeypatch.setattr(review_eval, "DOCUMENTS", {stem: "sw_ecotek_pf_95bk"})
    monkeypatch.setattr(review_eval, "page_texts", lambda pdf: ["page one"])
    (tmp_path / "data" / "reviews").mkdir(parents=True)
    run = {"model": "claude-sonnet-5-5", "document": stem, "run": 0, "usage": None,
           "problems": [p("REACH is outdated")]}
    review_eval.run_path(stem, "claude-sonnet-5-5", 0).write_text(json.dumps(run), encoding="utf-8")
    seen = {}

    def fake_make_call(model, usage=None, think=False, thinking_log=None, num_predict=None):
        seen.update(think=think, thinking_log=thinking_log, num_predict=num_predict)
        return lambda system, user, schema: Verification(
            checks=[Check(number=1, evidence="current", verdict="refuted")]).model_dump_json()
    monkeypatch.setattr(review_eval, "make_call", fake_make_call)

    review_eval.verify_runs("claude-sonnet-5-5", "gemma4:12b", think=True)
    name = review_eval.verified_name("claude-sonnet-5-5", "gemma4:12b", think=True)
    assert name == "claude-sonnet-5-5+verify-gemma4:12b-think"
    out = review_eval.run_path(stem, name, 0)
    assert json.loads(out.read_text(encoding="utf-8"))["think"] is True
    assert seen["think"] is True and seen["num_predict"] == 12000
    assert seen["thinking_log"] == out.with_suffix(".thinking.txt")
    # the run without thinking is a different model and is not overwritten
    assert not review_eval.run_path(stem, review_eval.verified_name("claude-sonnet-5-5", "gemma4:12b"), 0).exists()
