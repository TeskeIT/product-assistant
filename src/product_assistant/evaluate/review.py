"""Measure the LLM review: how many reported problems are real (precision), and how many
known real problems it finds (recall), over several runs per model.

    uv run review-eval import gemma4:12b claude-haiku-5-5 claude-sonnet-5-5
    uv run review-eval run --runs 3 claude-haiku-5-5 claude-sonnet-5-5
    uv run review-eval verify claude-sonnet-5-5 --verifier claude-haiku-5-5
    uv run review-eval verify claude-sonnet-5-5 --verifier gemma4:12b --think
    uv run review-eval dropped claude-sonnet-5-5 --verifier claude-haiku-5-5
    uv run review-eval score claude-sonnet-5-5 claude-sonnet-5-5+verify-claude-haiku-5-5

"import" saves the review answer from each model's existing --debug log as run 0.
"run" calls only the review step (same prompt and schema as extract/llm_prose.py) N more times.
"verify" lets a second model check every saved problem against the document and drops the
ones the document refutes; the result is scored as its own model, "<reviewer>+verify-<verifier>".
"dropped" shows what the verifier removed, and whether that was right according to the labels.
"score" matches every problem against the labelled findings in answer_keys/reviews/.
Claude models take no temperature setting, so their runs differ: one run says little.
"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from product_assistant.extract.llm_prose import MAX_PROBLEMS, REVIEW_PROMPT, Review, build_user_prompt
from product_assistant.llm import Usage, ask, make_call, run_tag
from product_assistant.text import normalise, page_texts, quote_found

RAW = Path("data/raw")
EXTRACTED = Path("data/extracted")
REVIEWS = Path("data/reviews")
LABELS = Path("answer_keys/reviews")

DOCUMENTS = {  # PDF stem: label file
    "Hartmann Peha-soft nitrile fino": "hartmann_peha_soft_nitrile_fino",
    "SW EcoTek PF-95BK glove": "sw_ecotek_pf_95bk",
    "Ansell Microflex 92-134 glove": "ansell_microflex_92_134",
}


# ---------------------------------------------------------------------------
# Matching problems to labelled findings
# ---------------------------------------------------------------------------

def problem_text(problem: dict) -> str:
    return normalise(" ".join(str(problem.get(k) or "") for k in ("problem", "quote", "other_quote")))


def matches(finding: dict, text: str) -> bool:
    """Every group needs at least one of its words in the text."""
    return all(any(normalise(word) in text for word in group) for group in finding["match"])


def classify(problem: dict, findings: list[dict]) -> tuple[str, list[str]]:
    """The verdict for one reported problem, and the findings it matched.

    One false claim makes the whole problem false: a reader cannot tell which half to
    trust. Otherwise one real finding makes it real. Only-unsure stays unsure.
    """
    text = problem_text(problem)
    hit = [f for f in findings if matches(f, text)]
    verdicts = {f["verdict"] for f in hit}
    verdict = ("false" if "false" in verdicts else "real" if "real" in verdicts
               else "unsure" if hit else "unlabelled")
    return verdict, [f["id"] for f in hit]


def score_runs(runs: list[dict], findings: list[dict]) -> dict:
    real_ids = {f["id"] for f in findings if f["verdict"] == "real"}
    counts = {"real": 0, "false": 0, "unsure": 0, "unlabelled": 0}
    recalls, found_per_finding, unlabelled = [], {}, []
    for run in runs:
        found = set()
        for p in run["problems"]:
            verdict, ids = classify(p, findings)
            counts[verdict] += 1
            for i in ids:
                found_per_finding[i] = found_per_finding.get(i, 0) + 1
            if verdict == "real":
                found |= set(ids) & real_ids
            if verdict == "unlabelled":
                unlabelled.append(p)
        recalls.append(len(found) / len(real_ids) if real_ids else 0.0)
    judged = counts["real"] + counts["false"]
    return {
        "runs": len(runs),
        "problems": sum(counts.values()),
        **counts,
        "precision": counts["real"] / judged if judged else None,
        "recall": sum(recalls) / len(recalls) if recalls else None,
        "found_per_finding": found_per_finding,
        "unlabelled_problems": unlabelled,
    }


def load_findings(stem: str) -> list[dict]:
    path = LABELS / f"{DOCUMENTS[stem]}.json"
    return json.loads(path.read_text(encoding="utf-8"))["findings"]


# ---------------------------------------------------------------------------
# Getting reviews: import from logs, or run the review step on its own
# ---------------------------------------------------------------------------

def model_slug(model: str) -> str:
    return re.sub(r"[^\w.-]+", "-", model)


def run_path(stem: str, model: str, run: int) -> Path:
    return REVIEWS / f"{stem}.{model_slug(model)}.run{run}.json"


def save_run(stem: str, model: str, run: int, review: Review, pages: list[str],
             usage: dict | None, seconds: float | None) -> Path:
    problems = []
    for p in review.problems:
        d = p.model_dump()
        d["quote_verified"] = quote_found(p.quote, pages, p.page) is not None
        problems.append(d)
    REVIEWS.mkdir(parents=True, exist_ok=True)
    path = run_path(stem, model, run)
    path.write_text(json.dumps({"model": model, "document": stem, "run": run, "usage": usage,
                                "seconds": seconds, "hit_limit": len(problems) >= MAX_PROBLEMS,
                                "problems": problems}, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return path


def last_review_in_log(log: Path) -> Review | None:
    parts = re.split(r"^--- Review attempt \d+ ---$", log.read_text(encoding="utf-8"), flags=re.M)[1:]
    for part in reversed(parts):
        body = re.split(r"^--- ", part.strip(), flags=re.M)[0].strip()
        try:
            return Review.model_validate_json(body)
        except ValueError:
            continue
    return None


def import_logs(models: list[str]) -> None:
    for model in models:
        for stem in DOCUMENTS:
            log = EXTRACTED / f"{stem}{run_tag(model)}.llm.raw.txt"
            review = last_review_in_log(log) if log.exists() else None
            if review is None:
                print(f"{model:20} {stem:34} no review in {log.name}")
                continue
            stats = EXTRACTED / f"{stem}{run_tag(model)}.stats.json"
            usage = json.loads(stats.read_text(encoding="utf-8")).get("review") if stats.exists() else None
            path = save_run(stem, model, 0, review, page_texts(RAW / f"{stem}.pdf"), usage,
                            usage["seconds"] if usage else None)
            print(f"{model:20} {stem:34} {len(review.problems)} problems -> {path.name}")


def run_reviews(models: list[str], runs: int) -> None:
    for model in models:
        for stem in DOCUMENTS:
            pages = page_texts(RAW / f"{stem}.pdf")
            user = build_user_prompt(pages)
            existing = [int(p.stem.rsplit("run", 1)[1])
                        for p in REVIEWS.glob(f"{stem}.{model_slug(model)}.run*.json")]
            start = max(existing, default=0) + 1
            for run in range(start, start + runs):
                usage = Usage(model)
                started = time.perf_counter()
                try:
                    review, attempts, _ = ask(make_call(model, usage), Review, REVIEW_PROMPT, user)
                except RuntimeError as e:
                    print(f"{model:20} {stem:34} run {run}: FAILED {e}")
                    continue
                save_run(stem, model, run, review, pages, usage.as_dict(),
                         time.perf_counter() - started)
                print(f"{model:20} {stem:34} run {run}: {len(review.problems)} problems, "
                      f"{attempts} attempt(s)  [{usage}]")


# ---------------------------------------------------------------------------
# Verify: a second call checks each reported problem against the document
# ---------------------------------------------------------------------------

class Check(BaseModel):
    number: int = Field(description="The problem's number in the list")
    evidence: str = Field(description="The decisive words from the document, copied exactly, "
                                      "or the arithmetic; at most 40 words")
    verdict: Literal["confirmed", "refuted", "outside_knowledge"]


class Verification(BaseModel):
    checks: list[Check] = Field(description="One check per problem, in the same order")


VERIFY_PROMPT = """You check problems that a reviewer reported in a medical product data sheet.
The reviewer is often wrong: it misreads tables, miscounts, and calls two different
things a contradiction. Your job is to catch that, using ONLY the document.

For each numbered problem, decide:
- confirmed: the document's own text shows the problem as described.
- refuted: the document's text shows the claim is wrong. For example: the "missing"
  information is stated; the numbers do add up; the two passages describe different
  things (a norm requirement and a stricter own target, a storage instruction and a use
  warning, a code and its meaning); a value or a word was misread.
- outside_knowledge: the claim depends on facts that are not in the document, such as
  whether a standard edition or a regulation has been replaced. The document can
  neither confirm nor refute it.
If a problem makes several claims and ANY of them is refuted, the verdict is refuted.

For each problem, FIRST give the evidence (copy the decisive words from the document,
or show the arithmetic), THEN the verdict. Check every problem once, in order."""

VERDICTS_KEPT = {"confirmed", "outside_knowledge"}  # drop only what the document refutes


def verify_user_prompt(pages: list[str], problems: list[dict]) -> str:
    listed = "\n".join(
        f"{i}. [{p.get('kind', 'other')}] {p['problem']}  (quote, page {p.get('page')}: \"{p.get('quote', '')}\""
        + (f"; other quote, page {p['other_page']}: \"{p['other_quote']}\"" if p.get("other_quote") else "")
        + ")"
        for i, p in enumerate(problems, start=1))
    return build_user_prompt(pages).replace("\n\nAnswer as JSON.", f"\n\nProblems to check:\n{listed}\n\nAnswer as JSON.")


def apply_verification(problems: list[dict], verification: Verification) -> tuple[list[dict], list[dict]]:
    """Split problems into kept and dropped. A problem the verifier skipped is kept and
    marked: an unchecked problem is not a refuted one."""
    by_number = {c.number: c for c in verification.checks}
    kept, dropped = [], []
    for i, p in enumerate(problems, start=1):
        check = by_number.get(i)
        p = {**p, "verdict": check.verdict if check else "not_checked",
             "verify_evidence": check.evidence if check else None}
        (dropped if check and check.verdict not in VERDICTS_KEPT else kept).append(p)
    return kept, dropped


def verified_name(reviewer: str, verifier: str, think: bool = False) -> str:
    return f"{reviewer}+verify-{verifier}" + ("-think" if think else "")


def verify_runs(reviewer: str, verifier: str, think: bool = False) -> None:
    """think: let a local thinking model (gemma4) reason before it answers. Claude
    models ignore it here. The thinking goes to <run file>.thinking.txt to read later."""
    name = verified_name(reviewer, verifier, think)
    for stem in DOCUMENTS:
        pages = page_texts(RAW / f"{stem}.pdf")
        for path in sorted(REVIEWS.glob(f"{stem}.{model_slug(reviewer)}.run*.json")):
            run = json.loads(path.read_text(encoding="utf-8"))
            out = run_path(stem, name, run["run"])
            if out.exists():
                continue  # already verified; delete the file to verify again
            usage = Usage(verifier)
            started = time.perf_counter()
            problems = run["problems"]
            if problems:
                try:
                    # num_predict: Ollama caps answers at 2048 tokens by default; ten checks with
                    # evidence need more (Haiku wrote 2,100-3,600). With thinking, the thinking
                    # counts too: 12000 still fits the 16k context next to a ~3k-token prompt.
                    # Claude has its own limit.
                    thinking_log = out.with_suffix(".thinking.txt") if think else None
                    call = make_call(verifier, usage, think=think, thinking_log=thinking_log,
                                     num_predict=12000 if think else 8000)
                    verification, _, _ = ask(call, Verification, VERIFY_PROMPT,
                                             verify_user_prompt(pages, problems))
                except RuntimeError as e:
                    print(f"{name:40} {stem:34} run {run['run']}: FAILED {e}")
                    continue
                kept, dropped = apply_verification(problems, verification)
            else:
                kept, dropped = [], []
            # The cost of a verified review is the review plus the check
            review_usage = run.get("usage") or {}
            total = {k: (review_usage.get(k) or 0) + (usage.as_dict()[k] or 0)
                     for k in ("calls", "input_tokens", "output_tokens", "seconds", "cost_usd")}
            out.write_text(json.dumps({**run, "model": name, "usage": total, "verifier": verifier, "think": think,
                                       "verify_usage": usage.as_dict(), "problems": kept,
                                       "dropped": dropped}, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
            print(f"{name:40} {stem:34} run {run['run']}: kept {len(kept)}, dropped {len(dropped)}  [{usage}]")


def dropped_report(reviewer: str, verifier: str, think: bool = False) -> None:
    """Was each dropped problem really false? Uses the same labels as score."""
    name = verified_name(reviewer, verifier, think)
    tally = {"real": 0, "false": 0, "unsure": 0, "unlabelled": 0}
    for stem in DOCUMENTS:
        findings = load_findings(stem)
        for path in sorted(REVIEWS.glob(f"{stem}.{model_slug(name)}.run*.json")):
            for p in json.loads(path.read_text(encoding="utf-8")).get("dropped", []):
                verdict, _ = classify(p, findings)
                tally[verdict] += 1
                if verdict != "false":
                    print(f"  dropped a {verdict} problem [{stem}]: {p['problem'][:110]}")
                    print(f"      verifier: {p['verify_evidence']}")
    print(f"\nDropped by {verifier}: {tally['false']} false (good), {tally['real']} real (lost), "
          f"{tally['unsure']} unsure, {tally['unlabelled']} unlabelled")


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def pct(x: float | None) -> str:
    return "  -  " if x is None else f"{x:5.0%}"


def score(models: list[str], show_unlabelled: bool = True) -> None:
    header = (f"{'model':20} {'document':34} {'runs':>4} {'probs':>5} {'real':>4} {'false':>5} "
              f"{'unsure':>6} {'new':>4} {'prec':>5} {'recall':>6} {'$/run':>8}")
    print(header)
    print("-" * len(header))
    unlabelled_all = []
    for model in models:
        totals = {"real": 0, "false": 0, "recall": [], "cost": []}
        for stem in DOCUMENTS:
            files = sorted(REVIEWS.glob(f"{stem}.{model_slug(model)}.run*.json"))
            runs = [json.loads(p.read_text(encoding="utf-8")) for p in files]
            if not runs:
                print(f"{model:20} {stem:34} {'no runs':>4}")
                continue
            s = score_runs(runs, load_findings(stem))
            costs = [r["usage"]["cost_usd"] for r in runs if r.get("usage") and r["usage"].get("cost_usd") is not None]
            cost = sum(costs) / len(costs) if costs else None
            print(f"{model:20} {stem:34} {s['runs']:>4} {s['problems']:>5} {s['real']:>4} {s['false']:>5} "
                  f"{s['unsure']:>6} {s['unlabelled']:>4} {pct(s['precision'])} {pct(s['recall']):>6} "
                  f"{'?' if cost is None else f'${cost:.4f}':>8}")
            totals["real"] += s["real"]
            totals["false"] += s["false"]
            totals["recall"].append(s["recall"])
            if cost is not None:
                totals["cost"].append(cost)
            unlabelled_all += [(model, stem, p) for p in s["unlabelled_problems"]]
        judged = totals["real"] + totals["false"]
        precision = totals["real"] / judged if judged else None
        recall = sum(totals["recall"]) / len(totals["recall"]) if totals["recall"] else None
        print(f"{'':20} {'all documents':34} {'':>4} {'':>5} {totals['real']:>4} {totals['false']:>5} "
              f"{'':>6} {'':>4} {pct(precision)} {pct(recall):>6} "
              f"{f'${sum(totals['cost']):.4f}' if totals['cost'] else '?':>8}")
    print("\nprec: real / (real + false); unsure and new are left out. recall: share of the "
          "document's real findings found, averaged over runs. $/run: per review, per document.")
    if show_unlabelled and unlabelled_all:
        print(f"\n{len(unlabelled_all)} problem(s) match no finding: label them in answer_keys/reviews/")
        for model, stem, p in unlabelled_all:
            print(f"  [{model} | {stem}] {p['problem']}  (p{p['page']}: \"{p['quote']}\")")


def cli() -> None:
    """The command line (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["import", "run", "verify", "dropped", "score"])
    parser.add_argument("models", nargs="+", help="for verify and dropped: the reviewer models")
    parser.add_argument("--runs", type=int, default=3, help="review runs per model and document (run)")
    parser.add_argument("--verifier", default="claude-haiku-5-5", help="model that checks (verify, dropped)")
    parser.add_argument("--think", action="store_true",
                        help="verify and dropped: a local verifier thinks first (saved as <reviewer>+verify-<verifier>-think)")
    args = parser.parse_args()
    if args.command == "import":
        import_logs(args.models)
    elif args.command == "run":
        run_reviews(args.models, args.runs)
    elif args.command == "verify":
        if args.think and args.verifier.startswith("claude-"):
            parser.error("--think is for a local verifier; Claude models are not run with thinking here")
        for reviewer in args.models:
            verify_runs(reviewer, args.verifier, args.think)
    elif args.command == "dropped":
        for reviewer in args.models:
            dropped_report(reviewer, args.verifier, args.think)
    else:
        score(args.models)


if __name__ == "__main__":
    cli()
