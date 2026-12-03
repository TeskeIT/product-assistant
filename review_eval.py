"""Measure the LLM review: how many reported problems are real (precision), and how many
known real problems it finds (recall), over several runs per model.

    uv run review_eval.py import gemma4:12b claude-haiku-5-5 claude-sonnet-5-5
    uv run review_eval.py run --runs 3 claude-haiku-5-5 claude-sonnet-5-5
    uv run review_eval.py score gemma4:12b claude-haiku-5-5 claude-sonnet-5-5

"import" saves the review answer from each model's existing --debug log as run 0.
"run" calls only the review step (same prompt and schema as llm_extract.py) N more times.
"score" matches every problem against the labelled findings in answer_keys/reviews/.
Claude models take no temperature setting, so their runs differ: one run says little.
"""

import argparse
import json
import re
import time
from pathlib import Path

from llm_extract import (MAX_PROBLEMS, REVIEW_PROMPT, Review, Usage, ask, build_user_prompt,
                         make_call, normalise, page_texts, quote_found, run_tag)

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["import", "run", "score"])
    parser.add_argument("models", nargs="+")
    parser.add_argument("--runs", type=int, default=3, help="review runs per model and document (run)")
    args = parser.parse_args()
    if args.command == "import":
        import_logs(args.models)
    elif args.command == "run":
        run_reviews(args.models, args.runs)
    else:
        score(args.models)
