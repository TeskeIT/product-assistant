"""Run the LLM steps with one or more models and compare them on the same documents.

    uv run compare-models run gemma4:12b claude-haiku-5-5 claude-sonnet-5-5
    uv run compare-models report gemma4:12b claude-haiku-5-5 claude-sonnet-5-5

"run" does, per model and document: llm_extract (prose facts + review), then
llm_tables (hybrid tables). The rule-based step runs first if its output is missing.
"report" scores every model's hybrid result with the same evaluator and answer keys,
and adds time, tokens and cost from the .stats.json files the runs wrote.
Everything except the model is identical: prompts, schemas, support checks, merging.
"""

import contextlib
import io
import json
import sys
from pathlib import Path

from product_assistant.evaluate import extraction as evaluate
from product_assistant.extract import pdf_product as extract_pdf_product
from product_assistant.extract import llm_prose as llm_extract
from product_assistant.extract import llm_tables
from product_assistant.llm import run_tag

RAW = Path("data/raw")
EXTRACTED = Path("data/extracted")
KEYS = Path("answer_keys")

DOCUMENTS = {  # PDF stem: answer key
    "Hartmann Peha-soft nitrile fino": "hartmann_peha_soft_nitrile_fino",
    "SW EcoTek PF-95BK glove": "sw_ecotek_pf_95bk",
    "Ansell Microflex 92-134 glove": "ansell_microflex_92_134",
}


def run(models: list[str]) -> None:
    for model in models:
        for stem in DOCUMENTS:
            pdf = RAW / f"{stem}.pdf"
            print(f"\n===== {model} | {stem} =====")
            if not (EXTRACTED / f"{stem}.products.json").exists():
                extract_pdf_product.main(pdf)
            try:
                llm_extract.main(pdf, model, debug=True)
                llm_tables.main(pdf, model, debug=True)
            except Exception as e:  # one failing model or document must not stop the rest
                print(f"FAILED: {type(e).__name__}: {e}")


def score(model: str, stem: str) -> dict | None:
    path = EXTRACTED / f"{stem}{run_tag(model)}.hybrid.products.json"
    if not path.exists():
        return None
    products = json.loads(path.read_text(encoding="utf-8"))
    key = json.loads((KEYS / f"{DOCUMENTS[stem]}.json").read_text(encoding="utf-8"))
    with contextlib.redirect_stdout(io.StringIO()):  # the evaluator prints details; we want totals
        gloves = evaluate.evaluate_gloves(products, key)
        facts = evaluate.evaluate_product_facts(products, key)
    stats_path = EXTRACTED / f"{stem}{run_tag(model)}.stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    steps = [stats[s] for s in ("extract", "review", "tables") if s in stats]
    # Review problems are stored as "[<model> review, <severity> <kind>] ..."; the notes
    # "[<model> review] hit its limit" and "... failed" are not problems.
    review_issues = [i for i in products[0].get("issues", [])
                     if i["message"].startswith(f"[{model} review, ")]
    costs = [s["cost_usd"] for s in steps]
    return {
        "sizes": f"{gloves['correct']}/{gloves['total']}",
        "facts": f"{facts['correct']}/{facts['total']}",
        "review": len(review_issues),
        "seconds": sum(s["seconds"] for s in steps) if steps else None,
        "tokens": sum(s["input_tokens"] + s["output_tokens"] for s in steps) if steps else None,
        "cost": None if not steps or None in costs else sum(costs),
    }


def report(models: list[str]) -> None:
    header = f"{'model':20} {'document':34} {'sizes':>7} {'facts':>6} {'review':>6} {'time':>7} {'tokens':>7} {'cost':>9}"
    print(header)
    print("-" * len(header))
    for model in models:
        total_cost, total_seconds = 0.0, 0.0
        for stem in DOCUMENTS:
            s = score(model, stem)
            if s is None:
                print(f"{model:20} {stem:34} {'not run':>7}")
                continue
            seconds = "?" if s["seconds"] is None else f"{s['seconds']:.0f} s"
            tokens = "?" if s["tokens"] is None else str(s["tokens"])
            cost = "?" if s["cost"] is None else f"${s['cost']:.4f}"
            print(f"{model:20} {stem:34} {s['sizes']:>7} {s['facts']:>6} {s['review']:>6} "
                  f"{seconds:>7} {tokens:>7} {cost:>9}")
            total_seconds += s["seconds"] or 0
            total_cost += s["cost"] or 0
        print(f"{'':20} {'total':34} {'':>7} {'':>6} {'':>6} {total_seconds:>5.0f} s {'':>7} ${total_cost:>8.4f}")
    print("\nsizes: per-size values correct; facts: product facts correct (name, manufacturer, "
          "prose facts, standards...), each scored once; review: problems the review reported "
          "(check them by eye: count is not quality); time includes retries.")


def cli() -> None:
    """The command line (see the module docstring)."""
    if len(sys.argv) < 3 or sys.argv[1] not in ("run", "report"):
        sys.exit(__doc__)
    {"run": run, "report": report}[sys.argv[1]](sys.argv[2:])


if __name__ == "__main__":
    cli()
