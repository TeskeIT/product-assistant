"""Measure the question answering of rag.py against answer_keys/rag_questions.json.

    uv run rag_eval.py run                              # gemma4:12b, the local default
    uv run rag_eval.py run --model claude-haiku-5-5
    uv run rag_eval.py score data/rag/gemma4-12b.json   # score a saved run again

The model sets a status: answered, partly (answers part, says what is missing) or
not_in_sources.
Answerable questions (the key lists what the answer must contain):
    correct        not refused, and every group of the key's answer appears in the answer
    cited          a cited source holds the evidence (the same check as in retrieval_eval.py)
    false refusal  status not_in_sources
Unanswerable questions (key answer null):
    refused        status not_in_sources, or partly: it said the asked fact is missing
                   (read the 'partly' answers: the status is the model's own word)
    invented       status answered: a full answer anyway, from memory or by inference
Every answer:
    quotes ok      every claim's quote appears, exactly, in the source it cites
    unsupported    the answer was marked found but has no claims at all

Each run is saved in data/rag/<model>.json with the sources, so it can be read and scored
again without asking the model.
"""

import argparse
import json
import re
from pathlib import Path

from llm_extract import DEFAULT_MODEL, Usage, make_call
from retrieval_eval import has_evidence, squash

KEY = Path("answer_keys/rag_questions.json")
OUT = Path("data/rag")


def answer_contains(answer: str, groups: list[list[str]]) -> bool:
    text = squash(answer)
    return all(any(squash(alt) in text for alt in group) for group in groups)


def status_of(r: dict) -> str:
    """Runs saved before the status field had only found = true/false."""
    return r.get("status") or ("answered" if r["found"] else "not_in_sources")


def score_one(q: dict, r: dict) -> dict:
    status = status_of(r)
    s = {"id": q["id"], "answerable": q["answer"] is not None, "found": status != "not_in_sources", "status": status,
         "quotes_ok": r["all_quotes_ok"], "claims": len(r["claims"]),
         "bad_quotes": sum(c["status"] != "ok" for c in r["claims"])}
    if q["answer"] is None:
        s["outcome"] = {"answered": "invented", "partly": "refused, partly"}.get(status, "refused")
        return s
    if status == "not_in_sources":
        s["outcome"] = "false refusal"
        return s
    cited = {c["hit"] for c in r["claims"] if c["hit"]}
    s["cited"] = any(has_evidence(r["sources"][i - 1], q) for i in cited)
    s["retrieved"] = any(has_evidence(src, q) for src in r["sources"])
    s["outcome"] = "correct" if answer_contains(r["answer"], q["answer"]) else "wrong"
    return s


def report(questions: list[dict], results: list[dict], label: str) -> None:
    scores = [score_one(q, r) for q, r in zip(questions, results)]
    yes = [s for s in scores if s["answerable"]]
    no = [s for s in scores if not s["answerable"]]
    claims = sum(s["claims"] for s in scores)
    bad = sum(s["bad_quotes"] for s in scores)

    def pct(n: int, d: int) -> str:
        return f"{n}/{d} ({n / d:.0%})" if d else "-"

    print(f"\n{label}")
    print(f"  answerable {len(yes)}: correct {pct(sum(s['outcome'] == 'correct' for s in yes), len(yes))}, "
          f"cited the evidence {pct(sum(bool(s.get('cited')) for s in yes), len(yes))}, "
          f"false refusals {sum(s['outcome'] == 'false refusal' for s in yes)}")
    print(f"  unanswerable {len(no)}: refused {pct(sum(s['outcome'].startswith('refused') for s in no), len(no))} "
          f"(of which partly {sum(s['outcome'] == 'refused, partly' for s in no)}), "
          f"invented {sum(s['outcome'] == 'invented' for s in no)}")
    print(f"  quotes: {claims - bad}/{claims} found in the cited source; "
          f"answers with a bad quote {sum(s['bad_quotes'] > 0 for s in scores)}; "
          f"found without claims {sum(s['found'] and s['claims'] == 0 for s in scores)}")
    print(f"\n{'id':4} {'outcome':16} {'status':14} {'cited':6} {'in top5':7} {'quotes':7}  answer")
    for q, s, r in zip(questions, scores, results):
        cited = "" if "cited" not in s else ("yes" if s["cited"] else "NO")
        got = "" if "retrieved" not in s else ("yes" if s["retrieved"] else "NO")
        quotes = f"{s['claims'] - s['bad_quotes']}/{s['claims']}" if s["claims"] else "-"
        flag = s["outcome"] if s["outcome"] in ("correct", "refused", "refused, partly") else s["outcome"].upper()
        one_line = re.sub(r"\s+", " ", r["answer"])
        print(f"{q['id']:4} {flag:16} {s['status']:14} {cited:6} {got:7} {quotes:7}  {one_line[:90]}")
        for c in r["claims"]:
            if c["status"] != "ok":
                print(f"{'':59}{c['status']}: [{c['source']}] \"{c['quote'][:70]}\"")


def run(model: str, questions: list[dict], retriever=None, call=None,
        spec: str | None = None) -> tuple[list[dict], Usage]:
    from rag import RETRIEVAL, Retriever, answer_question

    usage = Usage(model)
    retriever = retriever or Retriever(spec or RETRIEVAL)
    call = call or make_call(model, usage)
    results = []
    for i, q in enumerate(questions, start=1):
        print(f"  {i}/{len(questions)} {q['id']}", end="\r")
        results.append(answer_question(q["question"], retriever, call))
    print()
    return results, usage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["run", "score"])
    parser.add_argument("file", nargs="?", type=Path, help="saved run, for score")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--only", nargs="+", help="question ids, e.g. g17 u7")
    parser.add_argument("--retrieval", help="another retrieval spec, e.g. "
                        "fixed:hybrid+records:hybrid/filter/rerank/diverse (saved under its own name)")
    args = parser.parse_args()
    questions = json.loads(KEY.read_text(encoding="utf-8"))["questions"]
    if args.only:
        questions = [q for q in questions if q["id"] in args.only]
    if args.command == "run":
        from rag import RETRIEVAL

        spec = args.retrieval or RETRIEVAL
        results, usage = run(args.model, questions, spec=spec)
        OUT.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^\w.-]+", "-", args.model)
        if spec != RETRIEVAL:
            name += "." + re.sub(r"[^\w]+", "-", spec.split("/", 1)[1] if "/" in spec else spec)
        path = OUT / (name + (".only" if args.only else "") + ".json")
        path.write_text(json.dumps({"model": args.model, "retrieval": spec, "usage": usage.as_dict(),
                                    "results": [r | {"id": q["id"]} for q, r in zip(questions, results)]},
                                   indent=1, ensure_ascii=False), encoding="utf-8")
        report(questions, results, f"{args.model}: {usage}  (saved in {path})")
    else:
        if not args.file:
            parser.error("score needs the saved run, e.g. data/rag/gemma4-12b.json")
        saved = json.loads(args.file.read_text(encoding="utf-8"))
        by_id = {r["id"]: r for r in saved["results"]}
        questions = [q for q in questions if q["id"] in by_id]
        report(questions, [by_id[q["id"]] for q in questions], f"{saved['model']} ({args.file})")


if __name__ == "__main__":
    main()
