"""Measure the question answering of answer/rag.py against answer_keys/rag_questions.json.

    uv run rag-eval run                              # gemma4:12b, the local default
    uv run rag-eval run --model claude-haiku-5-5
    uv run rag-eval score data/rag/gemma4-12b.json   # score a saved run again (chats too)
    uv run rag-eval chat                             # follow-up questions (conversations)
    uv run rag-eval chat --no-rewrite                # the same, searching the raw follow-up

The model sets a status: answered, partly (answers part, says what is missing) or
not_in_sources.
Answerable questions (the key lists what the answer must contain):
    correct        not refused, and every group of the key's answer appears in the answer
    cited          a cited source holds the evidence (the same check as in evaluate/retrieval.py)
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

from product_assistant.llm import DEFAULT_MODEL, Usage, make_call
from product_assistant.evaluate.retrieval import has_evidence, squash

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


FOLLOWUPS = Path("answer_keys/followup_conversations.json")


def rewrite_ok(turn: dict, searched: str) -> bool | None:
    if "rewrite_must" not in turn:
        return None
    text = squash(searched)
    must = all(any(squash(alt) in text for alt in group) for group in turn["rewrite_must"])
    must_not = any(squash(alt) in text for group in turn.get("rewrite_must_not", []) for alt in group)
    return must and not must_not


def turn_outcome(turn: dict, r: dict, doc: str | None = None) -> str:
    """doc: for a follow-up, the document the conversation is about. An answer that also
    cites other documents is 'off-topic': it holds the right value by listing everything."""
    status = status_of(r)
    if turn["answer"] is None:
        return {"answered": "invented", "partly": "refused, partly"}.get(status, "refused")
    if status == "not_in_sources":
        return "false refusal"
    if not answer_contains(r["answer"], turn["answer"]):
        return "wrong"
    cited = {r["sources"][c["hit"] - 1]["doc"] for c in r["claims"] if c.get("hit")}
    if doc and cited - {doc}:
        return "off-topic"
    return "correct"


def chat_report(conversations: list[dict], runs: list[list[dict]], label: str) -> None:
    first, follow = [], []
    print(f"\n{label}")
    print(f"\n{'turn':6} {'outcome':16} {'rewrite':8} searched for  ->  answer")
    for conv, results in zip(conversations, runs):
        for i, (turn, r) in enumerate(zip(conv["turns"], results)):
            outcome = turn_outcome(turn, r, conv.get("doc") if i else None)
            ok = rewrite_ok(turn, r["searched"])
            (follow if i else first).append((outcome, ok))
            flag = outcome if outcome in ("correct", "refused", "refused, partly") else outcome.upper()
            rw = "" if ok is None else ("ok" if ok else "MISSED")
            answer = re.sub(r"\s+", " ", r["answer"])
            print(f"{conv['id']}.{i + 1:<3} {flag:16} {rw:8} {r['searched'][:60]}  ->  {answer[:60]}")

    def good(rows):
        return sum(o in ("correct", "refused", "refused, partly") for o, _ in rows)

    print(f"\n  first questions: {good(first)}/{len(first)} right")
    print(f"  follow-ups:      {good(follow)}/{len(follow)} right "
          f"({sum(o == 'off-topic' for o, _ in follow)} off-topic: right value among other products), "
          f"rewrite kept what it had to {sum(bool(ok) for _, ok in follow)}/{len(follow)}")


def run_chats(model: str, rewrite: bool, spec: str | None = None) -> tuple[list[dict], list[list[dict]], Usage]:
    from product_assistant.answer.rag import RETRIEVAL, ChatSession, Retriever

    conversations = json.loads(FOLLOWUPS.read_text(encoding="utf-8"))["conversations"]
    usage = Usage(model)
    retriever, call = Retriever(spec or RETRIEVAL), make_call(model, usage)
    runs = []
    for conv in conversations:
        session = ChatSession(retriever, call, rewrite=rewrite)
        print(f"  {conv['id']}", end="\r")
        runs.append([session.ask(turn["question"]) for turn in conv["turns"]])
    print()
    return conversations, runs, usage


def run(model: str, questions: list[dict], retriever=None, call=None,
        spec: str | None = None) -> tuple[list[dict], Usage]:
    from product_assistant.answer.rag import RETRIEVAL, Retriever, answer_question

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
    parser.add_argument("command", choices=["run", "score", "chat"])
    parser.add_argument("--no-rewrite", action="store_true", help="chat: search the follow-up as typed")
    parser.add_argument("file", nargs="?", type=Path, help="saved run, for score")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--only", nargs="+", help="question ids, e.g. g17 u7")
    parser.add_argument("--retrieval", help="another retrieval spec, e.g. "
                        "fixed:hybrid+records:hybrid/filter/rerank/diverse (saved under its own name)")
    args = parser.parse_args()
    if args.command == "chat":
        conversations, runs, usage = run_chats(args.model, not args.no_rewrite, args.retrieval)
        OUT.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^\w.-]+", "-", args.model) + (".chat-raw" if args.no_rewrite else ".chat") + ".json"
        (OUT / name).write_text(json.dumps({"model": args.model, "rewrite": not args.no_rewrite,
                                            "usage": usage.as_dict(),
                                            "conversations": [{"id": c["id"], "turns": r}
                                                              for c, r in zip(conversations, runs)]},
                                           indent=1, ensure_ascii=False), encoding="utf-8")
        mode = "follow-ups searched as typed" if args.no_rewrite else "follow-ups rewritten first"
        chat_report(conversations, runs, f"{args.model}, {mode}: {usage}  (saved in {OUT / name})")
        return
    questions = json.loads(KEY.read_text(encoding="utf-8"))["questions"]
    if args.only:
        questions = [q for q in questions if q["id"] in args.only]
    if args.command == "run":
        from product_assistant.answer.rag import RETRIEVAL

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
        if "conversations" in saved:   # a saved chat run
            conversations = json.loads(FOLLOWUPS.read_text(encoding="utf-8"))["conversations"]
            turns = {c["id"]: c["turns"] for c in saved["conversations"]}
            mode = "rewritten first" if saved.get("rewrite", True) else "searched as typed"
            chat_report(conversations, [turns[c["id"]] for c in conversations],
                        f"{saved['model']}, follow-ups {mode} ({args.file})")
            return
        by_id = {r["id"]: r for r in saved["results"]}
        questions = [q for q in questions if q["id"] in by_id]
        report(questions, [by_id[q["id"]] for q in questions], f"{saved['model']} ({args.file})")


if __name__ == "__main__":
    main()
