"""Measure EMDN classification against answer_keys/emdn_key.json.

    uv run emdn-eval                           # gemma4:12b: model-written query, sibling codes added
    uv run emdn-eval --model claude-haiku-5-5
    uv run emdn-eval --query text --no-expand  # the first version: the product text as query

Per product:
    in candidates  the right code is among the 15 search candidates (the pick's ceiling)
    exact          the right terminal code
    branch         a code in the right group (first five characters, e.g. Y1221 wheelchairs)
    not medical    said 'not a medical device': right only where the key has no code
    over-coded     gave a code to a product the key calls not a medical device
    unsure         no candidate fitted
Saved in data/emdn/<model>.json.
"""

import argparse
import json
import re
from pathlib import Path

from product_assistant.llm import DEFAULT_MODEL, Usage

KEY = Path("answer_keys/emdn_key.json")
OUT = Path("data/emdn")


def outcome(expected: str | None, decision: str) -> str:
    if expected is None:
        return {"not a medical device": "not medical (right)", "unsure": "unsure"}.get(decision, "over-coded")
    if decision == expected:
        return "exact"
    if decision == "not a medical device":
        return "not medical (wrong)"
    if decision == "unsure":
        return "unsure"
    return "branch" if decision[:5] == expected[:5] else "wrong"


def report(items: list[dict], results: list[dict], label: str) -> None:
    rows = [(i, r, outcome(i["code"], r["decision"])) for i, r in zip(items, results)]
    coded = [x for x in rows if x[0]["code"]]
    right = sum(o in ("exact", "not medical (right)") for _, _, o in rows)
    print(f"\n{label}")
    print(f"  right {right}/{len(rows)}: exact {sum(o == 'exact' for *_, o in rows)}/{len(coded)}, "
          f"right branch {sum(o in ('exact', 'branch') for *_, o in coded)}/{len(coded)}, "
          f"right code in the candidates {sum(i['code'] in r['candidates'] for i, r, _ in coded)}/{len(coded)}")
    print(f"  quotes found in the product text: {sum(r['quote_ok'] for _, r, _ in rows)}/{len(rows)}")
    if results and "query" in results[0]:
        print("  searched with: " + " | ".join(f"{i['id']}: {r['query'][:50]}" for i, r in zip(items, results)
                                              if "\n" not in r["query"]))
    print(f"\n{'id':4} {'outcome':20} {'expected':10} {'got':22} {'in cand.':8} product")
    for i, r, o in rows:
        flag = o if o in ("exact", "not medical (right)") else o.upper()
        cand = "-" if not i["code"] else ("yes" if i["code"] in r["candidates"] else "NO")
        got = r["decision"] if r["decision"] != "not a medical device" else "not medical"
        print(f"{i['id']:4} {flag:20} {i['code'] or 'none':10} {got:22} {cand:8} {i['product']}")
        if o not in ("exact", "not medical (right)"):
            reason = re.sub(r"\s+", " ", r["reason"])
            print(f"{'':5}{r['term'] or ''} | medical: {r['medical']} | {reason[:150]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--score", type=Path, help="score a saved run again instead of running")
    parser.add_argument("--query", choices=["text", "llm"], default="llm")
    parser.add_argument("--no-expand", dest="expand", action="store_false")
    args = parser.parse_args()
    items = json.loads(KEY.read_text(encoding="utf-8"))["items"]
    if args.score:
        saved = json.loads(args.score.read_text(encoding="utf-8"))
        report(items, saved["results"], f"{saved['model']} ({args.score})")
        return
    from product_assistant.classify.emdn import Classifier

    usage = Usage(args.model)
    classify = Classifier(args.model, usage, args.query, args.expand)
    results = []
    for n, item in enumerate(items, start=1):
        print(f"  {n}/{len(items)} {item['id']}", end="\r")
        results.append(classify(item["doc"], item["product"]))
    print()
    OUT.mkdir(parents=True, exist_ok=True)
    tag = ("" if args.query == "llm" else ".text-query") + ("" if args.expand else ".no-expand")
    path = OUT / (re.sub(r"[^\w.-]+", "-", args.model) + tag + ".json")
    path.write_text(json.dumps({"model": args.model, "usage": usage.as_dict(), "results": results},
                               indent=1, ensure_ascii=False), encoding="utf-8")
    report(items, results, f"{args.model}: {usage}  (saved in {path})")


if __name__ == "__main__":
    main()
