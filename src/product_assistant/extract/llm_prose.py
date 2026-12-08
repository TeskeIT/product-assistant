"""Stage 7 (early): extract facts written in prose with a local LLM, and verify them.

Two separate calls, each with one clear job:

    1. EXTRACT  the facts that only appear in running text (latex-free, colour ...).
                Document only, no outside knowledge, no thinking, temperature 0.
    2. REVIEW   problems a product data manager should check (outdated regulations,
                contradictions), each marked major or minor. May use general
                knowledge. At most 10 problems, major first.

They were one call before. The prompt then said both "never use outside knowledge"
and "you MAY use general knowledge", and a thinking model got stuck in a loop over
that contradiction until its context window was full.

Every fact and every problem must come with a verbatim quote and a page number.
Quotes are checked against the PDF text in code; anything whose quote cannot be
found is kept but flagged, because the model may have made it up.

Usage (Ollama must be running):
    uv run extract-prose "data/raw/Hartmann Peha-soft nitrile fino.pdf"
    uv run extract-prose "data/raw/Hartmann Peha-soft nitrile fino.pdf" --model gemma4:12b
    uv run extract-prose "data/raw/Hartmann Peha-soft nitrile fino.pdf" --debug          # keep raw answers
    uv run extract-prose "data/raw/Hartmann Peha-soft nitrile fino.pdf" --think-review   # let the review think
Reads:   data/extracted/<file>.products.json      (the rule-based result)
Writes:  data/extracted/<file>.llm.products.json  (rules + LLM facts merged)
"""

import argparse
import json
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from product_assistant.schema import Issue, Measurement, Product, Severity, SourceRef, ValueKind
from product_assistant.text import normalise, page_texts, quote_found
from product_assistant.llm import DEFAULT_MODEL, MAX_ATTEMPTS, LLMCall, Usage, ask, make_call, run_tag


# ---------------------------------------------------------------------------
# Call 1: the facts. Field order matters: the model writes its answer in this
# order, so the evidence (quote, page) comes BEFORE the value. Asking for the
# value first made it commit to true/false with no evidence, and it chose null.
# ---------------------------------------------------------------------------

class TextFact(BaseModel):
    quote: str | None = Field(description="Exact words copied from the document that state it")
    page: int | None = Field(description="Page number the quote is on")
    value: str | None = Field(description="The value, or null if the document does not state it")


class BoolFact(BaseModel):
    quote: str | None = Field(description="Exact words copied from the document that state it")
    page: int | None = Field(description="Page number the quote is on")
    value: bool | None = Field(
        description="true or false; descriptive wording counts as a statement "
                    "(\"X-free\" means free of X: true; \"non X\" means not X: false)")


class NumberFact(BaseModel):
    quote: str | None = Field(description="Exact words copied from the document that state it")
    page: int | None = Field(description="Page number the quote is on")
    value: float | None = Field(description="The number, or null if the document does not state it")


class ProseFacts(BaseModel):
    manufacturer: TextFact
    product_name: TextFact
    material: TextFact
    colour: TextFact
    powder_free: BoolFact
    latex_free: BoolFact
    sterile: BoolFact
    medical_device_class: TextFact
    ppe_category: TextFact
    shelf_life_years: NumberFact


EXTRACT_PROMPT = """You extract facts from a medical product data sheet.

Rules:
- Use ONLY the document text.
- For each fact, FIRST find the evidence: copy the quote EXACTLY from the document
  (at most 20 words) and give its page. THEN give the value that the quote supports.
- If the document does not state a fact, set quote, page and value to null.
- The quote must itself state the fact. Do not infer a fact from other facts
  (for example, the material does not tell you whether the product is latex-free).

How to write the values (the same guidelines the human answer key follows):
- manufacturer: the company name exactly as written in the document.
- product_name: the brand and model name or number of the product, as shown in the
  document's title or header (for example "BRAND X-100"); not the document type, and
  WITHOUT the company name (the manufacturer is a separate fact).
- material: as written in the product characteristics / material composition section.
- colour: one lower-case word, the colour of the product itself (not its packaging).
- medical_device_class and ppe_category: the roman numeral only, e.g. "I" or "III".
- shelf_life_years: a number of years.
- powder_free, latex_free, sterile: true or false. Product descriptions count as
  statements: a word like "X-free" in the product description means true for
  "X-free", and "non X" or "unX" means false for X. Only use null if the document
  says nothing about it at all."""


# ---------------------------------------------------------------------------
# Call 2: the review. Also evidence first, and a hard limit of 5 problems so
# the task has an end.
# ---------------------------------------------------------------------------

class Problem(BaseModel):
    quote: str = Field(description="Exact words copied from the document that show the problem")
    page: int = Field(description="Page number the quote is on")
    other_quote: str | None = Field(
        description="For a contradiction: the conflicting words, copied exactly; otherwise null")
    other_page: int | None = Field(description="Page of other_quote, or null")
    kind: Literal["outdated_reference", "contradiction", "missing_information", "other"]
    severity: Literal["major", "minor"] = Field(
        description="major: could lead to a wrong or non-compliant product record; "
                    "minor: inconsistent wording or detail that does not change the meaning")
    problem: str = Field(description="One sentence explaining the problem")


MAX_PROBLEMS = 10


class Review(BaseModel):
    problems: list[Problem] = Field(
        max_length=MAX_PROBLEMS,
        description=f"At most {MAX_PROBLEMS} problems, major ones first; empty if none")


REVIEW_PROMPT = f"""You review a medical product data sheet for a product data manager.

Your job is to FIND problems, not to decide which ones matter: the product data
manager decides that. List up to {MAX_PROBLEMS} problems, major ones first, for example:
- outdated_reference: the document relies on a directive, regulation or standard that
  has since been replaced. Use your general knowledge to know what was replaced.
- contradiction: two places in the document say different things, even slightly
  different wording for the same property. Quote both.
- missing_information: something essential for this kind of product is not stated.

Mark each problem's severity:
- major: could lead to a wrong or non-compliant product record.
- minor: inconsistent wording or a detail that does not change the meaning.
Report minor problems too, marked minor. Do not leave a problem out because it is minor.

Report only real problems. A short list, or an empty one, is a normal result.
Do NOT fill the list to reach the limit, and do not report doubtful problems you
are unsure about.

Procedure - follow it once, in this order, then stop:
1. Read the document once, page by page, noting problems as you go.
2. Do not go back to re-check pages you have already read.
3. Write the answer.

For each problem, FIRST copy the quote EXACTLY from the document (at most 20 words)
and give its page, THEN explain the problem in one sentence. If there is no second
quote, set other_quote and other_page to null.
Report each problem once. If there are no problems, return an empty list."""


# ---------------------------------------------------------------------------
# Document text and quote checking
# ---------------------------------------------------------------------------


def build_user_prompt(pages: list[str]) -> str:
    body = "\n\n".join(f"=== Page {i} ===\n{text.strip()}" for i, text in enumerate(pages, start=1))
    return f"Document:\n\n{body}\n\nAnswer as JSON."


# ---------------------------------------------------------------------------
# Providers: the same prompts, schemas and checks, run on a local model (Ollama)
# or on Claude (Anthropic API). A model name starting with "claude-" means Claude.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Support check: a quote that EXISTS is not necessarily a quote that SUPPORTS
# the value. On unseen documents the model quoted "Nitrile" as evidence for
# latex-free, and "CAT III Complex Design" (a PPE category) as the device class.
# Rule: the quote must contain the fact's key word, and for text facts the value.
# ---------------------------------------------------------------------------

KEY_WORDS: dict[str, list[str]] = {
    "powder_free": ["powder"],
    "latex_free": ["latex"],
    "sterile": ["steril"],
    "medical_device_class": ["class"],
    "ppe_category": ["categor", "cat"],
    "shelf_life_years": ["shelf", "expir"],
}
VALUE_IN_QUOTE = {"manufacturer", "product_name", "material", "colour",
                  "medical_device_class", "ppe_category", "shelf_life_years"}


def unsupported_reason(name: str, value: object, quote: str | None) -> str | None:
    """Why the quote does not support the value, or None if it does."""
    q = normalise(quote or "")
    # normalise() drops hyphens inside words ("Non-sterile" -> "nonsterile"), so the key
    # word would not start a word any more; also try with those hyphens as spaces
    spaced = re.sub(r"\s+", " ", (quote or "").lower().replace("-", " "))
    words = KEY_WORDS.get(name)
    if words and not any(re.search(rf"\b{re.escape(w)}", text) for w in words for text in (q, spaced)):
        return f"the quote does not mention {' or '.join(repr(w) for w in words)}"
    if name in VALUE_IN_QUOTE:
        v = value
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        tokens = normalise(str(v)).split()
        missing = [t for t in tokens if not re.search(rf"(?<!\w){re.escape(t)}(?!\w)", q)]
        if missing:
            return f"the quote does not contain {' '.join(missing)!r}"
    return None


# ---------------------------------------------------------------------------
# Merging into the rule-based product
# ---------------------------------------------------------------------------

def merge(product: Product, facts: ProseFacts, pages: list[str], file: str,
          fallback_name: str | None = None) -> dict:
    """Add the extracted facts to the product. Returns counts for the report.

    A value whose quote does not support it is REJECTED: not stored, only reported.
    A wrong "latex-free: true" in a medical product record is worse than an empty field.
    The product name from the LLM replaces the rules' name only when the rules fell
    back to the file name; a name the rules read from a table wins.
    """
    counts = {"stated": 0, "verified": 0, "unverified": 0, "unsupported": 0, "not_stated": 0}
    for name, fact in facts:
        if fact.value is None:
            counts["not_stated"] += 1
            continue
        counts["stated"] += 1

        reason = unsupported_reason(name, fact.value, fact.quote)
        if reason:
            counts["unsupported"] += 1
            product.issues.append(Issue(
                severity=Severity.WARNING,
                message=f"{name}: rejected {fact.value!r} because {reason} "
                        f"(quote: {fact.quote!r})",
                source=SourceRef(file=file, page=fact.page, raw_text=fact.quote)))
            continue

        found_on = quote_found(fact.quote or "", pages, fact.page)
        source = SourceRef(file=file, page=found_on or fact.page, raw_text=fact.quote)
        if found_on is None:
            counts["unverified"] += 1
            product.issues.append(Issue(
                severity=Severity.WARNING,
                message=f"{name}: quote not found in the document, value may be invented "
                        f"(model said {fact.value!r} from {fact.quote!r})",
                source=source))
        else:
            counts["verified"] += 1
            if fact.page and found_on != fact.page:
                product.issues.append(Issue(
                    severity=Severity.INFO,
                    message=f"{name}: quote is on page {found_on}, model said page {fact.page}",
                    source=source))

        if name == "product_name":
            clean = re.sub(r"\s+", " ", re.sub(r"[®™]", "", fact.value)).strip()
            # Safety net: the company is its own field, so drop it from the front of the
            # name ("Ansell MICROFLEX 92-134" -> "MICROFLEX 92-134"), if a name remains.
            company = product.manufacturer.split()[0] if product.manufacturer != "unknown" else ""
            if company and clean.lower().startswith(company.lower() + " "):
                clean = clean[len(company):].strip()
            if fallback_name is not None and product.name == fallback_name:
                product.name = clean
            elif normalise(clean) != normalise(product.name):
                product.issues.append(Issue(
                    severity=Severity.INFO,
                    message=f"product_name: the LLM read {clean!r}; kept {product.name!r} "
                            f"from the tables", source=source))
            continue
        if name == "manufacturer":
            product.manufacturer = fact.value
            # The rules could not find it; now that we have it, that warning is resolved.
            product.issues = [i for i in product.issues
                              if not i.message.startswith("Manufacturer is not in any table")]
            continue
        if isinstance(fact.value, bool):
            m = Measurement(name=name, kind=ValueKind.TEXT, text=str(fact.value).lower(), source=source)
        elif isinstance(fact.value, (int, float)):
            m = Measurement(name=name, kind=ValueKind.EXACT, value=fact.value,
                            unit="years" if name.endswith("_years") else None, source=source)
        else:
            m = Measurement(name=name, kind=ValueKind.TEXT, text=fact.value.strip(), source=source)
        product.attributes = [a for a in product.attributes if a.name != name] + [m]
    return counts


def add_review(product: Product, review: Review, pages: list[str], file: str, model: str) -> dict:
    """Add the review's problems as issues, with their quotes verified. Returns counts.

    Major problems become warnings, minor ones info. If the model used the whole
    allowance of MAX_PROBLEMS, a note says so: the limit may have cut problems off.
    """
    counts = {"problems": 0, "major": 0, "minor": 0, "verified": 0, "unverified": 0}
    seen: set[str] = set()
    for p in review.problems:
        if normalise(p.problem) in seen:  # the same problem twice
            continue
        seen.add(normalise(p.problem))
        counts["problems"] += 1
        found_on = quote_found(p.quote, pages, p.page)
        # Models often write "" and 0 instead of null for "no second quote".
        other = (p.other_quote or "").strip()
        other_ok = not other or quote_found(other, pages, p.other_page or None) is not None
        verified = found_on is not None and other_ok
        counts["verified" if verified else "unverified"] += 1
        counts[p.severity] += 1
        product.issues.append(Issue(
            severity=Severity.WARNING if p.severity == "major" else Severity.INFO,
            message=f"[{model} review, {p.severity} {p.kind}] {p.problem}"
                    + ("" if verified else " (quote not found in the document: check by hand)"),
            source=SourceRef(file=file, page=found_on or p.page, raw_text=p.quote)))
    if len(review.problems) >= MAX_PROBLEMS:
        product.issues.append(Issue(
            severity=Severity.INFO,
            message=f"[{model} review] hit its limit of {MAX_PROBLEMS} problems; there may be more"))
    return counts


def main(pdf_path: Path, model: str, call: LLMCall | None = None, debug: bool = False,
         think_extract: bool = False, think_review: bool = False) -> Path:
    rules_path = Path("data/extracted") / f"{pdf_path.stem}.products.json"
    if not rules_path.exists():
        raise SystemExit(f"Run the rule-based extractor first: {rules_path} is missing")
    product = Product.model_validate(json.loads(rules_path.read_text(encoding="utf-8"))[0])

    tag = run_tag(model)
    raw_log = rules_path.with_name(f"{pdf_path.stem}{tag}.llm.raw.txt") if debug else None
    thinking_log = rules_path.with_name(f"{pdf_path.stem}{tag}.llm.thinking.txt") if debug else None
    for log in (raw_log, thinking_log):
        if log is not None:
            log.write_text("", encoding="utf-8")

    pages = page_texts(pdf_path)
    user = build_user_prompt(pages)

    extract_usage, review_usage = Usage(model), Usage(model)
    extract_call = call or make_call(model, extract_usage, think_extract, thinking_log)
    facts, f_attempts, f_seconds = ask(extract_call, ProseFacts, EXTRACT_PROMPT, user, raw_log)
    fact_counts = merge(product, facts, pages, pdf_path.name, fallback_name=pdf_path.stem)

    # A failed review must never cost us a successful extraction: record it and go on.
    review_call = call or make_call(model, review_usage, think_review, thinking_log)
    try:
        review, r_attempts, r_seconds = ask(review_call, Review, REVIEW_PROMPT, user, raw_log)
        review_counts = add_review(product, review, pages, pdf_path.name, model)
        review_error = None
    except RuntimeError as e:
        review, r_attempts, r_seconds, review_counts = None, MAX_ATTEMPTS, 0.0, None
        review_error = str(e)
        product.issues.append(Issue(severity=Severity.WARNING,
                                    message=f"[{model} review] failed, document not reviewed: {e}"))

    out_path = rules_path.with_name(f"{pdf_path.stem}{tag}.llm.products.json")
    out_path.write_text(json.dumps([product.model_dump(mode="json", exclude_defaults=True)],
                                   indent=2, ensure_ascii=False), encoding="utf-8")
    stats_path = rules_path.with_name(f"{pdf_path.stem}{tag}.stats.json")
    stats_path.write_text(json.dumps({"model": model, "extract": extract_usage.as_dict(),
                                      "review": review_usage.as_dict()}, indent=2), encoding="utf-8")

    def onoff(b: bool) -> str:
        return "on" if b else "off"

    print(f"Extract with {model} (thinking {onoff(think_extract)}): "
          f"{f_seconds:.1f} s, {f_attempts} attempt(s)"
          + (f"  [{extract_usage}]" if extract_usage.calls else ""))
    print(f"  facts stated: {fact_counts['stated']}  verified quote: {fact_counts['verified']}  "
          f"unverified: {fact_counts['unverified']}  rejected (quote does not support it): "
          f"{fact_counts['unsupported']}  not in document: {fact_counts['not_stated']}")
    for name, fact in facts:
        flag = "  REJECTED" if fact.value is not None and unsupported_reason(
            name, fact.value, fact.quote) else ""
        print(f"  {name:22} {fact.value!r:28} p{fact.page}  \"{fact.quote}\"{flag}")
    print(f"Review with {model} (thinking {onoff(think_review)}): "
          + (f"FAILED after {r_attempts} attempts (extraction still saved)" if review_error
             else f"{r_seconds:.1f} s, {r_attempts} attempt(s)")
          + (f"  [{review_usage}]" if review_usage.calls else ""))
    if review is None:
        print(f"  {review_error}")
        print(f"Wrote {out_path}")
        return out_path
    print(f"  problems: {review_counts['problems']} ({review_counts['major']} major, "
          f"{review_counts['minor']} minor)  verified quote: {review_counts['verified']}  "
          f"unverified: {review_counts['unverified']}"
          + ("  - LIMIT REACHED" if len(review.problems) >= MAX_PROBLEMS else ""))
    for p in review.problems:
        print(f"  - [{p.severity} {p.kind}] {p.problem}  (p{p.page}: \"{p.quote}\")")
    print(f"Wrote {out_path}")
    if raw_log is not None:
        print(f"Raw model answers in {raw_log}")
        if thinking_log and thinking_log.stat().st_size:
            print(f"Model thinking in {thinking_log}")
    return out_path


def cli() -> None:
    """The command line (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="Ollama model, or a Claude model such as claude-sonnet-5-5")
    parser.add_argument("--debug", action="store_true", help="save raw answers and thinking to files")
    parser.add_argument("--think-extract", action="store_true", help="let the extraction call think")
    parser.add_argument("--think-review", action="store_true", help="let the review call think")
    args = parser.parse_args()
    main(args.pdf, args.model, debug=args.debug,
         think_extract=args.think_extract, think_review=args.think_review)


if __name__ == "__main__":
    cli()
