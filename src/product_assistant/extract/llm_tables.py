"""Hybrid table extraction: the rules first, an LLM for the gaps.

The rules are exact where they match a layout (Hartmann: 100%), but scored 44% on
the two unseen data sheets: they missed length, thickness, packaging and standards.
This step asks the LLM for the per-size values and the standards, with evidence,
and merges them into the product:

    rules have a value, LLM agrees      -> keep it (counted as confirmed)
    rules have a value, LLM disagrees   -> keep the rules' value, report a conflict
    rules have no value, LLM supported  -> fill it from the LLM, with its quote
    LLM value not supported by its quote, or quote not in the document -> rejected
    LLM value 5x off the same field on the other sizes          -> not stored, reported

Every number must appear in its quote, together with its label. The model must not
convert units itself: a converted number cannot be checked against the document.

Usage (Ollama must be running; run extract/pdf_product.py and extract/llm_prose.py first):
    uv run extract-tables "data/raw/SW EcoTek PF-95BK glove.pdf"
Reads:   data/extracted/<file>.llm.products.json  (or <file>.products.json)
Writes:  data/extracted/<file>.hybrid.products.json
"""

import argparse
import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from product_assistant.llm import DEFAULT_MODEL, LLMCall, Usage, ask, make_call, run_tag
from product_assistant.extract.llm_prose import build_user_prompt
from product_assistant.text import normalise, page_texts, quote_found
from product_assistant.schema import Issue, Measurement, Product, Severity, SourceRef, ValueKind, Variant
from product_assistant.values import normalise_size


# ---------------------------------------------------------------------------
# What we ask for. Quote and page come before the value, as in llm_extract.
# ---------------------------------------------------------------------------

class NumFact(BaseModel):
    quote: str | None = Field(description="Exact words from the document with the label AND the number")
    page: int | None = Field(description="Page number the quote is on")
    value: float | None = Field(description="The number exactly as printed in the quote, or null")


class VariantRow(BaseModel):
    item_number: str = Field(description="The item / reference / product code, exactly as printed")
    size: str = Field(description="The size code, e.g. M or XL")
    length_mm: NumFact
    palm_width_mm: NumFact
    palm_thickness_mm: NumFact
    per_box: NumFact
    boxes_per_case: NumFact


class StandardFact(BaseModel):
    quote: str = Field(description="Exact words from the document containing the standard code")
    page: int
    code: str = Field(description="The standard code as printed, e.g. 'EN 455-2' or 'ASTM D6319-19'")


class TableFacts(BaseModel):
    variants: list[VariantRow]
    standards: list[StandardFact]


TABLES_PROMPT = """You extract per-size product data from a medical glove data sheet.

For EACH size in the document (each has its own item number / product code), give:
length_mm, palm_width_mm, palm_thickness_mm, per_box, boxes_per_case.

Rules:
- Use ONLY the document text.
- For each value, FIRST copy a quote EXACTLY from the document (at most 20 words) that
  contains BOTH the label and the number, e.g. "Palm Thickness (mm/mils) 0.07 / 2.8"
  or "100 gloves per box". THEN give the page, THEN the value.
- In a table where the label is only in the column header, quote the size's WHOLE row,
  starting with its item number, e.g. "N716884 L 8½ – 9 4.3" 108mm".
- Lengths, widths and thicknesses in millimetres. If the document gives both inches and
  millimetres, use the millimetre number exactly as printed. Never convert units
  yourself: if only inches are printed, set the value to null.
- If a value is given once for the whole product (not per size), repeat it for every
  size, with the same quote.
- per_box: gloves in one box or dispenser. boxes_per_case: boxes or dispensers per case
  or carton. If one size has an exception anywhere in the document, use the exception
  for that size.
- If the document does not state a value, set quote, page and value to null.

standards: every EN, ISO and ASTM standard code the document lists, each once, as
printed (with the year if printed). Not directives, regulations or laws."""

FIELDS = {  # answer field -> (measurement name, unit, key words the quote must contain)
    "length_mm": ("length", "mm", ["length"]),
    "palm_width_mm": ("palm_width", "mm", ["width"]),
    "palm_thickness_mm": ("palm_thickness", "mm", ["palm", "thick"]),
    "per_box": ("per_box", None, ["box", "dispenser", "piece", "gloves"]),
    "boxes_per_case": ("boxes_per_case", None, ["case", "carton"]),
}


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def numbers_in(text: str) -> list[float]:
    return [float(n.replace(",", ".")) for n in re.findall(r"\d+(?:[.,]\d+)?", text)]


def close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-6, 0.005 * abs(b))


def number_unsupported(field: str, value: float, quote: str | None) -> str | None:
    """Why the quote does not support the number, or None if it does."""
    q = normalise(quote or "")
    words = FIELDS[field][2]
    if not any(re.search(rf"\b{re.escape(w)}", q) for w in words):
        return f"the quote has no label ({' / '.join(words)})"
    if not any(close(n, value) for n in numbers_in(q)):
        return f"the number {value:g} is not in the quote"
    return None


def row_unsupported(field: str, value: float, quote: str | None, item_number: str,
                    pages: list[str], page: int | None) -> str | None:
    """Why a quote WITHOUT a label is not this size's own table row, or None if it is.

    In a table, the label is often only in the column header ("Palm width") and each
    row holds just the item number and the values: 'N716884 L 8½ – 9 4.3" 108mm'.
    We accept such a quote only if (1) it contains this variant's item number, so it is
    this size's row, (2) the number is in the row outside the item number (so '4' in
    '942 195/4' never counts), and (3) the label is on the same page, as a header.
    It cannot prove WHICH column the number is in: the rules' values and the outlier
    check remain the guard against a number from the wrong column.
    """
    if not quote:
        return "there is no quote"
    item = key(item_number)
    pattern = r"\s*".join(re.escape(c) for c in item)
    lower = quote.lower()
    if not item or not re.search(pattern, lower):
        return "it is not the size's table row (no item number)"
    rest = re.sub(pattern, " ", lower)
    if not any(close(n, value) for n in numbers_in(rest)):
        return f"the number {value:g} is not in the row"
    found_on = quote_found(quote, pages, page)
    if found_on is None:
        return "the quote is not in the document"
    page_text = normalise(pages[found_on - 1])
    words = FIELDS[field][2]
    if not any(re.search(rf"\b{re.escape(w)}", page_text) for w in words):
        return f"no column header with the label on page {found_on}"
    return None


def key(item: str) -> str:
    """Item numbers compared without spaces and case: '942 197/4' == '942197/4'."""
    return re.sub(r"\s+", "", item).lower()


def rules_value(product: Product, variant, name: str) -> float | None:
    """The rules' value for a field: on the variant, or shared on the product."""
    for m in list(variant.measurements) + list(product.attributes):
        if m.name == name and m.value is not None:
            return m.value
    return None


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------

# A national body's adoption of an EN or ISO standard keeps its prefix: BS EN 1186-9, DIN EN ISO 374-1
STANDARD_CODE = re.compile(r"^(?:(?:BS|DIN|NF|SS|UNE|NEN|ÖNORM|UNI)\s+)?(EN|ISO|ASTM|ANSI|IEC)\b", re.IGNORECASE)
OUTLIER_FACTOR = 5  # a filled value 5x above or below the other sizes is not stored


def outlier_reason(value: float, others: list[float]) -> str | None:
    """Why a value is implausible next to the same field on the other sizes, or None.

    Packaging and dimensions vary between sizes, but not by an order of magnitude:
    Ansell's XXL holds 90 gloves per box against 100 (normal), but the model's
    "900 boxes per case" against 10 for every other size was a misreading.
    """
    if len(others) < 2 or value <= 0:
        return None
    median = sorted(others)[len(others) // 2]
    if median <= 0:
        return None
    ratio = max(value / median, median / value)
    if ratio >= OUTLIER_FACTOR:
        return f"{value:g} is {ratio:.0f}x the other sizes' {median:g}"
    return None


def item_page(item_number: str, pages: list[str]) -> int | None:
    """The page an item number is printed on (spaces ignored), or None."""
    target = key(item_number)
    if len(target) < 4:  # too short to prove anything ("1", "S")
        return None
    for i, page in enumerate(pages, start=1):
        if target in re.sub(r"\s+", "", page.lower()):
            return i
    return None


def merge_tables(product: Product, facts: TableFacts, pages: list[str], file: str) -> dict:
    """Merge the LLM's table answer into the product, in two passes.

    Pass 1 checks every LLM value on its own (label and number in an existing quote).
    Pass 2 decides per value, now able to compare each size with the other sizes.
    """
    counts = {"confirmed": 0, "filled": 0, "conflict": 0, "rejected": 0, "outlier": 0,
              "unmatched": 0, "header_label": 0, "created": 0, "standards_added": 0,
              "standards_rejected": 0}
    by_item = {key(v.item_number): v for v in product.variants if v.item_number}

    def reject(severity, message, fact=None):
        product.issues.append(Issue(
            severity=severity, message=message,
            source=SourceRef(file=file, page=fact.page, raw_text=fact.quote) if fact else None))

    # The rules found no variants at all (a layout they do not know, like the RS Pro
    # sheet): let the LLM's rows create them, but only for item numbers printed in the
    # document. When the rules found variants, they decide the list (rows they do not
    # know stay "unmatched").
    if not product.variants:
        for row in facts.variants:
            found_on = item_page(row.item_number, pages)
            if found_on is None or key(row.item_number) in by_item:
                continue
            size = normalise_size(row.size)
            variant = Variant(key=row.item_number, item_number=row.item_number,
                              options={"size": size} if size else {})
            product.variants.append(variant)
            by_item[key(row.item_number)] = variant
            counts["created"] += 1
            reject(Severity.INFO, f"LLM tables: variant {row.item_number} ({size}) created from the "
                                  f"LLM's table reading; the item number is printed on page {found_on}; "
                                  f"the rules found no variants")

    # Pass 1: individually supported candidates
    candidates = []  # (variant, row, field, name, unit, fact, found_on)
    for row in facts.variants:
        variant = by_item.get(key(row.item_number))
        if variant is None:
            counts["unmatched"] += 1
            reject(Severity.WARNING,
                   f"LLM tables: item {row.item_number!r} ({row.size}) is not among the "
                   f"variants the rules found; ignored")
            continue
        for field, (name, unit, _) in FIELDS.items():
            fact: NumFact = getattr(row, field)
            if fact.value is None:
                continue
            reason = number_unsupported(field, fact.value, fact.quote)
            header = False
            if reason and reason.startswith("the quote has no label"):
                row_reason = row_unsupported(field, fact.value, fact.quote, row.item_number,
                                             pages, fact.page)
                if row_reason is None:
                    reason, header = None, True  # the size's own row; label in the header
                else:
                    reason = f"{reason} and {row_reason}"
            found_on = quote_found(fact.quote or "", pages, fact.page) if reason is None else None
            if reason is None and found_on is None:
                reason = "the quote is not in the document"
            if reason:
                counts["rejected"] += 1
                reject(Severity.INFO, f"LLM tables: {row.item_number} {name}: rejected "
                                      f"{fact.value:g} because {reason} (quote: {fact.quote!r})", fact)
                continue
            candidates.append((variant, row, field, name, unit, fact, found_on, header))

    # The best known value per (variant, field): the rules' value, else the LLM candidate
    known: dict[tuple[int, str], float] = {}
    for variant in product.variants:
        for name, _, _ in FIELDS.values():
            v = rules_value(product, variant, name)
            if v is not None:
                known[(id(variant), name)] = v
    for variant, _, _, name, _, fact, _, _ in candidates:
        known.setdefault((id(variant), name), fact.value)

    # Pass 2: decide
    for variant, row, field, name, unit, fact, found_on, header in candidates:
        label = f"{row.item_number} {name}"
        counts["header_label"] += header
        existing = rules_value(product, variant, name)
        if existing is not None:
            if close(existing, fact.value):
                counts["confirmed"] += 1
            else:
                counts["conflict"] += 1
                reject(Severity.WARNING, f"Conflict: {label}: the tables say {existing:g}, the LLM "
                                         f"says {fact.value:g}; kept the table value, please check", fact)
            continue
        others = [v for (vid, n), v in known.items() if n == name and vid != id(variant)]
        reason = outlier_reason(fact.value, others)
        if reason:
            counts["outlier"] += 1
            reject(Severity.WARNING, f"LLM tables: {label}: not stored, implausible: {reason} "
                                     f"(quote: {fact.quote!r}); please check", fact)
            continue
        variant.measurements.append(Measurement(
            name=name, kind=ValueKind.EXACT, value=fact.value, unit=unit,
            source=SourceRef(file=file, page=found_on, raw_text=fact.quote)))
        counts["filled"] += 1
        if header:
            reject(Severity.INFO, f"LLM tables: {label}: {fact.value:g} filled from its table row; "
                                  f"the label is only in the column header", fact)

    # Standards: only when the rules found none; only real standard codes
    have_standards = any(a.name == "standard" for a in product.attributes)
    seen: set[str] = set()
    for st in facts.standards:
        code = re.sub(r"\s+", " ", st.code).strip()
        if have_standards or normalise(code) in seen:
            continue
        if not STANDARD_CODE.match(code):
            # The prompt says "not directives, regulations or laws"; the model still
            # listed REACH, EU 2016/425 and FDA 21 CFR. Prompts guide; code enforces.
            counts["standards_rejected"] += 1
            reject(Severity.INFO, f"LLM tables: {code!r} is not an EN/ISO/ASTM/ANSI/IEC standard "
                                  f"code (a regulation?); left out")
            continue
        found_on = quote_found(st.quote, pages, st.page)
        if normalise(code) not in normalise(st.quote) or found_on is None:
            counts["standards_rejected"] += 1
            reject(Severity.INFO, f"LLM tables: standard {code!r} rejected: quote missing or does "
                                  f"not contain the code (quote: {st.quote!r})")
            continue
        seen.add(normalise(code))
        product.attributes.append(Measurement(
            name="standard", kind=ValueKind.TEXT, text=code,
            source=SourceRef(file=file, page=found_on, raw_text=st.quote)))
        counts["standards_added"] += 1
    return counts


def main(pdf_path: Path, model: str, call: LLMCall | None = None, debug: bool = False) -> Path:
    out_dir = Path("data/extracted")
    tag = run_tag(model)
    source = out_dir / f"{pdf_path.stem}{tag}.llm.products.json"
    if not source.exists():
        source = out_dir / f"{pdf_path.stem}.products.json"
    if not source.exists():
        raise SystemExit(f"Run extract/pdf_product.py (and extract/llm_prose.py) first: {source} is missing")
    product = Product.model_validate(json.loads(source.read_text(encoding="utf-8"))[0])

    raw_log = out_dir / f"{pdf_path.stem}{tag}.tables.raw.txt" if debug else None
    if raw_log is not None:
        raw_log.write_text("", encoding="utf-8")
    pages = page_texts(pdf_path)
    usage = Usage(model)
    facts, attempts, seconds = ask(call or make_call(model, usage, num_predict=6000),
                                   TableFacts, TABLES_PROMPT, build_user_prompt(pages), raw_log)
    counts = merge_tables(product, facts, pages, pdf_path.name)

    out_path = out_dir / f"{pdf_path.stem}{tag}.hybrid.products.json"
    out_path.write_text(json.dumps([product.model_dump(mode="json", exclude_defaults=True)],
                                   indent=2, ensure_ascii=False), encoding="utf-8")
    stats_path = out_dir / f"{pdf_path.stem}{tag}.stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {"model": model}
    stats["tables"] = usage.as_dict()
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"Tables with {model}: {seconds:.1f} s, {attempts} attempt(s), "
          f"{len(facts.variants)} variants, {len(facts.standards)} standards (read from {source.name})"
          + (f"  [{usage}]" if usage.calls else ""))
    print(f"  values: confirmed {counts['confirmed']}, filled {counts['filled']}, "
          f"conflict {counts['conflict']}, rejected {counts['rejected']}, "
          f"implausible {counts['outlier']}, unmatched variants {counts['unmatched']}, "
          f"variants created {counts['created']}, "
          f"label from column header {counts['header_label']}")
    print(f"  standards: added {counts['standards_added']}, rejected {counts['standards_rejected']}")
    for issue in product.issues:
        if issue.message.startswith(("Conflict", "LLM tables")):
            print(f"  {issue.severity.value.upper():7} {issue.message}")
    print(f"Wrote {out_path}")
    return out_path


def cli() -> None:
    """The command line (see the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help="Ollama model, or a Claude model such as claude-sonnet-5-5")
    parser.add_argument("--debug", action="store_true", help="save the raw model answer to a file")
    args = parser.parse_args()
    main(args.pdf, args.model, debug=args.debug)


if __name__ == "__main__":
    cli()
