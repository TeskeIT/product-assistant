"""Step 7: score extracted products against the answer key.

Two sections, run when the extracted file contains matching products:
    gloves       - per item number, every field, plus the duplicate/discontinued traps
    wheelchairs  - per model, every measurement, including its kind (exact/max/range)

Usage:
    uv run evaluate-extraction data/extracted/messy_catalogue.Gloves.products.json \
                       data/synthetic/messy_catalogue_answer_key.json
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def measurement(variant: dict, name: str) -> dict | None:
    return next((m for m in variant.get("measurements", []) if m["name"] == name), None)


def close(a: float, b: float, abs_tol: float = 0.001, rel_tol: float = 0.0) -> bool:
    return abs(a - b) <= max(abs_tol, rel_tol * abs(b))


def print_scores(title: str, per_field: dict[str, list[int]]) -> None:
    total_ok = sum(c for c, _ in per_field.values())
    total = sum(t for _, t in per_field.values())
    print(f"{title}: {total_ok}/{total} = {total_ok / total:.1%}\n" if total else f"{title}: nothing to score")
    for f, (c, t) in per_field.items():
        bar = "#" * round(20 * c / t) if t else ""
        print(f"  {f:20} {c:3}/{t:<3} {bar}")


# ---------------------------------------------------------------------------
# Gloves: compared per item number
# ---------------------------------------------------------------------------

GLOVE_FIELDS: dict[str, tuple[str, str]] = {
    "manufacturer": ("product", "manufacturer"),
    "product": ("product", "name"),
    "size": ("option", "size"),
    "colour": ("attribute", "colour"),
    "length_mm": ("measure", "length"),
    "palm_width_mm": ("measure", "palm_width"),
    "palm_thickness_mm": ("measure", "palm_thickness"),
    "per_box": ("measure", "per_box"),
    "boxes_per_case": ("measure", "boxes_per_case"),
    # Only in the hand-made PDF keys; scored when the key has them
    "hand_size_min": ("range_min", "hand_size"),
    "hand_size_max": ("range_max", "hand_size"),
    "palm_width_tolerance_mm": ("tolerance", "palm_width"),
}
# Inches were rounded in the source, hence 1.5 mm for lengths and widths.
GLOVE_TOLERANCE = defaultdict(lambda: 0.001, {"palm_width_mm": 1.5, "length_mm": 1.5})

# Facts that only appear in running text. Rules cannot reach them; an LLM can (Stage 7).
PROSE_FIELDS = {"manufacturer", "colour", "material", "powder_free", "latex_free", "sterile",
                "medical_device_class", "ppe_category", "shelf_life_years"}


def attribute(product: dict, name: str) -> dict | None:
    return next((a for a in product.get("attributes", []) if a["name"] == name), None)


def glove_value(product: dict, variant: dict, field: str):
    kind, name = GLOVE_FIELDS[field]
    if kind == "product":
        value = product.get(name)
        return None if value == "unknown" else value
    if kind == "option":
        return variant.get("options", {}).get(name)
    if kind == "attribute":
        attr = attribute(product, name)
        return attr.get("text") if attr else None
    # A measurement on the variant, or shared by all variants as a product attribute
    m = measurement(variant, name) or attribute(product, name)
    if not m:
        return None
    if kind == "range_min":
        return m.get("min")
    if kind == "range_max":
        return m.get("max")
    if kind == "tolerance":
        return m.get("tolerance_plus")
    return m.get("value")


def glove_matches(expected, actual, field: str) -> bool:
    if isinstance(expected, list):  # alternatives the document supports equally well
        return any(glove_matches(e, actual, field) for e in expected)
    if expected is None or actual is None:
        return expected is None and actual is None
    if isinstance(expected, (int, float)):
        return isinstance(actual, (int, float)) and close(actual, expected, GLOVE_TOLERANCE[field])
    return str(expected).strip().lower() == str(actual).strip().lower()


def evaluate_gloves(products: list[dict], key: dict) -> dict:
    found: dict[str, tuple[dict, dict]] = {}
    for p in products:
        for v in p.get("variants", []):
            if v.get("item_number"):
                found[v["item_number"]] = (p, v)

    expected_items = {e["item_number"] for e in key["active_glove_variants"]}
    # Score only the fields this answer key actually contains. A field the key also has
    # in its "product" section (manufacturer, product name, colour) is ONE fact about the
    # product: it is scored once there, not once per size, where a single naming choice
    # would count five or six times.
    product_level = set(key.get("product", {}))
    fields = [f for f in GLOVE_FIELDS
              if f not in product_level and any(f in e for e in key["active_glove_variants"])]
    per_field = {f: [0, 0] for f in fields}
    errors: list[str] = []

    for exp in key["active_glove_variants"]:
        item = exp["item_number"]
        if item not in found:
            errors.append(f"MISSING  {item}: not extracted")
            for f in fields:
                per_field[f][1] += 1
            continue
        product, variant = found[item]
        for f in fields:
            actual = glove_value(product, variant, f)
            ok = glove_matches(exp[f], actual, f)
            per_field[f][0] += ok
            per_field[f][1] += 1
            if not ok:
                errors.append(f"WRONG    {item} {f}: expected {exp[f]!r}, got {actual!r}")

    extra = sorted(set(found) - expected_items)
    errors += [f"EXTRA    {item}: extracted but not in the answer key" for item in extra]

    discontinued_leaked = sorted(set(found) & set(key.get("discontinued_item_numbers", [])))
    issues = [i["message"] for p in products for i in p.get("issues", [])]
    duplicate_flagged = any("appears more than once" in m for m in issues)

    print("=== GLOVES ===")
    print(f"Variants found: {len(expected_items & set(found))}/{len(expected_items)}   extra: {len(extra)}")
    print_scores("Field accuracy", per_field)
    prose = {f: s for f, s in per_field.items() if f in PROSE_FIELDS}
    if prose and any(c < t for c, t in prose.values()):
        table = {f: s for f, s in per_field.items() if f not in PROSE_FIELDS}
        t_ok, t_all = sum(c for c, _ in table.values()), sum(t for _, t in table.values())
        print(f"\n  of which table fields: {t_ok}/{t_all} = {t_ok / t_all:.1%}"
              f"   (prose fields {sorted(prose)} need Stage 7)")
    if "discontinued_item_numbers" in key or any("appears more than once" in m for m in issues):
        print("\nTraps:")
        print(f"  duplicate row flagged as issue:  {'yes' if duplicate_flagged else 'NO'}")
        print(f"  discontinued items left out:     "
              f"{'yes' if not discontinued_leaked else 'NO ' + str(discontinued_leaked)}")
    if errors:
        print(f"\n{len(errors)} problems:")
        for e in errors:
            print("  " + e)

    table_fields = {f: s for f, s in per_field.items() if f not in PROSE_FIELDS}
    return {
        "variants_found": len(expected_items & set(found)),
        "variants_expected": len(expected_items),
        "extra": len(extra),
        "correct": sum(c for c, _ in per_field.values()),
        "total": sum(t for _, t in per_field.values()),
        "table_correct": sum(c for c, _ in table_fields.values()),
        "table_total": sum(t for _, t in table_fields.values()),
        "duplicate_flagged": duplicate_flagged,
        "discontinued_leaked": discontinued_leaked,
    }


# ---------------------------------------------------------------------------
# Wheelchairs: compared per model, kind included
# ---------------------------------------------------------------------------

WHEELCHAIR_FIELDS = {
    "max_user_weight_kg": "max_user_weight",
    "total_mass_kg": "total_mass",
    "overall_width_mm": "overall_width",
    "overall_length_mm": "overall_length",
    "seat_width_mm": "seat_width",
    "turning_radius_mm": "turning_radius",
    "max_speed_kmh": "max_speed",
}
WHEELCHAIR_REL_TOL = 0.01  # 1 %: values given in lbs or inches were rounded in the source


def wheelchair_matches(expected, m: dict | None) -> tuple[bool, str]:
    """Compare an answer-key value (None, a number, or {kind, ...}) with a measurement."""
    if expected is None:
        return m is None, "expected nothing"
    if m is None:
        return False, "missing"
    if not isinstance(expected, dict):
        expected = {"kind": "exact", "value": expected}
    if m["kind"] != expected["kind"]:
        return False, f"kind {m['kind']!r}, expected {expected['kind']!r}"
    if expected["kind"] == "range":
        ok = close(m["min"], expected["min"], rel_tol=WHEELCHAIR_REL_TOL) and \
             close(m["max"], expected["max"], rel_tol=WHEELCHAIR_REL_TOL)
        return ok, f"range {m['min']}-{m['max']}"
    ok = close(m["value"], expected["value"], rel_tol=WHEELCHAIR_REL_TOL)
    return ok, f"value {m['value']}"


def evaluate_wheelchairs(products: list[dict], key: dict) -> dict:
    by_model = {p["name"]: p for p in products}
    per_field = {f: [0, 0] for f in WHEELCHAIR_FIELDS}
    errors: list[str] = []

    for exp in key["wheelchairs"]:
        product = by_model.get(exp["model"])
        variant = product["variants"][0] if product and product.get("variants") else {}
        if not product:
            errors.append(f"MISSING  {exp['model']}")
        elif product.get("manufacturer", "").lower() != exp["manufacturer"].lower():
            errors.append(f"WRONG    {exp['model']} manufacturer: {product.get('manufacturer')!r}")
        for f, name in WHEELCHAIR_FIELDS.items():
            ok, detail = wheelchair_matches(exp[f], measurement(variant, name))
            per_field[f][0] += ok
            per_field[f][1] += 1
            if not ok:
                errors.append(f"WRONG    {exp['model']} {f}: expected {exp[f]!r}, got {detail}")

    print("=== WHEELCHAIRS ===")
    print(f"Models found: {sum(e['model'] in by_model for e in key['wheelchairs'])}/{len(key['wheelchairs'])}")
    print_scores("Field accuracy (value and kind)", per_field)
    if errors:
        print(f"\n{len(errors)} problems:")
        for e in errors:
            print("  " + e)
    return {
        "models_found": sum(e["model"] in by_model for e in key["wheelchairs"]),
        "models_expected": len(key["wheelchairs"]),
        "correct": sum(c for c, _ in per_field.values()),
        "total": sum(t for _, t in per_field.values()),
    }


# ---------------------------------------------------------------------------
# Answer key validation: catch mistakes in the key before blaming the extractor
# ---------------------------------------------------------------------------

NUMERIC_SUFFIXES = ("_mm", "_n", "_kg", "_kmh", "_years")
NUMERIC_NAMES = {"per_box", "boxes_per_case", "hand_size_min", "hand_size_max"}


def validate_key(node, path: str = "") -> list[str]:
    """Fields that should hold numbers must hold numbers (or null), not text like "6.0"."""
    problems: list[str] = []
    if isinstance(node, dict):
        for k, v in node.items():
            if k.startswith("_"):
                continue
            here = f"{path}.{k}" if path else k
            numeric = k.endswith(NUMERIC_SUFFIXES) or k in NUMERIC_NAMES
            values = v if isinstance(v, list) else [v]  # a list = accepted alternatives
            if numeric and any(x is not None and (isinstance(x, bool) or not isinstance(x, (int, float, dict)))
                               for x in values):
                problems.append(f"{here} = {v!r} should be a number")
            if isinstance(v, list) and k != "standards" and k in set(GLOVE_FIELDS) | {"product"} and len(v) < 2:
                problems.append(f"{here}: a list of alternatives needs at least two values")
            problems += validate_key(v, here)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            problems += validate_key(v, f"{path}[{i}]")
    return problems


# ---------------------------------------------------------------------------
# Product-level facts (hand-made PDF keys)
# ---------------------------------------------------------------------------

def standard_code(code: str) -> str:
    """Compare standard codes as codes: 'ASTM D6319 – 19' == 'ASTM D6319-19', and a
    reapproval year in brackets is the same standard: 'ASTM D6124-06 (2017)' == 'ASTM D6124-06'."""
    c = code.replace("–", "-").replace("‐", "-").upper()
    c = re.sub(r"\s*\(\s*(?:R\s*)?\d{4}\s*\)\s*$", "", c)   # (2017), (R2017)
    c = re.sub(r"\s*-\s*", "-", c)
    return re.sub(r"\s+", " ", c).strip()


def fact_matches(expected, got) -> bool:
    if isinstance(expected, list):  # alternatives the document supports equally well
        return any(fact_matches(e, got) for e in expected)
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        return isinstance(got, (int, float)) and close(got, expected)
    if expected is None:
        return got is None  # "not stated in the document": correct only if left empty
    return got is not None and str(expected).strip().lower() == str(got).strip().lower()


def evaluate_product_facts(products: list[dict], key: dict) -> dict:
    exp = key["product"]
    names = exp["product"] if isinstance(exp["product"], list) else [exp["product"]]
    product = next((p for p in products if p["name"].lower() in {n.lower() for n in names}), None)
    if product is None and len(products) == 1:
        # One product in the file: score it even if its name is wrong (the name itself
        # is then scored as wrong below), instead of skipping every product fact.
        product = products[0]
    print("=== PRODUCT FACTS ===")
    if product is None:
        print(f"  product {exp['product']!r} not found")
        return {"table_correct": 0, "table_total": 0, "prose_correct": 0, "prose_total": 0}

    def actual(field: str):
        if field == "manufacturer":
            return None if product["manufacturer"] == "unknown" else product["manufacturer"]
        if field == "product":
            return product["name"]
        if field == "standards":
            return sorted(a["text"] for a in product.get("attributes", []) if a["name"] == "standard")
        name = {"tear_strength_min_n": "tear_strength",
                "tear_strength_measured_n": "tear_strength_measured"}.get(field, field)
        a = attribute(product, name)
        if a is None:
            return None
        return a.get("text") if a.get("text") is not None else a.get("value")

    rows = []
    for field, expected in exp.items():
        if field.startswith("_"):
            continue
        got = actual(field)
        if field == "standards":
            norm = lambda codes: {standard_code(c) for c in codes}
            exp_set, got_set = norm(expected), norm(got)
            ok = exp_set == got_set
            if not ok:
                got = (f"{len(exp_set & got_set)}/{len(exp_set)} found; "
                       f"missing {sorted(exp_set - got_set)}; extra {sorted(got_set - exp_set)}")
        else:
            ok = fact_matches(expected, got)
        rows.append((field, ok, expected, got))

    table_rows = [r for r in rows if r[0] not in PROSE_FIELDS]
    prose_rows = [r for r in rows if r[0] in PROSE_FIELDS]
    for title, group in (("From tables", table_rows), ("From prose (Stage 7)", prose_rows)):
        ok = sum(r[1] for r in group)
        print(f"{title}: {ok}/{len(group)}")
        for field, good, expected, got in group:
            mark = "ok " if good else "-- "
            detail = "" if good else f"   expected {expected!r}, got {got!r}"
            print(f"  {mark}{field}{detail}")
    return {
        "table_correct": sum(r[1] for r in table_rows), "table_total": len(table_rows),
        "prose_correct": sum(r[1] for r in prose_rows), "prose_total": len(prose_rows),
        "correct": sum(r[1] for r in rows), "total": len(rows),
    }


def compare_issues(products: list[dict], key: dict) -> None:
    expected = [e for e in key.get("expected_issues", []) if not e.startswith("_")]
    if not expected:
        return
    found = [i["message"] for p in products for i in p.get("issues", [])]
    print("\n=== ISSUES (compare by eye) ===")
    print("Expected:")
    for e in expected:
        print(f"  - {e}")
    print("Extracted:")
    for f in found:
        print(f"  - {f}")


# ---------------------------------------------------------------------------

def main(extracted_path: Path, key_path: Path) -> None:
    products = json.loads(extracted_path.read_text(encoding="utf-8"))
    key = json.loads(key_path.read_text(encoding="utf-8"))

    problems = validate_key(key)
    if problems:
        print("The answer key itself has problems; fix these first:")
        for p in problems:
            print(f"  {p}")
        sys.exit(1)

    glove_items = {e["item_number"] for e in key.get("active_glove_variants", [])}
    models = {w["model"] for w in key.get("wheelchairs", [])}
    has_gloves = any(v.get("item_number") in glove_items for p in products for v in p.get("variants", []))
    has_chairs = any(p["name"] in models for p in products)

    if has_gloves:
        evaluate_gloves(products, key)
    if "product" in key:
        print()
        evaluate_product_facts(products, key)
    if has_chairs:
        evaluate_wheelchairs(products, key)
    compare_issues(products, key)
    if not (has_gloves or has_chairs):
        print("Nothing in the extracted file matches the answer key.")


def cli() -> None:
    """The command line (see the module docstring)."""
    main(Path(sys.argv[1]), Path(sys.argv[2]))


# ---------------------------------------------------------------------------
# Grid step of the Karma catalogue: cell texts as printed
# ---------------------------------------------------------------------------

def squash(text) -> str:
    return re.sub(r"\s+", "", str(text or "")).lower()


def evaluate_grid(rows: list[dict], key: dict) -> dict:
    """Compare the reader's rows (extract/karma.py) with a sampled answer key.

    A key variant is found by product, page pair and its position among that product's
    rows there. Values are compared without spaces and case, so a line break or a
    missing space ("11.0(14F)") is not an error, but any other difference is.
    """
    by_product: dict[tuple, list[dict]] = {}
    for r in rows:
        by_product.setdefault((r["product"], tuple(r["_pages"])), []).append(r)
    correct = total = missing = 0
    wrong = []
    for v in key["variants"]:
        exp = v["values"]
        found = by_product.get((exp["product"], tuple(v["pages"])), [])
        n = v["product_row"]
        total += len(exp)
        if n > len(found):
            missing += 1
            wrong.append(f"{exp['product']} row {n}: not found ({len(found)} rows read)")
            continue
        got = found[n - 1]
        for field, value in exp.items():
            if squash(got.get(field)) == squash(value):
                correct += 1
            else:
                wrong.append(f"{exp['product']} row {n} {field}: expected {value!r}, got {got.get(field)!r}"
                             + ("  [flagged for review]" if got.get("_needs_review") else ""))
    print(f"Grid: {correct}/{total} values correct ({correct / total:.0%}); "
          f"{len(key['variants']) - missing}/{len(key['variants'])} variants found")
    for w in wrong:
        print("  ", w)
    return {"correct": correct, "total": total, "variants_missing": missing, "wrong": wrong}


# ---------------------------------------------------------------------------
# Specification sheets: product-level attributes with conditions and tolerances
# ---------------------------------------------------------------------------

def evaluate_spec_sheet(product: dict, key: dict) -> dict:
    """Score one product's attributes (extract/spec_sheet.py) against a spec-sheet key.

    A measured value is matched by name and condition, then must agree in kind, value
    (within 1 %), unit and tolerance. Text values and standards are compared as text.
    Every value the reader produced that the key does not have counts as extra.
    """
    def cond(c):
        return re.sub(r"\s+", " ", (c or "")).strip().lower()

    attrs = product.get("attributes", [])
    measured = [a for a in attrs if a["kind"] != "text"]
    texts = {a["name"]: a["text"] for a in attrs if a["kind"] == "text" and a["name"] != "standard"}
    standards = {a["text"] for a in attrs if a["name"] == "standard"}
    correct, wrong, used = 0, [], set()
    for exp in key["measurements"]:
        match = next((i for i, a in enumerate(measured) if i not in used and a["name"] == exp["name"]
                      and cond(a.get("condition")) == cond(exp.get("condition"))), None)
        label = exp["name"] + (f" [{exp['condition']}]" if exp.get("condition") else "")
        if match is None:
            wrong.append(f"{label}: missing")
            continue
        used.add(match)
        got = measured[match]
        value = got.get("value") if got["kind"] in ("exact", "min", "max") else None
        tol = exp.get("tolerance_percent")
        got_tol = ({"plus": got.get("tolerance_plus"), "minus": got.get("tolerance_minus")}
                   if got.get("tolerance_is_percent") else None)
        problems = [f"kind {got['kind']} != {exp['kind']}"] if got["kind"] != exp["kind"] else []
        if value is None or not close(value, exp["value"]):
            problems.append(f"value {value} != {exp['value']}")
        if got.get("unit") != exp["unit"]:
            problems.append(f"unit {got.get('unit')} != {exp['unit']}")
        if got_tol != tol:
            problems.append(f"tolerance {got_tol} != {tol}")
        if problems:
            wrong.append(f"{label}: " + "; ".join(problems))
        else:
            correct += 1
    extra = [f"{a['name']} [{a.get('condition')}]" for i, a in enumerate(measured) if i not in used]
    for name, text in key["texts"].items():
        if squash(texts.get(name)) == squash(text):
            correct += 1
        else:
            wrong.append(f"{name}: expected text {text!r}, got {texts.get(name)!r}")
    std_correct = len(standards & set(key["standards"]))
    correct += std_correct
    if standards != set(key["standards"]):
        wrong.append(f"standards: missing {sorted(set(key['standards']) - standards)}, "
                     f"extra {sorted(standards - set(key['standards']))}")
    total = len(key["measurements"]) + len(key["texts"]) + len(key["standards"])
    messages = [i["message"] for i in product.get("issues", [])]
    warnings_found = sum(any(w in m for m in messages) for w in key.get("expected_warnings", []))
    print(f"Spec sheet: {correct}/{total} correct; {len(extra)} extra values; "
          f"{warnings_found}/{len(key.get('expected_warnings', []))} expected warnings")
    for w in wrong + [f"extra: {e}" for e in extra]:
        print("  ", w)
    return {"correct": correct, "total": total, "extra": extra, "wrong": wrong,
            "warnings_found": warnings_found}


if __name__ == "__main__":
    cli()
