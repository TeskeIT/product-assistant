"""Step 7: score extracted products against the answer key.

Two sections, run when the extracted file contains matching products:
    gloves       - per item number, every field, plus the duplicate/discontinued traps
    wheelchairs  - per model, every measurement, including its kind (exact/max/range)

Usage:
    uv run evaluate.py data/extracted/messy_catalogue.Gloves.products.json \
                       data/synthetic/messy_catalogue_answer_key.json
"""

import json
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
}
# Inches were rounded in the source, hence 1.5 mm for lengths and widths.
GLOVE_TOLERANCE = defaultdict(lambda: 0.001, {"palm_width_mm": 1.5, "length_mm": 1.5})


def glove_value(product: dict, variant: dict, field: str):
    kind, name = GLOVE_FIELDS[field]
    if kind == "product":
        return product.get(name)
    if kind == "option":
        return variant.get("options", {}).get(name)
    if kind == "attribute":
        attr = next((a for a in product.get("attributes", []) if a["name"] == name), None)
        return attr.get("text") if attr else None
    m = measurement(variant, name)
    return m.get("value") if m else None


def glove_matches(expected, actual, field: str) -> bool:
    if expected is None or actual is None:
        return expected is None and actual is None
    if isinstance(expected, (int, float)):
        return isinstance(actual, (int, float)) and close(actual, expected, GLOVE_TOLERANCE[field])
    return str(expected).strip().lower() == str(actual).strip().lower()


def evaluate_gloves(products: list[dict], key: dict) -> None:
    found: dict[str, tuple[dict, dict]] = {}
    for p in products:
        for v in p.get("variants", []):
            if v.get("item_number"):
                found[v["item_number"]] = (p, v)

    expected_items = {e["item_number"] for e in key["active_glove_variants"]}
    per_field = {f: [0, 0] for f in GLOVE_FIELDS}
    errors: list[str] = []

    for exp in key["active_glove_variants"]:
        item = exp["item_number"]
        if item not in found:
            errors.append(f"MISSING  {item}: not extracted")
            for f in GLOVE_FIELDS:
                per_field[f][1] += 1
            continue
        product, variant = found[item]
        for f in GLOVE_FIELDS:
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
    print("\nTraps:")
    print(f"  duplicate row flagged as issue:  {'yes' if duplicate_flagged else 'NO'}")
    print(f"  discontinued items left out:     "
          f"{'yes' if not discontinued_leaked else 'NO ' + str(discontinued_leaked)}")
    if errors:
        print(f"\n{len(errors)} problems:")
        for e in errors:
            print("  " + e)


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


def evaluate_wheelchairs(products: list[dict], key: dict) -> None:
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


# ---------------------------------------------------------------------------

def main(extracted_path: Path, key_path: Path) -> None:
    products = json.loads(extracted_path.read_text(encoding="utf-8"))
    key = json.loads(key_path.read_text(encoding="utf-8"))

    glove_items = {e["item_number"] for e in key.get("active_glove_variants", [])}
    models = {w["model"] for w in key.get("wheelchairs", [])}
    has_gloves = any(v.get("item_number") in glove_items for p in products for v in p.get("variants", []))
    has_chairs = any(p["name"] in models for p in products)

    if has_gloves:
        evaluate_gloves(products, key)
    if has_chairs:
        evaluate_wheelchairs(products, key)
    if not (has_gloves or has_chairs):
        print("Nothing in the extracted file matches the answer key.")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
