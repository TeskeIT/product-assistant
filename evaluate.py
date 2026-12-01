"""Step 7: score extracted products against the answer key.

Compares every field of every expected variant, and checks that known traps were
handled (duplicates flagged, discontinued items left out).

Usage:
    uv run evaluate.py data/extracted/messy_catalogue.Gloves.products.json \
                       data/synthetic/messy_catalogue_answer_key.json
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

# Field in the answer key -> where to find it in a variant: ("measure", name) or a special source
FIELDS: dict[str, tuple[str, str]] = {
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

# Allowed difference for numbers. Inches were rounded in the source, hence 1.5 mm.
TOLERANCE = defaultdict(lambda: 0.001, {"palm_width_mm": 1.5, "length_mm": 1.5})


def extracted_value(product: dict, variant: dict, field: str):
    kind, name = FIELDS[field]
    if kind == "product":
        return product.get(name)
    if kind == "option":
        return variant.get("options", {}).get(name)
    if kind == "attribute":
        attr = next((a for a in product.get("attributes", []) if a["name"] == name), None)
        return attr.get("text") if attr else None
    m = next((m for m in variant.get("measurements", []) if m["name"] == name), None)
    return m.get("value") if m else None


def matches(expected, actual, field: str) -> bool:
    if expected is None or actual is None:
        return expected is None and actual is None
    if isinstance(expected, (int, float)):
        return isinstance(actual, (int, float)) and abs(expected - actual) <= TOLERANCE[field]
    return str(expected).strip().lower() == str(actual).strip().lower()


def main(extracted_path: Path, key_path: Path) -> None:
    products = json.loads(extracted_path.read_text(encoding="utf-8"))
    key = json.loads(key_path.read_text(encoding="utf-8"))

    # Index extracted variants by item number
    found: dict[str, tuple[dict, dict]] = {}
    for p in products:
        for v in p.get("variants", []):
            found[v.get("item_number") or v["key"]] = (p, v)

    per_field = {f: [0, 0] for f in FIELDS}  # field -> [correct, total]
    errors: list[str] = []
    expected_items = {e["item_number"] for e in key["active_glove_variants"]}

    for exp in key["active_glove_variants"]:
        item = exp["item_number"]
        if item not in found:
            errors.append(f"MISSING  {item}: not extracted")
            for f in FIELDS:
                per_field[f][1] += 1
            continue
        product, variant = found[item]
        for f in FIELDS:
            actual = extracted_value(product, variant, f)
            ok = matches(exp[f], actual, f)
            per_field[f][0] += ok
            per_field[f][1] += 1
            if not ok:
                errors.append(f"WRONG    {item} {f}: expected {exp[f]!r}, got {actual!r}")

    extra = sorted(set(found) - expected_items)
    for item in extra:
        errors.append(f"EXTRA    {item}: extracted but not in the answer key")

    # Known traps
    discontinued_leaked = sorted(set(found) & set(key.get("discontinued_item_numbers", [])))
    all_issues = [i["message"] for p in products for i in p.get("issues", [])]
    duplicate_flagged = any("appears more than once" in m for m in all_issues)

    # Report
    total_ok = sum(c for c, _ in per_field.values())
    total = sum(t for _, t in per_field.values())
    found_count = len(expected_items & set(found))
    print(f"Variants found:     {found_count}/{len(expected_items)}   extra: {len(extra)}")
    print(f"Field accuracy:     {total_ok}/{total} = {total_ok / total:.1%}\n")
    for f, (c, t) in per_field.items():
        bar = "#" * round(20 * c / t) if t else ""
        print(f"  {f:18} {c:3}/{t:<3} {bar}")
    print("\nTraps:")
    print(f"  duplicate row flagged as issue:  {'yes' if duplicate_flagged else 'NO'}")
    print(f"  discontinued items left out:     {'yes' if not discontinued_leaked else 'NO ' + str(discontinued_leaked)}")
    if errors:
        print(f"\n{len(errors)} problems:")
        for e in errors:
            print("  " + e)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
