"""Product record schema: the contract every extractor must fill.

Structure:
    Product
    ├── shared attributes   (same for all variants: material, colour, standards ...)
    ├── variants[]          (one per size / configuration)
    │    ├── options        (what makes the variant unique: size, seat width, axle ...)
    │    └── measurements   (values that differ per variant)
    └── issues[]            (conflicts and doubts for a human to review)

Every value carries a SourceRef, so it can be traced back to file, page and cell.
"""

from enum import StrEnum

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Where a value came from
# ---------------------------------------------------------------------------

class SourceRef(BaseModel):
    """Points at the exact place in the source a value was read from."""

    file: str
    page: int | None = None           # 1-based PDF page
    printed_page: str | None = None   # page number printed on the page, e.g. "66"
    sheet: str | None = None          # Excel sheet name
    cell: str | None = None           # Excel cell, e.g. "G7"
    table: int | None = None          # table index on the page (1-based)
    row: int | None = None            # row index in that table (1-based)
    raw_text: str | None = None       # the text exactly as found, before parsing


# ---------------------------------------------------------------------------
# A single value: number, range, bound, options or text
# ---------------------------------------------------------------------------

class ValueKind(StrEnum):
    EXACT = "exact"       # 240 mm, or 80 ± 5 mm (tolerance fields set)
    RANGE = "range"       # 360 - 410 mm
    MIN = "min"           # ≥ 14 MPa, "at least"
    MAX = "max"           # "up to 10 km/h", "less than 65 dB"
    OPTIONS = "options"   # 395 / 420 / 445 / 470 mm (choose one)
    TEXT = "text"         # "Ambidextrous", "SRS (Smooth Ride Suspension)"


class Measurement(BaseModel):
    """One property value, normalised, with its original text kept in `source`."""

    name: str                                    # snake_case, e.g. "palm_width"
    kind: ValueKind
    value: float | None = None                   # EXACT, MIN, MAX
    min: float | None = None                     # RANGE
    max: float | None = None                     # RANGE
    options: list[float] = Field(default_factory=list)  # OPTIONS
    text: str | None = None                      # TEXT
    unit: str | None = None                      # normalised: mm, kg, g, N, MPa, km/h, %, °, dB

    tolerance_plus: float | None = None          # 80 ± 5 -> 5 / 5; +10 % / -5 % -> 10 / 5
    tolerance_minus: float | None = None
    tolerance_is_percent: bool = False

    typical: bool = False                        # "typical value", not a guarantee
    condition: str | None = None                 # "with iLevel", "UK only", "axle Q"
    footnotes: list[str] = Field(default_factory=list)
    source: SourceRef

    @model_validator(mode="after")
    def check_fields_match_kind(self) -> "Measurement":
        k = self.kind
        if k in (ValueKind.EXACT, ValueKind.MIN, ValueKind.MAX) and self.value is None:
            raise ValueError(f"{self.name}: kind '{k}' needs 'value'")
        if k == ValueKind.RANGE:
            if self.min is None or self.max is None:
                raise ValueError(f"{self.name}: kind 'range' needs 'min' and 'max'")
            if self.min > self.max:
                raise ValueError(f"{self.name}: range min {self.min} > max {self.max}")
        if k == ValueKind.OPTIONS and len(self.options) < 2:
            raise ValueError(f"{self.name}: kind 'options' needs at least two options")
        if k == ValueKind.TEXT and not self.text:
            raise ValueError(f"{self.name}: kind 'text' needs 'text'")
        # Numbers without a unit are allowed on purpose: counts, AQL levels, hand sizes.
        return self


# ---------------------------------------------------------------------------
# Variants and products
# ---------------------------------------------------------------------------

class Variant(BaseModel):
    """One orderable configuration of a product."""

    key: str                                     # item number, or generated when none exists
    item_number: str | None = None               # manufacturer's article / REF number
    options: dict[str, str] = Field(default_factory=dict)  # {"size": "M"}, {"seat_width": "400", "axle": "Q"}
    measurements: list[Measurement] = Field(default_factory=list)


class Severity(StrEnum):
    INFO = "info"         # worth knowing, e.g. a value only given in inches
    WARNING = "warning"   # needs a look, e.g. ambiguous "885 / 935"
    ERROR = "error"       # contradiction or impossible value, e.g. two names for one product


class Issue(BaseModel):
    """Something a human should review. Never resolved silently."""

    severity: Severity
    message: str
    source: SourceRef | None = None


class Product(BaseModel):
    manufacturer: str
    name: str
    category: str | None = None                  # "examination glove", "manual wheelchair"
    attributes: list[Measurement] = Field(default_factory=list)  # shared by all variants
    variants: list[Variant] = Field(default_factory=list)
    issues: list[Issue] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)       # documents this record came from

    @model_validator(mode="after")
    def check_unique_variant_keys(self) -> "Product":
        keys = [v.key for v in self.variants]
        duplicates = sorted({k for k in keys if keys.count(k) > 1})
        if duplicates:
            raise ValueError(f"{self.name}: duplicate variant keys {duplicates}")
        return self


# ---------------------------------------------------------------------------
# Try it: two hand-built records
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pdf = "Hartmann Peha-soft nitrile fino.pdf"

    glove = Product(
        manufacturer="PAUL HARTMANN AG",
        name="Peha-soft nitrile fino",
        category="examination glove",
        sources=[SourceRef(file=pdf)],
        attributes=[
            Measurement(name="material", kind="text", text="nitrile",
                        source=SourceRef(file=pdf, page=1, raw_text="made of synthetic nitrile")),
            Measurement(name="tear_strength", kind="min", value=6.0, unit="N",
                        source=SourceRef(file=pdf, page=3, table=2, row=3, raw_text="≥ 6.0 N")),
        ],
        variants=[
            Variant(
                key="942 197/4",
                item_number="942 197/4",
                options={"size": "M"},
                measurements=[
                    Measurement(name="palm_width", kind="exact", value=95, unit="mm",
                                tolerance_plus=5, tolerance_minus=5,
                                source=SourceRef(file=pdf, page=2, table=3, row=3, raw_text="95 ± 5")),
                    Measurement(name="hand_size", kind="range", min=7, max=8,
                                source=SourceRef(file=pdf, page=2, table=2, row=4, raw_text="(7 – 8)")),
                ],
            )
        ],
    )

    quickie_pdf = "Quickie Q6 Edge 3 power wheelchair.pdf"
    speed_source = SourceRef(file=quickie_pdf, page=1, table=1, row=3)
    wheelchair = Product(
        manufacturer="Sunrise Medical",
        name="Quickie Q6 Edge 3",
        category="power wheelchair",
        attributes=[
            Measurement(name="max_speed", kind="max", value=10, unit="km/h",
                        tolerance_plus=10, tolerance_minus=5, tolerance_is_percent=True,
                        footnotes=["1"], source=speed_source),
            Measurement(name="max_speed", kind="max", value=7.24, unit="km/h",
                        condition="with iLevel", footnotes=["1"], source=speed_source),
        ],
        issues=[Issue(severity="warning",
                      message="Label 'Component Weights5, 7' references footnote 7, which does not exist",
                      source=SourceRef(file=quickie_pdf, page=1, table=1, row=12))],
    )

    print(glove.model_dump_json(indent=2, exclude_defaults=True))
    print(wheelchair.model_dump_json(indent=2, exclude_defaults=True))

    # Validation in action: a range where min > max is rejected.
    try:
        Measurement(name="seat_width", kind="range", min=500, max=400, unit="mm",
                    source=SourceRef(file="test"))
    except ValueError as e:
        print("\nRejected as expected:", e.errors()[0]["msg"])
