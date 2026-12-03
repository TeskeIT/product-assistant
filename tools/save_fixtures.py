"""Save the model's real answers from a --debug run as test fixtures.

The regression tests replay these answers through our own code (rules, merging,
checks, evaluator), so they run in seconds without Ollama. When you change the model
or the prompts, do a real run with --debug and refresh the fixtures:

    uv run llm_extract.py "data/raw/<file>.pdf" --debug
    uv run llm_tables.py  "data/raw/<file>.pdf" --debug
    uv run tools/save_fixtures.py "<file>"

Then run the tests: if a baseline now fails, the model or prompt change made it worse.
"""

import json
import re
import sys
from datetime import date
from pathlib import Path

EXTRACTED = Path("data/extracted")
FIXTURES = Path("tests/fixtures")


def last_valid_answer(log: Path, schema: str) -> dict:
    """The last attempt in a raw log that holds valid JSON for the given schema."""
    text = log.read_text(encoding="utf-8")
    parts = re.split(rf"^--- {schema} attempt \d+ ---$", text, flags=re.M)[1:]
    for part in reversed(parts):
        body = re.split(r"^--- ", part.strip(), flags=re.M)[0].strip()
        try:
            return json.loads(body)
        except json.JSONDecodeError:
            continue
    raise SystemExit(f"No valid {schema} answer in {log}")


def main(stem: str, model: str = "gemma4:12b") -> Path:
    prose = last_valid_answer(EXTRACTED / f"{stem}.llm.raw.txt", "ProseFacts")
    tables = last_valid_answer(EXTRACTED / f"{stem}.tables.raw.txt", "TableFacts")
    fixture = {
        "_about": "Recorded answers, replayed by the regression tests so they run without "
                  "Ollama. Refresh with tools/save_fixtures.py after a real --debug run.",
        "model": model, "recorded": date.today().isoformat(),
        "prose": prose, "tables": tables,
    }
    FIXTURES.mkdir(parents=True, exist_ok=True)
    out = FIXTURES / (stem.lower().replace(" ", "_").replace("-", "_") + ".json")
    out.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out}")
    return out


if __name__ == "__main__":
    main(sys.argv[1], *(sys.argv[2:3]))
