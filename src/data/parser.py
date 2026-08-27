"""Parse raw CUAD SQuAD-style JSON into clause-level examples.

Each contract in the raw JSON (see `data/README.md`) has one `context` and
41 `qas` entries, one per clause-type question. This module extracts the
clause-type name out of each question's boilerplate and flattens everything
into one `ClauseExample` per (contract, clause type) pair.
"""

import json
import re
from pathlib import Path

from src.data.schema import ClauseExample, ClauseSpan

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

# Every CUAD question follows: '... related to "<Category Name>" ...'
_CATEGORY_RE = re.compile(r'related to "([^"]+)"')

EXPECTED_NUM_CATEGORIES = 41


def extract_clause_type(question: str) -> str:
    """Pull the clause category name out of a CUAD question string.

    Raises ValueError if the question doesn't match the expected CUAD
    boilerplate — this is a hard failure, not a silent skip, since a
    mismatch means the raw data no longer looks like CUAD.
    """
    match = _CATEGORY_RE.search(question)
    if not match:
        raise ValueError(f"Could not extract clause type from question: {question!r}")
    return match.group(1)


def load_raw_split(split: str, raw_dir: Path = RAW_DIR) -> dict:
    path = raw_dir / f"CUAD_v1_{split}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.data.download` first."
        )
    return json.loads(path.read_text())


def parse_split(split: str, raw_dir: Path = RAW_DIR) -> list[ClauseExample]:
    """Parse one raw split file into a flat list of ClauseExample."""
    raw = load_raw_split(split, raw_dir)
    examples: list[ClauseExample] = []

    for contract in raw["data"]:
        contract_id = contract["title"]
        paragraph = contract["paragraphs"][0]
        context = paragraph["context"]

        for qa in paragraph["qas"]:
            clause_type = extract_clause_type(qa["question"])
            spans = [
                ClauseSpan(text=a["text"], start=a["answer_start"])
                for a in qa["answers"]
            ]
            examples.append(
                ClauseExample(
                    contract_id=contract_id,
                    split=split,
                    clause_type=clause_type,
                    context=context,
                    spans=spans,
                )
            )

    return examples


def parse_all(raw_dir: Path = RAW_DIR) -> list[ClauseExample]:
    """Parse both train and test raw files into one combined list.

    Note: `split` here is CUAD's original publisher-defined train/test
    split, kept as provenance on each example. src/data/splits.py builds
    this project's own train/val/test split from the combined pool — see
    data/README.md "Splits" for why.
    """
    return parse_split("train", raw_dir) + parse_split("test", raw_dir)


def get_categories(examples: list[ClauseExample]) -> list[str]:
    """Sorted list of distinct clause categories found in `examples`."""
    return sorted({ex.clause_type for ex in examples})


def validate_categories(examples: list[ClauseExample]) -> None:
    """Raise if the parsed data doesn't have exactly the expected 41 categories."""
    categories = get_categories(examples)
    if len(categories) != EXPECTED_NUM_CATEGORIES:
        raise ValueError(
            f"Expected {EXPECTED_NUM_CATEGORIES} clause categories, "
            f"found {len(categories)}: {categories}"
        )
