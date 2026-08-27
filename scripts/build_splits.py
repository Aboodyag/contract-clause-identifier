"""Build the project's train/val/test split over CUAD and write it to data/processed/.

Requires data/raw/CUAD_v1_{train,test}.json (run `python -m src.data.download`
first). Writes, per split, a compact JSONL of clause-level labels
(contract_id, clause_type, is_present, spans) — NOT the contract text
itself, which would duplicate ~30-50KB per contract once per clause
category. Full context is re-joined from data/raw/ by contract_id when
actually needed (e.g. Day 4's instruction-format conversion), keeping
data/processed/ lightweight.
"""

import argparse
import json
from pathlib import Path

from src.data.categories import DEFAULT_TOP_K, filter_to_categories, select_top_k_categories
from src.data.eda import category_presence_counts, category_total_counts
from src.data.parser import parse_all, validate_categories
from src.data.schema import ClauseExample
from src.data.splits import DEFAULT_FRACTIONS, DEFAULT_SEED, build_splits, validate_no_leakage

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


def _example_to_record(e: ClauseExample) -> dict:
    return {
        "contract_id": e.contract_id,
        "clause_type": e.clause_type,
        "is_present": e.is_present,
        "spans": [{"text": s.text, "start": s.start} for s in e.spans],
    }


def _write_jsonl(path: Path, examples: list[ClauseExample]) -> None:
    with path.open("w") as f:
        for e in examples:
            f.write(json.dumps(_example_to_record(e)) + "\n")


def _split_stats(splits: dict[str, list[ClauseExample]], categories: list[str]) -> dict:
    stats = {}
    for name, exs in splits.items():
        totals = category_total_counts(exs)
        presence = category_presence_counts(exs)
        stats[name] = {
            "n_contracts": len({e.contract_id for e in exs}),
            "n_examples": len(exs),
            "n_present": sum(1 for e in exs if e.is_present),
            "overall_present_rate": sum(1 for e in exs if e.is_present) / len(exs),
            "presence_rate_by_category": {
                cat: presence.get(cat, 0) / totals[cat] for cat in categories
            },
        }
    return stats


def main(out_dir: Path = DEFAULT_OUT_DIR, top_k: int = DEFAULT_TOP_K) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    examples = parse_all()
    validate_categories(examples)

    categories = select_top_k_categories(examples, top_k=top_k)
    filtered = filter_to_categories(examples, categories)
    print(
        f"Filtered to top {top_k} categories: {len(filtered)} examples "
        f"({len({e.contract_id for e in filtered})} contracts)."
    )

    splits = build_splits(filtered, fractions=DEFAULT_FRACTIONS, seed=DEFAULT_SEED)
    validate_no_leakage(splits)
    print("No document-level leakage across splits (verified).")

    for name, exs in splits.items():
        path = out_dir / f"{name}.jsonl"
        _write_jsonl(path, exs)
        n_contracts = len({e.contract_id for e in exs})
        print(f"{name}: {n_contracts} contracts, {len(exs)} examples -> {path}")

    (out_dir / "categories.json").write_text(json.dumps(categories, indent=2))

    stats = _split_stats(splits, categories)
    stats_path = out_dir / "split_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2))
    print(f"Wrote {stats_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    args = parser.parse_args()
    main(args.out_dir, args.top_k)
