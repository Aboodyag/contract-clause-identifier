"""Run exploratory analysis over the parsed CUAD dataset.

Requires data/raw/CUAD_v1_{train,test}.json (run `python -m src.data.download`
first). Prints summary stats and writes figures to data/processed/eda/.
"""

import argparse
import json
from pathlib import Path

from src.data.eda import (
    category_presence_counts,
    category_total_counts,
    contract_lengths,
    imbalance_report,
    length_summary,
)
from src.data.parser import parse_all, validate_categories

DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed" / "eda"


def main(out_dir: Path = DEFAULT_OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    examples = parse_all()
    validate_categories(examples)
    n_contracts = len({e.contract_id for e in examples})
    print(f"Parsed {len(examples)} clause examples from {n_contracts} contracts.")

    # --- Class distribution ---
    presence = category_presence_counts(examples)
    totals = category_total_counts(examples)
    rates = {cat: presence.get(cat, 0) / totals[cat] for cat in totals}
    ranked = sorted(rates.items(), key=lambda kv: kv[1], reverse=True)

    print("\nTop 15 most common clause categories (presence rate):")
    for cat, rate in ranked[:15]:
        print(f"  {rate:5.1%}  {presence.get(cat, 0):>4} / {totals[cat]:<4}  {cat}")

    print("\nBottom 10 rarest clause categories (presence rate):")
    for cat, rate in ranked[-10:]:
        print(f"  {rate:5.1%}  {presence.get(cat, 0):>4} / {totals[cat]:<4}  {cat}")

    # --- Contract length distribution ---
    lengths = contract_lengths(examples)
    summary = length_summary(lengths)
    print("\nContract length (characters):")
    for k, v in summary.items():
        print(f"  {k}: {v:.0f}" if k != "n" else f"  {k}: {v}")

    # --- Imbalance ---
    imbalance = imbalance_report(examples)
    print("\nImbalance:")
    print(
        f"  overall present rate across all (contract, category) pairs: {imbalance['overall_present_rate']:.1%}"
    )
    print(f"  most common:  {imbalance['most_common_category']}")
    print(f"  least common: {imbalance['least_common_category']}")
    print(f"  most/least ratio: {imbalance['most_to_least_common_ratio']:.1f}x")

    # --- Save raw numbers for reproducibility ---
    report = {
        "n_examples": len(examples),
        "n_contracts": len(lengths),
        "category_presence_rate": dict(ranked),
        "contract_length_summary": summary,
        "imbalance": {k: v for k, v in imbalance.items() if k != "presence_rate_by_category"},
    }
    report_path = out_dir / "eda_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nWrote {report_path}")

    _plot_figures(ranked, lengths, out_dir)


def _plot_figures(ranked: list[tuple[str, float]], lengths: dict[str, int], out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Class distribution bar chart (all 41 categories)
    fig, ax = plt.subplots(figsize=(10, 12))
    cats = [c for c, _ in ranked]
    vals = [r * 100 for _, r in ranked]
    ax.barh(cats[::-1], vals[::-1])
    ax.set_xlabel("Presence rate across 510 contracts (%)")
    ax.set_title("CUAD clause category distribution (41 categories)")
    fig.tight_layout()
    fig.savefig(out_dir / "category_distribution.png", dpi=120)
    plt.close(fig)

    # Contract length histogram
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(list(lengths.values()), bins=40)
    ax.set_xlabel("Contract length (characters)")
    ax.set_ylabel("Number of contracts")
    ax.set_title("CUAD contract length distribution (510 contracts)")
    fig.tight_layout()
    fig.savefig(out_dir / "contract_length_distribution.png", dpi=120)
    plt.close(fig)

    print(f"Wrote figures to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    main(args.out_dir)
