"""Category subsampling: full 41-category CUAD taxonomy vs. a smaller subset.

See data/README.md "Scoping decision" for the full reasoning. Short version:
several of CUAD's 41 categories are present in fewer than 50 of the 510
contracts, which leaves too few positive examples per split to fine-tune or
evaluate on reliably. This module selects the most common categories by
presence rate; nothing about the raw data or `src/data/parser.py` changes,
so this is a filter applied at split-building time, reversible by changing
`top_k`.
"""

from src.data.eda import category_presence_counts, category_total_counts
from src.data.schema import ClauseExample

DEFAULT_TOP_K = 15


def select_top_k_categories(examples: list[ClauseExample], top_k: int = DEFAULT_TOP_K) -> list[str]:
    """Return the `top_k` clause categories by presence rate, most common first.

    Ties broken alphabetically for determinism.
    """
    presence = category_presence_counts(examples)
    totals = category_total_counts(examples)
    rates = {cat: presence.get(cat, 0) / totals[cat] for cat in totals}
    ranked = sorted(rates.items(), key=lambda kv: (-kv[1], kv[0]))
    return [cat for cat, _ in ranked[:top_k]]


def filter_to_categories(
    examples: list[ClauseExample], categories: list[str]
) -> list[ClauseExample]:
    """Keep only examples whose clause_type is in `categories`."""
    keep = set(categories)
    return [e for e in examples if e.clause_type in keep]
