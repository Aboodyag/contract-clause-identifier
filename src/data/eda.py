"""Exploratory stats over parsed CUAD clause examples.

No plotting here — these are pure functions over `ClauseExample` lists so
they're testable against small fixtures. `scripts/explore_cuad.py` calls
these against the real dataset and renders figures/a report.
"""

import statistics
from collections import Counter

from src.data.schema import ClauseExample


def category_presence_counts(examples: list[ClauseExample]) -> Counter[str]:
    """Number of contracts in which each clause type is present."""
    return Counter(e.clause_type for e in examples if e.is_present)


def category_total_counts(examples: list[ClauseExample]) -> Counter[str]:
    """Number of (contract, category) examples per category — should be
    uniform (== number of contracts) since every contract is scored against
    every category, present or not."""
    return Counter(e.clause_type for e in examples)


def contract_lengths(examples: list[ClauseExample]) -> dict[str, int]:
    """Character length of each contract's context, keyed by contract_id.

    Dedupes automatically since `context` is identical across every
    ClauseExample sharing a contract_id (one context per contract).
    """
    lengths: dict[str, int] = {}
    for e in examples:
        lengths.setdefault(e.contract_id, len(e.context))
    return lengths


def length_summary(lengths: dict[str, int]) -> dict[str, float]:
    values = list(lengths.values())
    if not values:
        raise ValueError("No lengths to summarize")
    sorted_values = sorted(values)

    def percentile(p: float) -> float:
        idx = min(len(sorted_values) - 1, int(round(p / 100 * (len(sorted_values) - 1))))
        return sorted_values[idx]

    return {
        "n": len(values),
        "min": min(values),
        "max": max(values),
        "mean": statistics.mean(values),
        "median": statistics.median(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "p25": percentile(25),
        "p75": percentile(75),
        "p95": percentile(95),
    }


def imbalance_report(examples: list[ClauseExample]) -> dict:
    """Class-imbalance summary across categories.

    Each category is a binary present/absent label over all contracts, so
    imbalance here means: how skewed is the present-rate, both within a
    single category (most contracts lack most clause types) and across
    categories (some clause types are far rarer than others).
    """
    presence = category_presence_counts(examples)
    totals = category_total_counts(examples)
    n_contracts = max(totals.values()) if totals else 0

    rates = {cat: presence.get(cat, 0) / totals[cat] for cat in totals}
    sorted_rates = sorted(rates.items(), key=lambda kv: kv[1])

    most_common = sorted_rates[-1] if sorted_rates else None
    least_common = sorted_rates[0] if sorted_rates else None
    ratio = (
        most_common[1] / least_common[1]
        if least_common and least_common[1] > 0
        else float("inf")
    )

    return {
        "n_contracts": n_contracts,
        "n_categories": len(totals),
        "presence_rate_by_category": dict(sorted_rates),
        "most_common_category": most_common,
        "least_common_category": least_common,
        "most_to_least_common_ratio": ratio,
        "overall_present_rate": sum(presence.values()) / sum(totals.values()) if totals else 0.0,
    }
