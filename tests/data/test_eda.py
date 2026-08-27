from src.data.eda import (
    category_presence_counts,
    category_total_counts,
    contract_lengths,
    imbalance_report,
    length_summary,
)
from src.data.schema import ClauseExample, ClauseSpan


def _example(contract_id, clause_type, context, spans=()):
    return ClauseExample(
        contract_id=contract_id,
        split="train",
        clause_type=clause_type,
        context=context,
        spans=list(spans),
    )


CTX_A = "A" * 100
CTX_B = "B" * 300

EXAMPLES = [
    # Contract A: 100 chars, has "Parties" but not "Governing Law"
    _example("A", "Parties", CTX_A, [ClauseSpan("Acme", 0)]),
    _example("A", "Governing Law", CTX_A),
    # Contract B: 300 chars, has both
    _example("B", "Parties", CTX_B, [ClauseSpan("Beta", 0)]),
    _example("B", "Governing Law", CTX_B, [ClauseSpan("California", 10)]),
]


def test_category_presence_counts():
    counts = category_presence_counts(EXAMPLES)
    assert counts["Parties"] == 2
    assert counts["Governing Law"] == 1


def test_category_total_counts():
    totals = category_total_counts(EXAMPLES)
    assert totals["Parties"] == 2
    assert totals["Governing Law"] == 2


def test_contract_lengths_dedupes_by_contract():
    lengths = contract_lengths(EXAMPLES)
    assert lengths == {"A": 100, "B": 300}


def test_length_summary_basic_stats():
    summary = length_summary({"A": 100, "B": 300})
    assert summary["n"] == 2
    assert summary["min"] == 100
    assert summary["max"] == 300
    assert summary["mean"] == 200
    assert summary["median"] == 200


def test_imbalance_report_rates_and_ranking():
    report = imbalance_report(EXAMPLES)
    assert report["n_contracts"] == 2
    assert report["n_categories"] == 2
    assert report["presence_rate_by_category"]["Parties"] == 1.0
    assert report["presence_rate_by_category"]["Governing Law"] == 0.5
    assert report["most_common_category"] == ("Parties", 1.0)
    assert report["least_common_category"] == ("Governing Law", 0.5)
    assert report["most_to_least_common_ratio"] == 2.0
    # 3 present out of 4 total (contract, category) pairs
    assert report["overall_present_rate"] == 0.75
