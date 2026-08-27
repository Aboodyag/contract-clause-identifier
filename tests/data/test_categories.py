from src.data.categories import filter_to_categories, select_top_k_categories
from src.data.schema import ClauseExample, ClauseSpan


def _example(contract_id, clause_type, present):
    spans = [ClauseSpan("x", 0)] if present else []
    return ClauseExample(
        contract_id=contract_id, split="train", clause_type=clause_type, context="ctx", spans=spans
    )


# 3 contracts. "Parties" present in all 3, "Governing Law" in 2, "Warranty" in 1.
EXAMPLES = [
    _example("A", "Parties", True),
    _example("A", "Governing Law", True),
    _example("A", "Warranty", True),
    _example("B", "Parties", True),
    _example("B", "Governing Law", True),
    _example("B", "Warranty", False),
    _example("C", "Parties", True),
    _example("C", "Governing Law", False),
    _example("C", "Warranty", False),
]


def test_select_top_k_categories_ranks_by_presence_rate():
    assert select_top_k_categories(EXAMPLES, top_k=3) == ["Parties", "Governing Law", "Warranty"]


def test_select_top_k_categories_respects_k():
    assert select_top_k_categories(EXAMPLES, top_k=1) == ["Parties"]
    assert select_top_k_categories(EXAMPLES, top_k=2) == ["Parties", "Governing Law"]


def test_select_top_k_categories_breaks_ties_alphabetically():
    tied = [
        _example("A", "Zeta", True),
        _example("A", "Alpha", True),
    ]
    assert select_top_k_categories(tied, top_k=2) == ["Alpha", "Zeta"]


def test_filter_to_categories_keeps_only_selected():
    filtered = filter_to_categories(EXAMPLES, ["Parties"])
    assert len(filtered) == 3
    assert all(e.clause_type == "Parties" for e in filtered)


def test_filter_to_categories_preserves_contract_coverage():
    filtered = filter_to_categories(EXAMPLES, ["Parties", "Warranty"])
    contract_ids = {e.contract_id for e in filtered}
    assert contract_ids == {"A", "B", "C"}
    assert len(filtered) == 6
