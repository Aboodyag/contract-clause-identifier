import pytest

from src.data.schema import ClauseExample
from src.data.splits import (
    assign_contracts_to_splits,
    build_splits,
    validate_no_leakage,
)


def _examples_for_contracts(contract_ids, categories=("Parties", "Governing Law")):
    return [
        ClauseExample(
            contract_id=cid, split="train", clause_type=cat, context=f"ctx-{cid}", spans=[]
        )
        for cid in contract_ids
        for cat in categories
    ]


CONTRACT_IDS = [f"contract_{i}" for i in range(100)]


def test_assign_contracts_to_splits_respects_fractions():
    assignment = assign_contracts_to_splits(CONTRACT_IDS, {"train": 0.8, "val": 0.1, "test": 0.1})
    counts = {"train": 0, "val": 0, "test": 0}
    for split_name in assignment.values():
        counts[split_name] += 1
    assert counts == {"train": 80, "val": 10, "test": 10}


def test_assign_contracts_to_splits_covers_every_contract_exactly_once():
    assignment = assign_contracts_to_splits(CONTRACT_IDS)
    assert set(assignment.keys()) == set(CONTRACT_IDS)


def test_assign_contracts_to_splits_is_deterministic_given_seed():
    a = assign_contracts_to_splits(CONTRACT_IDS, seed=42)
    b = assign_contracts_to_splits(CONTRACT_IDS, seed=42)
    assert a == b


def test_assign_contracts_to_splits_differs_across_seeds():
    a = assign_contracts_to_splits(CONTRACT_IDS, seed=1)
    b = assign_contracts_to_splits(CONTRACT_IDS, seed=2)
    assert a != b


def test_assign_contracts_to_splits_rejects_bad_fractions():
    with pytest.raises(ValueError):
        assign_contracts_to_splits(CONTRACT_IDS, {"train": 0.8, "val": 0.1, "test": 0.2})


def test_build_splits_keeps_all_examples_for_one_contract_together():
    examples = _examples_for_contracts(CONTRACT_IDS)
    splits = build_splits(examples)

    # every contract's examples must all land in the same split
    for cid in CONTRACT_IDS:
        this_contract_examples = [e for e in examples if e.contract_id == cid]
        found_in = [name for name, exs in splits.items() if any(e.contract_id == cid for e in exs)]
        assert found_in == [found_in[0]], f"{cid} appears in {found_in}"
        assert len(this_contract_examples) == 2  # 2 categories per contract


def test_build_splits_no_examples_lost_or_duplicated():
    examples = _examples_for_contracts(CONTRACT_IDS)
    splits = build_splits(examples)
    total = sum(len(exs) for exs in splits.values())
    assert total == len(examples)


def test_validate_no_leakage_passes_on_clean_splits():
    examples = _examples_for_contracts(CONTRACT_IDS)
    splits = build_splits(examples)
    validate_no_leakage(splits)  # should not raise


def test_validate_no_leakage_catches_overlap():
    splits = {
        "train": [ClauseExample("X", "train", "Parties", "ctx", [])],
        "val": [ClauseExample("X", "train", "Governing Law", "ctx", [])],
    }
    with pytest.raises(ValueError, match="leakage"):
        validate_no_leakage(splits)


def test_build_splits_small_contract_set_still_covers_all_examples():
    # regression check for rounding at small n (edge case for the
    # round()-based split-size math)
    examples = _examples_for_contracts([f"c{i}" for i in range(7)])
    splits = build_splits(examples, fractions={"train": 0.8, "val": 0.1, "test": 0.1})
    total_contracts = sum(len({e.contract_id for e in exs}) for exs in splits.values())
    assert total_contracts == 7
    validate_no_leakage(splits)
