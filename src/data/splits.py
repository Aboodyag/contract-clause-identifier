"""Build a document-level train/val/test split over CUAD clause examples.

Splitting must happen at the contract level, not the individual
(contract, clause type) example level: a contract's 41 (or, after
subsampling, 15) clause examples all share the same `context` text. If they
were split independently, the same contract's writing style — and in some
cases literally the same span text — could appear in both train and a
supposedly held-out eval set, inflating reported performance without the
model having learned anything generalizable. So every example belonging to
one contract goes into exactly one split.

CUAD ships its own train/test split (408/102 contracts), but this project
pools all 510 contracts and re-splits them under its own control instead of
reusing that split as-is — see data/README.md "Splits" for why (val needs
to come from the same distribution as train, under a size we choose, not
whatever the original authors happened to hold out for test).
"""

import random
from collections import defaultdict

from src.data.schema import ClauseExample

DEFAULT_SEED = 42
DEFAULT_FRACTIONS = {"train": 0.8, "val": 0.1, "test": 0.1}


def _contract_ids(examples: list[ClauseExample]) -> list[str]:
    return sorted({e.contract_id for e in examples})


def assign_contracts_to_splits(
    contract_ids: list[str],
    fractions: dict[str, float] = DEFAULT_FRACTIONS,
    seed: int = DEFAULT_SEED,
) -> dict[str, str]:
    """Randomly assign each contract id to one split name.

    Returns a dict {contract_id: split_name}. Shuffling starts from a
    sorted list so the result is deterministic given the same seed,
    regardless of the input list's original order.
    """
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"Split fractions must sum to 1.0, got {fractions}")

    ids = sorted(contract_ids)
    random.Random(seed).shuffle(ids)

    n = len(ids)
    n_train = round(n * fractions["train"])
    n_val = round(n * fractions["val"])
    # test gets the remainder so rounding doesn't drop/duplicate a contract
    n_test = n - n_train - n_val

    assignment = {}
    for cid in ids[:n_train]:
        assignment[cid] = "train"
    for cid in ids[n_train : n_train + n_val]:
        assignment[cid] = "val"
    for cid in ids[n_train + n_val : n_train + n_val + n_test]:
        assignment[cid] = "test"
    return assignment


def build_splits(
    examples: list[ClauseExample],
    fractions: dict[str, float] = DEFAULT_FRACTIONS,
    seed: int = DEFAULT_SEED,
) -> dict[str, list[ClauseExample]]:
    """Split `examples` document-level into train/val/test.

    Note: this overrides whatever `.split` provenance value an example
    already carries (e.g. CUAD's original train/test tag) with this
    project's own assignment.
    """
    contract_ids = _contract_ids(examples)
    assignment = assign_contracts_to_splits(contract_ids, fractions, seed)

    result: dict[str, list[ClauseExample]] = defaultdict(list)
    for e in examples:
        split_name = assignment[e.contract_id]
        result[split_name].append(e)
    return dict(result)


def validate_no_leakage(splits: dict[str, list[ClauseExample]]) -> None:
    """Raise if any contract_id appears in more than one split."""
    ids_by_split = {name: {e.contract_id for e in exs} for name, exs in splits.items()}
    names = list(ids_by_split)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = ids_by_split[a] & ids_by_split[b]
            if overlap:
                raise ValueError(f"Contract leakage between {a!r} and {b!r}: {overlap}")
