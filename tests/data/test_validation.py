"""End-to-end validation against the real downloaded/processed CUAD data.

Unlike the other tests/data/ modules, these don't run against small
fixtures — they check invariants on the actual dataset artifacts produced
by `python -m src.data.download` and `python -m scripts.build_splits`.
Since those artifacts are gitignored (not committed, regenerated from
code), each test skips itself if the relevant file isn't present rather
than failing — running them for real requires having run the pipeline
locally first.
"""

import json

import pytest

from src.data.parser import RAW_DIR, load_raw_split, parse_all, validate_categories
from src.data.schema import ClauseExample
from src.data.splits import validate_no_leakage
from scripts.build_splits import DEFAULT_OUT_DIR

RAW_AVAILABLE = (RAW_DIR / "CUAD_v1_train.json").exists() and (
    RAW_DIR / "CUAD_v1_test.json"
).exists()
PROCESSED_AVAILABLE = all(
    (DEFAULT_OUT_DIR / f"{name}.jsonl").exists() for name in ("train", "val", "test")
)

requires_raw = pytest.mark.skipif(
    not RAW_AVAILABLE, reason="data/raw/ not present; run `python -m src.data.download` first"
)
requires_processed = pytest.mark.skipif(
    not PROCESSED_AVAILABLE,
    reason="data/processed/*.jsonl not present; run `python -m scripts.build_splits` first",
)


@requires_raw
def test_raw_data_has_510_contracts_total():
    train = load_raw_split("train", RAW_DIR)
    test = load_raw_split("test", RAW_DIR)
    assert len(train["data"]) == 408
    assert len(test["data"]) == 102
    assert len(train["data"]) + len(test["data"]) == 510


@requires_raw
def test_raw_data_train_test_titles_do_not_overlap():
    train = load_raw_split("train", RAW_DIR)
    test = load_raw_split("test", RAW_DIR)
    train_titles = {c["title"] for c in train["data"]}
    test_titles = {c["title"] for c in test["data"]}
    assert train_titles.isdisjoint(test_titles)


@requires_raw
def test_raw_data_every_contract_has_41_qas():
    for split in ("train", "test"):
        raw = load_raw_split(split, RAW_DIR)
        for contract in raw["data"]:
            n_qas = len(contract["paragraphs"][0]["qas"])
            assert n_qas == 41, f"{contract['title']} has {n_qas} qas, expected 41"


@requires_raw
def test_parse_all_matches_expected_example_count():
    examples = parse_all(RAW_DIR)
    assert len(examples) == 510 * 41
    validate_categories(examples)  # raises if category count is off


@requires_raw
def test_parse_all_every_example_has_nonempty_context():
    examples = parse_all(RAW_DIR)
    assert all(len(e.context) > 0 for e in examples)


@requires_processed
def test_processed_splits_have_no_document_leakage():
    splits = {}
    for name in ("train", "val", "test"):
        path = DEFAULT_OUT_DIR / f"{name}.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        splits[name] = [
            ClauseExample(
                contract_id=r["contract_id"],
                split=name,
                clause_type=r["clause_type"],
                context="",  # not stored in processed files, irrelevant for leakage check
                spans=[],
            )
            for r in records
        ]
    validate_no_leakage(splits)


@requires_processed
def test_processed_splits_cover_all_510_contracts_exactly_once():
    all_contract_ids = []
    for name in ("train", "val", "test"):
        path = DEFAULT_OUT_DIR / f"{name}.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        all_contract_ids.extend({r["contract_id"] for r in records})
    assert len(all_contract_ids) == 510
    assert len(set(all_contract_ids)) == 510


@requires_processed
def test_processed_splits_every_record_has_a_selected_category():
    categories = set(json.loads((DEFAULT_OUT_DIR / "categories.json").read_text()))
    assert len(categories) == 15
    for name in ("train", "val", "test"):
        path = DEFAULT_OUT_DIR / f"{name}.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        assert all(r["clause_type"] in categories for r in records)


@requires_processed
def test_processed_splits_is_present_matches_spans():
    for name in ("train", "val", "test"):
        path = DEFAULT_OUT_DIR / f"{name}.jsonl"
        records = [json.loads(line) for line in path.read_text().splitlines()]
        for r in records:
            assert r["is_present"] == (len(r["spans"]) > 0)
