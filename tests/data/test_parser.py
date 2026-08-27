from pathlib import Path

import pytest

from src.data.parser import (
    extract_clause_type,
    get_categories,
    parse_split,
    validate_categories,
)

FIXTURE_DIR = Path(__file__).parent / "fixtures"


def test_extract_clause_type():
    question = (
        "Highlight the parts (if any) of this contract related to "
        '"Governing Law" that should be reviewed by a lawyer. Details: x'
    )
    assert extract_clause_type(question) == "Governing Law"


def test_extract_clause_type_raises_on_unrecognized_format():
    with pytest.raises(ValueError):
        extract_clause_type("this is not a CUAD question")


def test_parse_split_produces_one_example_per_contract_per_category():
    examples = parse_split("train", raw_dir=FIXTURE_DIR)
    # fixture has 2 contracts x 3 categories
    assert len(examples) == 6
    contract_ids = {e.contract_id for e in examples}
    assert contract_ids == {"ACME_CORP_SUPPLY_AGREEMENT", "GAMMA_INC_LICENSE_AGREEMENT"}


def test_parse_split_tags_split_name():
    train_examples = parse_split("train", raw_dir=FIXTURE_DIR)
    test_examples = parse_split("test", raw_dir=FIXTURE_DIR)
    assert all(e.split == "train" for e in train_examples)
    assert all(e.split == "test" for e in test_examples)


def test_present_clause_has_spans_and_is_present():
    examples = parse_split("train", raw_dir=FIXTURE_DIR)
    doc_name = next(
        e
        for e in examples
        if e.contract_id == "ACME_CORP_SUPPLY_AGREEMENT" and e.clause_type == "Document Name"
    )
    assert doc_name.is_present
    assert len(doc_name.spans) == 1
    assert doc_name.spans[0].text == "SUPPLY AGREEMENT"


def test_absent_clause_has_no_spans_and_is_not_present():
    examples = parse_split("train", raw_dir=FIXTURE_DIR)
    agreement_date = next(
        e
        for e in examples
        if e.contract_id == "ACME_CORP_SUPPLY_AGREEMENT" and e.clause_type == "Agreement Date"
    )
    assert not agreement_date.is_present
    assert agreement_date.spans == []


def test_multiple_spans_for_one_clause_type():
    examples = parse_split("train", raw_dir=FIXTURE_DIR)
    parties = next(
        e
        for e in examples
        if e.contract_id == "ACME_CORP_SUPPLY_AGREEMENT" and e.clause_type == "Parties"
    )
    assert len(parties.spans) == 2


def test_get_categories_is_sorted_and_deduped():
    examples = parse_split("train", raw_dir=FIXTURE_DIR)
    assert get_categories(examples) == ["Agreement Date", "Document Name", "Parties"]


def test_validate_categories_raises_when_count_is_off():
    # fixture only has 3 categories, not the real CUAD's 41
    examples = parse_split("train", raw_dir=FIXTURE_DIR)
    with pytest.raises(ValueError):
        validate_categories(examples)


def test_parse_split_missing_file_raises_with_helpful_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="download"):
        parse_split("train", raw_dir=tmp_path)
