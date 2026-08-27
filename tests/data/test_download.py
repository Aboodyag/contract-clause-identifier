import pytest

from src.data.download import _to_squad_format


def _row(title, context, question, qid, texts, starts):
    return {
        "title": title,
        "context": context,
        "question": question,
        "id": qid,
        "answers": {"text": texts, "answer_start": starts},
    }


def test_to_squad_format_groups_rows_by_title_and_question():
    rows = [
        _row("DOC_A", "ctx a", "q: Parties", "DOC_A__Parties_0", ["Acme"], [0]),
        _row("DOC_A", "ctx a", "q: Governing Law", "DOC_A__Governing Law_0", [], []),
    ]
    result = _to_squad_format(rows)
    assert len(result["data"]) == 1
    contract = result["data"][0]
    assert contract["title"] == "DOC_A"
    qas = contract["paragraphs"][0]["qas"]
    assert len(qas) == 2


def test_to_squad_format_dedupes_context_per_contract():
    rows = [
        _row("DOC_A", "ctx a", "q1", "DOC_A__q1_0", ["x"], [0]),
        _row("DOC_A", "ctx a", "q2", "DOC_A__q2_0", ["y"], [1]),
    ]
    result = _to_squad_format(rows)
    assert len(result["data"]) == 1
    assert result["data"][0]["paragraphs"][0]["context"] == "ctx a"


def test_to_squad_format_raises_on_inconsistent_context_for_same_title():
    rows = [
        _row("DOC_A", "ctx a", "q1", "DOC_A__q1_0", [], []),
        _row("DOC_A", "ctx a DIFFERENT", "q2", "DOC_A__q2_0", [], []),
    ]
    with pytest.raises(ValueError, match="Inconsistent context"):
        _to_squad_format(rows)


def test_to_squad_format_merges_multiple_span_rows_into_one_qa():
    # simulates a clause type with 2 non-contiguous highlighted spans,
    # which the HF export splits into two separate rows sharing a question
    rows = [
        _row("DOC_A", "ctx", "q: Parties", "DOC_A__Parties_0", ["Acme"], [0]),
        _row("DOC_A", "ctx", "q: Parties", "DOC_A__Parties_1", ["Beta"], [10]),
    ]
    result = _to_squad_format(rows)
    qas = result["data"][0]["paragraphs"][0]["qas"]
    assert len(qas) == 1
    assert qas[0]["is_impossible"] is False
    assert len(qas[0]["answers"]) == 2
    assert {a["text"] for a in qas[0]["answers"]} == {"Acme", "Beta"}


def test_to_squad_format_marks_empty_answers_as_impossible():
    rows = [_row("DOC_A", "ctx", "q: Parties", "DOC_A__Parties_0", [], [])]
    result = _to_squad_format(rows)
    qa = result["data"][0]["paragraphs"][0]["qas"][0]
    assert qa["is_impossible"] is True
    assert qa["answers"] == []


def test_to_squad_format_strips_span_index_suffix_from_id():
    rows = [_row("DOC_A", "ctx", "q: Parties", "DOC_A__Parties_0", ["x"], [0])]
    result = _to_squad_format(rows)
    qa = result["data"][0]["paragraphs"][0]["qas"][0]
    assert qa["id"] == "DOC_A__Parties"
