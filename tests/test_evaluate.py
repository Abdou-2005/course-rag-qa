from pathlib import Path

import pytest

from course_rag.evaluate import first_correct_rank, load_questions, summarize
from course_rag.ingest import Page
from course_rag.retrieval import Hit
from course_rag.sample import SAMPLE_PAGES


def hits(*pages):
    return [Hit(Page("calc.pdf", page, ""), 1.0, "") for page in pages]


def test_first_correct_rank():
    assert first_correct_rank(hits(4, 7, 9), [9, 7]) == 2
    assert first_correct_rank(hits(4, 7), [1]) is None


def test_summary_counts_misses_as_zero():
    metrics = summarize([1, 4, None, 2])
    assert metrics["hit@1"] == 0.25
    assert metrics["hit@3"] == 0.5
    assert metrics["hit@5"] == 0.75
    assert metrics["MRR"] == pytest.approx((1 + 1 / 4 + 0 + 1 / 2) / 4)


def test_question_file_is_consistent():
    questions = load_questions(Path("eval/questions.jsonl"))
    first, last = SAMPLE_PAGES
    assert len(questions) == 15
    assert all(first <= page <= last for q in questions for page in q.pages)
    assert all((q.kind == "unanswerable") == (not q.pages) for q in questions)
