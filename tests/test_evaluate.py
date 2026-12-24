from pathlib import Path

import pytest
from conftest import fake_embed

from course_rag.answer import Answer, Citation
from course_rag.evaluate import (
    Question,
    answer_log,
    answer_report,
    first_correct_rank,
    is_correct,
    load_questions,
    run_answers,
    summarize,
)
from course_rag.ingest import Page
from course_rag.retrieval import Hit, Index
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


@pytest.mark.parametrize(("name", "count"), [("questions", 15), ("holdout", 12)])
def test_question_files_are_consistent(name, count):
    questions = load_questions(Path(f"eval/{name}.jsonl"))
    first, last = SAMPLE_PAGES
    assert len(questions) == count
    assert all(first <= page <= last for q in questions for page in q.pages)
    assert all((q.kind == "unanswerable") == (not q.pages) for q in questions)


def test_answer_is_judged_by_its_cited_pages():
    page = Page("calc.pdf", 12, "")
    cited = Answer("Because. [p. 12]", [Citation(page, "")])
    absent = Answer("Not in the material. Page 12 is close.", [Citation(page, "")])
    answerable = Question(1, "keyword", "?", [12])
    unanswerable = Question(2, "unanswerable", "?", [])
    assert is_correct(answerable, cited)
    assert not is_correct(answerable, absent)
    assert not is_correct(answerable, Answer("I know this one."))
    assert is_correct(unanswerable, absent)
    assert not is_correct(unanswerable, cited)


def test_answer_report_counts_correct_answers():
    index = Index.build([Page("calc.pdf", 1, "limit"), Page("calc.pdf", 2, "area")], fake_embed)
    questions = [Question(1, "keyword", "limit", [1]), Question(2, "unanswerable", "area", [])]

    def cite_first_page(question, pages):
        return Answer("Yes.", [Citation(pages[0], "")])

    results = run_answers(index, questions, cite_first_page)
    report = answer_report(results)
    assert "Cites a correct page: 1/1" in report
    assert "Unanswerable questions refused: 0/1" in report
    assert "| limit | 1 | 1 | yes |" in report
    assert "## 1. limit\n\nYes." in answer_log(results)
