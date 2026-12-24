"""Run the Streamlit page in-process, with a small index and a fake answer."""

from pathlib import Path

import pytest
from conftest import fake_embed
from streamlit.testing.v1 import AppTest

from course_rag import generate
from course_rag.answer import Answer
from course_rag.ingest import Page
from course_rag.retrieval import Index

APP = str(Path("app.py").resolve())


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pages = [Page("calc.pdf", 4, "the limit of a function"), Page("calc.pdf", 9, "derivative")]
    index = Index.build(pages, fake_embed)
    index.save(tmp_path / ".index", {})
    monkeypatch.setattr(Index, "load", lambda folder: index)
    return AppTest.from_file(APP, default_timeout=20)


def ask(app, question):
    app.run()
    app.text_input(key="question").set_value(question)
    app.button[0].click().run()
    assert not app.exception


def test_shows_the_answer_with_its_page_markers(app, monkeypatch):
    monkeypatch.setattr(generate, "unavailable", lambda *_: None)
    monkeypatch.setattr(generate, "answer_question", lambda *_: Answer("A limit is … [p. 4]"))
    ask(app, "What is a limit?")
    shown = [element.value for element in app.markdown]
    assert "A limit is … [p. 4]" in shown
    assert "**calc.pdf, p. 4**" in shown


def test_dollar_signs_are_formulas_only_in_latex_answers(app, monkeypatch):
    monkeypatch.setattr(generate, "unavailable", lambda *_: None)
    replies = {
        "What is a square?": Answer("$x^2$ [p. 4]", latex=True),
        "What does it cost?": Answer("It costs $5 [p. 4]"),
    }
    monkeypatch.setattr(generate, "answer_question", lambda question, *_: replies[question])
    ask(app, "What is a square?")
    assert "$x^2$ [p. 4]" in [element.value for element in app.markdown]
    ask(app, "What does it cost?")
    assert r"It costs \$5 [p. 4]" in [element.value for element in app.markdown]


def test_retrieval_only_mode_still_shows_pages(app, monkeypatch):
    monkeypatch.setattr(generate, "unavailable", lambda *_: "Ollama is not running.")
    ask(app, "What is a limit?")
    assert [element.value for element in app.info] == ["Ollama is not running."]
    assert "**calc.pdf, p. 4**" in [element.value for element in app.markdown]


def test_explains_how_to_build_a_missing_index(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    app = AppTest.from_file(APP, default_timeout=20).run()
    assert "python -m course_rag sample" in app.warning[0].value
