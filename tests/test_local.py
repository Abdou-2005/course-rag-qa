"""The real Ollama client runs against a fake HTTP transport: no server or model is needed."""

import json

import httpx
import ollama
import pytest

from course_rag import local
from course_rag.generate import answer_question, unavailable
from course_rag.ingest import Page

PAGES = [
    Page("derivatives.pdf", 12, "The chain rule states ..."),
    Page("derivatives.pdf", 40, "Marginal cost is ..."),
]
TWO_FILES = [Page("a.pdf", 3, "limit"), Page("b.pdf", 3, "area"), Page("b.pdf", 8, "sum")]


@pytest.fixture
def server(monkeypatch):
    """Answer every request with `server.text`, and record what was sent in `server.requests`."""

    class FakeServer:
        status = 200
        error: Exception | None = None
        text = ""
        later_text = None  # the reply to every request after the first, if it differs
        done_reason = "stop"

        def __init__(self):
            self.requests = []

        def handle(self, request):
            self.requests.append(json.loads(request.content))
            if self.error:
                raise self.error
            if self.status != 200:
                return httpx.Response(self.status, json={"error": "model not found"})
            is_later = len(self.requests) > 1 and self.later_text is not None
            message = {"role": "assistant", "content": self.later_text if is_later else self.text}
            reply = {"model": "m", "message": message, "done_reason": self.done_reason}
            return httpx.Response(200, json=reply)

    fake = FakeServer()
    client = ollama.Client(transport=httpx.MockTransport(fake.handle))
    monkeypatch.setattr(local, "get_client", lambda: client)
    return fake


def test_ollama_is_the_default_and_gets_labelled_pages(server):
    server.text = "Multiply the derivatives [p. 12]."
    answer = answer_question("What is the chain rule?", PAGES)
    assert answer.text == "Multiply the derivatives [p. 12]."
    assert [c.page for c in answer.citations] == [PAGES[0]]
    assert answer.problem is None

    request = server.requests[0]
    assert request["model"] == local.DEFAULT_MODEL
    assert request["options"]["temperature"] == 0
    prompt = request["messages"][1]["content"]
    assert "[p. 12] ===\nThe chain rule states ..." in prompt
    assert "[p. 40] ===\nMarginal cost is ..." in prompt
    assert prompt.endswith("What is the chain rule?")


@pytest.mark.parametrize(
    ("marker", "pages"),
    [
        ("[p. 12]", [12]),
        ("[p. 12, p. 40]", [12, 40]),
        ("[p. 12, 40]", [12, 40]),
        ("[pp. 12-40]", [12, 40]),
        ("(p. 40)", [40]),
        ("[Page 12]", [12]),
        ("[derivatives.pdf, p. 12]", [12]),
    ],
)
def test_marker_styles_small_models_use(marker, pages):
    text, citations, unknown = local.check_citations(f"Fact {marker}.", PAGES)
    assert [c.page.page for c in citations] == pages
    assert text == "Fact " + " ".join(f"[p. {page}]" for page in pages) + "."
    assert unknown == []


@pytest.mark.parametrize("text", ["f(p1) = 2", "the interval [1, 12]", "see step (12)"])
def test_math_is_not_mistaken_for_a_citation(text):
    assert local.check_citations(text, PAGES) == (text, [], [])


def test_page_that_was_not_retrieved_is_flagged(server):
    server.text = "True [p. 12]. Invented [p. 99]."
    answer = answer_question("?", PAGES)
    assert answer.text == "True [p. 12]. Invented [p. 99: not a retrieved page]."
    assert [c.page.page for c in answer.citations] == [12]
    assert "p. 99" in answer.problem


@pytest.mark.parametrize("text", ["The answer is 4.", "The answer is 4 [p. 99].", ""])
def test_reply_without_a_valid_citation_is_discarded(server, text):
    server.text = text
    answer = answer_question("?", PAGES)
    assert answer.not_in_material
    assert answer.text == "Not in the material. The closest pages found are: p. 12, p. 40."
    assert "discarded" in answer.problem


def test_forgotten_citation_gets_one_reminder(server):
    server.text, server.later_text = "Multiply them.", "Multiply them [p. 12]."
    answer = answer_question("?", PAGES)
    assert answer.text == "Multiply them [p. 12]."
    assert answer.problem is None
    first, second = server.requests
    assert second["messages"][:2] == first["messages"]
    assert second["messages"][2] == {"role": "assistant", "content": "Multiply them."}
    assert second["messages"][3]["content"] == local.REMINDER


def test_model_that_never_cites_is_asked_only_twice(server):
    server.text = "Trust me."
    assert answer_question("?", PAGES).not_in_material
    assert len(server.requests) == 2


def test_refusal_points_to_the_closest_pages(server):
    server.text = "Not in the material."
    answer = answer_question("What is a Taylor series?", PAGES)
    assert answer.text == "Not in the material. The closest pages found are: p. 12, p. 40."
    assert answer.citations == []
    assert answer.problem is None


def test_several_files_need_the_file_name():
    text, citations, unknown = local.check_citations("[a.pdf, p. 3; b.pdf, p. 8]", TWO_FILES)
    assert text == "[a.pdf, p. 3] [b.pdf, p. 8]"
    assert [c.page for c in citations] == [TWO_FILES[0], TWO_FILES[2]]
    assert unknown == []
    # p. 3 exists in both files, so a bare number does not say which one is meant.
    assert local.check_citations("[p. 3]", TWO_FILES)[2] == ["p. 3"]


def test_cut_off_answer_is_kept_and_flagged(server):
    server.text, server.done_reason = "The chain rule [p. 12] says", "length"
    answer = answer_question("?", PAGES)
    assert answer.text == "The chain rule [p. 12] says"
    assert "cut off" in answer.problem


def test_missing_model_names_the_pull_command(server):
    server.status = 404
    assert "ollama pull tiny" in unavailable("ollama", "tiny")
    assert "ollama pull tiny" in answer_question("?", PAGES, model="tiny").problem


def test_ollama_not_running(server):
    server.error = httpx.ConnectError("refused")
    assert "not running" in unavailable()
    answer = answer_question("?", PAGES)
    assert answer.text == ""
    assert "not running" in answer.problem


def test_slow_model_times_out(server):
    server.error = httpx.ReadTimeout("slow")
    assert "too long" in answer_question("?", PAGES).problem
