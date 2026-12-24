"""The real SDK runs against a fake HTTP transport: no key and no network are needed."""

import json

import anthropic
import httpx2
import pytest

from course_rag import claude
from course_rag.claude import NO_CREDENTIALS
from course_rag.generate import answer_question, unavailable
from course_rag.ingest import Page


def ask(question, pages, **options):
    return answer_question(question, pages, backend="anthropic", **options)


PAGES = [
    Page("derivatives.pdf", 12, "The chain rule states ..."),
    Page("derivatives.pdf", 40, "Marginal cost is ..."),
]


def text_block(text, *cited):
    """A text block citing (document_index, quote) pairs, shaped like the API's response."""
    citations = [
        {
            "type": "char_location",
            "cited_text": quote,
            "document_index": index,
            "document_title": "unused",
            "start_char_index": 0,
            "end_char_index": len(quote),
        }
        for index, quote in cited
    ]
    return {"type": "text", "text": text, "citations": citations or None}


@pytest.fixture
def api(monkeypatch):
    """Answer every request with `api.reply`, and record what was sent in `api.requests`."""

    class FakeApi:
        status = 200
        requests: list[httpx2.Request] = []
        reply: dict = {}

        def handle(self, request):
            self.requests.append(request)
            return httpx2.Response(self.status, json=self.reply)

        def set_reply(self, content, stop_reason="end_turn", stop_details=None):
            self.reply = {
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-6",
                "content": content,
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "stop_details": stop_details,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }

    fake = FakeApi()
    fake.requests = []
    transport = httpx2.MockTransport(fake.handle)
    client = anthropic.Anthropic(
        api_key="test",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=transport),
    )
    monkeypatch.setattr(claude, "get_client", lambda: client)
    return fake


def test_citations_become_page_markers(api):
    api.set_reply(
        [
            {"type": "thinking", "thinking": "", "signature": "x"},
            text_block("Multiply the derivatives.", (0, "The chain rule states ...")),
            text_block(" It is also used for cost.\n", (1, "Marginal"), (1, "cost"), (0, "chain")),
            text_block("Good luck!"),
        ]
    )
    answer = ask("What is the chain rule?", PAGES)
    assert answer.text == (
        "Multiply the derivatives. [p. 12] It is also used for cost. [p. 40] [p. 12]\nGood luck!"
    )
    assert [c.page.page for c in answer.citations] == [12, 40, 40, 12]
    assert answer.citations[0].quote == "The chain rule states ..."
    assert answer.problem is None


def test_markers_name_the_file_when_there_are_several(api):
    api.set_reply([text_block("Yes.", (1, "limit"))])
    pages = [PAGES[0], Page("limits.pdf", 3, "limit")]
    assert ask("?", pages).text == "Yes. [limits.pdf, p. 3]"


def test_request_has_one_citable_document_per_page(api):
    api.set_reply([text_block("ok")])
    ask("What is the chain rule?", PAGES, model="claude-sonnet-5-6", effort="low")

    request = api.requests[0]
    body = json.loads(request.content)
    *documents, question = body["messages"][0]["content"]
    assert [d["title"] for d in documents] == ["derivatives.pdf, p. 12", "derivatives.pdf, p. 40"]
    assert [d["source"]["data"] for d in documents] == [page.text for page in PAGES]
    assert all(d["citations"] == {"enabled": True} for d in documents)
    assert question == {"type": "text", "text": "What is the chain rule?"}
    assert (body["model"], body["output_config"]) == ("claude-sonnet-5-6", {"effort": "low"})
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in request.headers["anthropic-beta"]


def test_not_in_the_material(api):
    api.set_reply([text_block("Not in the material. Page 12 is the closest.", (0, "chain"))])
    assert ask("What is a Taylor series?", PAGES).not_in_material


def test_refusal_discards_partial_text(api):
    details = {"type": "refusal", "category": None, "explanation": "Policy."}
    api.set_reply([text_block("Partial")], "refusal", details)
    answer = ask("?", PAGES)
    assert answer.text == ""
    assert "declined" in answer.problem and "Policy." in answer.problem


def test_cut_off_answer_is_kept_and_flagged(api):
    api.set_reply([text_block("The chain rule")], "max_tokens")
    answer = ask("?", PAGES)
    assert answer.text == "The chain rule"
    assert "cut off" in answer.problem


def test_api_errors_become_a_readable_problem(api):
    api.status = 401
    api.reply = {"type": "error", "error": {"type": "authentication_error", "message": "bad key"}}
    assert "credentials" in ask("?", PAGES).problem


def test_without_credentials_generation_is_off(monkeypatch):
    monkeypatch.setattr(claude, "get_client", lambda: None)
    assert ask("?", PAGES).problem == NO_CREDENTIALS
    assert unavailable("anthropic") == NO_CREDENTIALS
