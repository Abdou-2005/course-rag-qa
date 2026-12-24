"""Choose who writes the answer: a free local model (default) or the Claude API."""

from __future__ import annotations

from course_rag import claude, local
from course_rag.answer import Answer
from course_rag.ingest import Page

BACKENDS = {"ollama": local, "anthropic": claude}
DEFAULT_BACKEND = "ollama"


def default_model(backend: str) -> str:
    """The model a backend uses unless another one is named."""
    return BACKENDS[backend].DEFAULT_MODEL


def unavailable(backend: str = DEFAULT_BACKEND, model: str | None = None) -> str | None:
    """Why no answer can be written (then only the pages are shown), or None if all is ready."""
    return BACKENDS[backend].unavailable(model or default_model(backend))


def answer_question(
    question: str,
    pages: list[Page],
    backend: str = DEFAULT_BACKEND,
    model: str | None = None,
    effort: str = "medium",
) -> Answer:
    """Answer from the pages. Only Claude uses `effort`."""
    if not pages:
        return Answer(problem="No page matches this question.")
    model = model or default_model(backend)
    if backend == "anthropic":
        return claude.answer(question, pages, model, effort)
    return local.answer(question, pages, model)
