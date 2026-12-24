"""Free default backend: a small model run on this computer by Ollama.

A small model does not reliably follow citation rules, so the code checks every page it cites.
"""

from __future__ import annotations

import re

import httpx
import ollama

from course_rag.answer import NOT_IN_MATERIAL, WRITING_RULES, Answer, Citation, page_label
from course_rag.ingest import Page

DEFAULT_MODEL = "qwen3.5:4b"
CONTEXT_TOKENS = 16_384  # room for ten long pages; Ollama silently drops what does not fit
MAX_TOKENS = 1_024
TIMEOUT_SECONDS = 300

SYSTEM_PROMPT = (
    """\
You answer students' Calculus questions using only the course pages in the user's message.

- Use only facts stated on those pages. Do not add facts from your own knowledge.
- After every sentence that states a fact, cite the page it comes from: copy that page's label \
in square brackets, for example [p. 7]. Cite only pages you were given.
- If the pages do not answer the question, reply with exactly "Not in the material." and nothing \
else. A page that only mentions the topic, or covers a related one, does not answer the question.
- Write formulas in LaTeX between $ signs. For money, write "dollars" instead of the $ sign.
"""
    + WRITING_RULES
)

# Sent once if a reply has no valid label. Small models often forget them, then add them on request.
REMINDER = (
    "Your reply does not cite any of the pages. If the pages answer the question, repeat your "
    "answer with the page label after each statement. If they do not, reply with exactly "
    f'"{NOT_IN_MATERIAL}"'
)

# "p. 12", "pp. 3-4" and "Page 7" are page references; "p1" is a variable.
PAGE = r"\b(?:pages?|pp?)(?:\.\s*|\s+)"
BRACKETS = re.compile(rf"[\[(]([^\[\]()]*{PAGE}\d[^\[\]()]*)[\])]", re.IGNORECASE)
FIRST_REFERENCE = re.compile(rf"{PAGE}\d|$", re.IGNORECASE)
NUMBERS = re.compile(rf"(\d+)(?:\s*[-–]\s*(?:{PAGE})?(\d+))?", re.IGNORECASE)


def get_client() -> ollama.Client:
    """A client for the Ollama server on this computer (or the one in OLLAMA_HOST)."""
    return ollama.Client(timeout=TIMEOUT_SECONDS)


def explain_error(error: Exception, model: str) -> str:
    """A readable message for each kind of failure, with the command that fixes it."""
    if isinstance(error, ollama.ResponseError) and error.status_code == 404:
        return f"The local model is not downloaded yet. Run `ollama pull {model}`."
    if isinstance(error, ollama.ResponseError):
        return f"Ollama returned an error: {error.error}"
    if isinstance(error, httpx.TimeoutException):
        return "The local model took too long to answer. Try a smaller model or fewer pages."
    return (
        "Ollama is not running, so only the retrieved pages are shown. Install it from "
        f"https://ollama.com/download, start it, and run `ollama pull {model}`."
    )


# ConnectionError: Ollama is not running. httpx.HTTPError: timeouts and dropped connections.
ERRORS = (ollama.ResponseError, ConnectionError, httpx.HTTPError)


def unavailable(model: str) -> str | None:
    """Why this backend cannot be used, or None if it can."""
    try:
        get_client().show(model)
    except ERRORS as error:
        return explain_error(error, model)
    return None


def build_messages(question: str, pages: list[Page]) -> list[dict[str, str]]:
    """The rules, then every page under its label, then the question."""
    documents = "\n\n".join(
        f"=== Page label: [{page_label(page, pages)}] ===\n{page.text}" for page in pages
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{documents}\n\n=== Question ===\n{question}"},
    ]


def read_marker(marker: str, pages: list[Page]) -> tuple[list[Page], list[str]]:
    """Look up the pages named in one marker: "p. 12" or "a.pdf, p. 3; b.pdf, pp. 4-5".

    Returns the retrieved pages, and the references that match no retrieved page (or, when two
    files share a page number and no file is named, more than one).
    """
    found, unknown = [], []
    for part in marker.split(";"):
        named = {page.source_file for page in pages if page.source_file in part}
        candidates = [page for page in pages if not named or page.source_file in named]
        for name in named:
            part = part.replace(name, "")
        part = part[FIRST_REFERENCE.search(part).start() :]
        for first, last in NUMBERS.findall(part):
            for number in dict.fromkeys([first, last or first]):
                matches = [page for page in candidates if page.page == int(number)]
                if len(matches) == 1:
                    found += matches
                else:
                    unknown.append(f"p. {number}")
    return found, unknown


def check_citations(text: str, pages: list[Page]) -> tuple[str, list[Citation], list[str]]:
    """Rewrite markers in one style, and flag every reference to a page we did not retrieve."""
    citations: list[Citation] = []
    unknown: list[str] = []

    def rewrite(match: re.Match) -> str:
        found, missing = read_marker(match[1], pages)
        citations.extend(Citation(page) for page in found)
        unknown.extend(missing)
        markers = [f"[{page_label(page, pages)}]" for page in found]
        markers += [f"[{reference}: not a retrieved page]" for reference in missing]
        return " ".join(dict.fromkeys(markers))

    return BRACKETS.sub(rewrite, text), citations, list(dict.fromkeys(unknown))


def not_in_material(pages: list[Page], problem: str | None = None) -> Answer:
    """The refusal, written by code: it points to the best-ranked pages instead of guessing."""
    closest = ", ".join(page_label(page, pages) for page in pages[:3])
    return Answer(f"{NOT_IN_MATERIAL} The closest pages found are: {closest}.", problem=problem)


def parse_reply(reply: str, pages: list[Page], cut_off: bool = False) -> Answer | None:
    """The checked answer, or None if the reply neither refuses nor cites a retrieved page."""
    reply = reply.strip()
    if reply.lower().startswith(NOT_IN_MATERIAL.rstrip(".").lower()):
        return not_in_material(pages)
    text, citations, unknown = check_citations(reply, pages)
    if not citations:
        return None
    problems = []
    if unknown:
        problems.append(
            f"The answer refers to {', '.join(unknown)}, which was not retrieved. "
            "Do not rely on those claims."
        )
    if cut_off:
        problems.append("The answer was cut off because it reached the token limit.")
    return Answer(text, citations, " ".join(problems) or None, latex=True)


def answer(question: str, pages: list[Page], model: str) -> Answer:
    """Ask the local model. Failures come back as `problem`, so the pages can still be shown."""
    messages = build_messages(question, pages)
    # Temperature 0 and a fixed seed make the evaluation repeatable.
    options = {
        "temperature": 0,
        "seed": 0,
        "num_ctx": CONTEXT_TOKENS,
        "num_predict": MAX_TOKENS,
    }
    try:
        client = get_client()
        for _ in range(2):  # the first try, then one reminder to cite
            response = client.chat(model=model, messages=messages, think=False, options=options)
            reply = response.message.content or ""
            if checked := parse_reply(reply, pages, response.done_reason == "length"):
                return checked
            messages += [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": REMINDER},
            ]
    except ERRORS as error:
        return Answer(problem=explain_error(error, model))
    return not_in_material(
        pages, "The local model wrote a reply that cites no retrieved page, so it was discarded."
    )
