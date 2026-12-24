"""Turn retrieved passages into short snippets with the question's words highlighted."""

from __future__ import annotations

import re

from course_rag.retrieval import tokenize


def highlight(text: str, query: str, before: str, after: str) -> str:
    """Wrap every word of `text` that also appears in the question."""
    terms = set(tokenize(query))
    return re.sub(
        r"\w+", lambda m: f"{before}{m[0]}{after}" if m[0].lower() in terms else m[0], text
    )


def snippet(text: str, query: str, width: int = 320) -> str:
    """The part of `text` that contains the most question words, on one line."""
    text = " ".join(text.split())
    if len(text) <= width:
        return text
    terms = set(tokenize(query))
    matches = [m.start() for m in re.finditer(r"\w+", text) if m[0].lower() in terms] or [0]
    best = max(matches, key=lambda start: sum(start <= m < start + width for m in matches))
    start = text.rfind(" ", 0, max(best - 40, 0)) + 1  # keep a few words of context
    end = text.rfind(" ", start, start + width)
    return ("… " if start else "") + text[start:end] + " …"
