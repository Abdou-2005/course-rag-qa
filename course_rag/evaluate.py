"""Measure retrieval and answers on questions whose answer pages were checked by hand."""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from course_rag.generate import Answer
from course_rag.ingest import Page
from course_rag.retrieval import RETRIEVERS, Hit, Index

CUTOFFS = (1, 3, 5)


@dataclass(frozen=True)
class Question:
    """An eval question. `pages` lists every page that answers it; empty = not in the material."""

    id: int
    kind: str
    question: str
    pages: list[int]


def load_questions(path: Path) -> list[Question]:
    """Read one JSON object per line."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [Question(**json.loads(line)) for line in lines if line.strip()]


def first_correct_rank(hits: list[Hit], pages: list[int]) -> int | None:
    """1 if the top hit answers the question, 2 if the second does, ... None if no hit does."""
    ranks = (rank for rank, hit in enumerate(hits, start=1) if hit.page.page in pages)
    return next(ranks, None)


def summarize(ranks: list[int | None]) -> dict[str, float]:
    """hit@k: share of questions with a correct page in the top k. MRR: mean of 1 / rank."""
    found = [rank for rank in ranks if rank is not None]
    metrics = {f"hit@{k}": sum(rank <= k for rank in found) / len(ranks) for k in CUTOFFS}
    metrics["MRR"] = sum(1 / rank for rank in found) / len(ranks)
    return metrics


def evaluate_retrieval(index: Index, questions: list[Question]) -> dict[str, list[int | None]]:
    """Rank of the first correct page per answerable question, for each retriever."""
    answerable = [q for q in questions if q.pages]
    return {
        name: [
            first_correct_rank(index.search(q.question, None, name), q.pages) for q in answerable
        ]
        for name in RETRIEVERS
    }


def markdown_table(header: list[str], rows: list[list[str]]) -> str:
    """Format rows so they can be pasted into the README."""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def retrieval_report(ranks: dict[str, list[int | None]], questions: list[Question]) -> str:
    """The summary table, then the rank of the first correct page for each question."""
    summaries = {name: summarize(values) for name, values in ranks.items()}
    columns = list(next(iter(summaries.values())))
    summary = markdown_table(
        ["Retriever", *columns],
        [[name, *(f"{s[column]:.2f}" for column in columns)] for name, s in summaries.items()],
    )
    answerable = [q for q in questions if q.pages]
    details = markdown_table(
        ["Question", "Kind", *ranks],
        [
            [q.question, q.kind, *(str(values[i] or "-") for values in ranks.values())]
            for i, q in enumerate(answerable)
        ],
    )
    return f"{summary}\n\nRank of the first correct page:\n\n{details}"


def is_correct(question: Question, answer: Answer) -> bool:
    """Cites a page that answers the question, or says so when the material has no answer."""
    if not question.pages:
        return answer.not_in_material
    cited = {citation.page.page for citation in answer.citations}
    return not answer.not_in_material and bool(cited & set(question.pages))


def evaluate_answers(
    index: Index, questions: list[Question], answer: Callable[[str, list[Page]], Answer], k: int = 5
) -> str:
    """Generate an answer to every question, then report what was cited and whether it is right."""

    def ask(question: Question) -> Answer:
        return answer(question.question, [hit.page for hit in index.search(question.question, k)])

    index.search("warm up")  # load the embedding model once, before the threads start
    with ThreadPoolExecutor(max_workers=4) as pool:
        answers = list(pool.map(ask, questions))

    rows = []
    for question, reply in zip(questions, answers, strict=True):
        cited = sorted({citation.page.page for citation in reply.citations})
        said = "not in the material" if reply.not_in_material else ", ".join(map(str, cited)) or "-"
        verdict = "yes" if is_correct(question, reply) else "no"
        expected = ", ".join(map(str, question.pages)) or "not in the material"
        rows.append([question.question, expected, reply.problem or said, verdict])
    correct = sum(row[-1] == "yes" for row in rows)
    table = markdown_table(["Question", "Correct pages", "Cited pages", "Correct"], rows)
    return f"Answers: {correct}/{len(rows)} correct\n\n{table}"
