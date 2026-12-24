"""Command line: `python -m course_rag index | ask | eval | sample`."""

from __future__ import annotations

import argparse
import sys
import time
from functools import partial
from pathlib import Path

from course_rag.claude import EFFORTS
from course_rag.evaluate import (
    answer_log,
    answer_report,
    evaluate_retrieval,
    load_questions,
    retrieval_report,
    run_answers,
)
from course_rag.generate import (
    BACKENDS,
    DEFAULT_BACKEND,
    answer_question,
    default_model,
    unavailable,
)
from course_rag.ingest import find_pdfs
from course_rag.render import highlight, snippet
from course_rag.retrieval import RETRIEVERS, Hit, Index, build_or_load
from course_rag.sample import SAMPLE_PAGES, download_sample

INDEX_DIR = Path(".index")
QUESTIONS = Path("eval/questions.jsonl")


def page_range(text: str) -> tuple[int, int]:
    """Parse '131-348' (or a single page number)."""
    first, _, last = text.partition("-")
    try:
        numbers = int(first), int(last or first)
    except ValueError:
        raise argparse.ArgumentTypeError("use FIRST-LAST, for example 131-348") from None
    if not 1 <= numbers[0] <= numbers[1]:
        raise argparse.ArgumentTypeError("the first page must be 1 or more, and before the last")
    return numbers


def load_index() -> Index:
    """Open the cached index, or explain how to build it."""
    if not (INDEX_DIR / "index.json").exists():
        sys.exit(
            "No index yet. Run `python -m course_rag sample` for the demo textbook, or put PDFs "
            "in data/ and run `python -m course_rag index data/`."
        )
    return Index.load(INDEX_DIR)


def run_index(pdfs: list[Path], pages: tuple[int, int] | None) -> None:
    """Build the index if the PDFs or settings changed, and report what is in it."""
    start = time.perf_counter()
    try:
        index, built = build_or_load(pdfs, INDEX_DIR, pages)
    except ValueError as error:  # no text in the PDFs
        sys.exit(str(error))
    status = f"Indexed in {time.perf_counter() - start:.0f}s" if built else "Index is up to date"
    print(f"{status}: {len(index.pages)} pages, {len(index.chunk_text)} chunks.")


def print_hits(hits: list[Hit], question: str) -> None:
    """List the retrieved pages with a highlighted snippet of each."""
    before, after = ("\033[1;33m", "\033[0m") if sys.stdout.isatty() else ("**", "**")
    for number, hit in enumerate(hits, start=1):
        print(f"\n{number}. {hit.page.title}")
        print("   " + highlight(snippet(hit.passage, question), question, before, after))


def run_ask(args: argparse.Namespace) -> None:
    """Retrieve pages, then print a cited answer, or the pages if there is no answer."""
    hits = load_index().search(args.question, args.k, args.retriever)
    if args.retrieval_only:
        print_hits(hits, args.question)
        return
    pages = [hit.page for hit in hits]
    answer = answer_question(args.question, pages, args.backend, args.model, args.effort)
    if answer.text:
        print(answer.text)
        if answer.citations:
            print("\nSources:")
        for source in dict.fromkeys(answer.citations):
            quote = f': "{snippet(source.quote, args.question, 160)}"' if source.quote else ""
            print(f"  {source.page.title}{quote}")
    if answer.problem:
        print(f"\nNote: {answer.problem}")
    if not answer.text:
        print_hits(hits, args.question)


def run_eval(args: argparse.Namespace) -> None:
    """Report retrieval metrics and, if the backend is available, check every generated answer."""
    index, questions = load_index(), load_questions(args.questions)
    print(retrieval_report(evaluate_retrieval(index, questions), questions))
    if args.retrieval_only:
        return
    if reason := unavailable(args.backend, args.model):
        print(f"\nAnswers were not evaluated. {reason}")
        return
    model = args.model or default_model(args.backend)
    answer = partial(answer_question, backend=args.backend, model=model, effort=args.effort)
    answer("warm up", index.pages[:1])  # load the model first, so that it is not timed
    results = run_answers(index, questions, answer)
    print(f"\nModel: {model} ({args.backend})\n{answer_report(results)}")
    if args.save_answers:
        text = f"# Eval answers from {model}\n\n{answer_log(results)}"
        args.save_answers.write_text(text, encoding="utf-8", newline="\n")


def build_parser() -> argparse.ArgumentParser:
    """Define the commands and their flags."""
    parser = argparse.ArgumentParser(prog="python -m course_rag", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", help="index the PDFs in a folder")
    index.add_argument("folder", type=Path)
    index.add_argument("--pages", type=page_range, help="only index these PDF pages, e.g. 131-348")

    commands.add_parser("sample", help="download the demo textbook and index two chapters")

    ask = commands.add_parser("ask", help="answer a question from the indexed pages")
    ask.add_argument("question")
    ask.add_argument("--retriever", choices=RETRIEVERS, default="hybrid")
    ask.add_argument("-k", type=int, default=5, help="number of pages to retrieve (default: 5)")

    evaluate = commands.add_parser("eval", help="measure retrieval and answers on eval/")
    evaluate.add_argument("--questions", type=Path, default=QUESTIONS, help="a .jsonl file")
    evaluate.add_argument("--save-answers", type=Path, help="also write the answers to this file")
    for command in (ask, evaluate):
        command.add_argument(
            "--backend",
            choices=BACKENDS,
            default=DEFAULT_BACKEND,
            help="ollama is free and local (default); anthropic is the paid Claude API",
        )
        defaults = ", ".join(f"{default_model(name)} for {name}" for name in BACKENDS)
        command.add_argument("--model", help=f"default: {defaults}")
        command.add_argument("--effort", choices=EFFORTS, default="medium", help="Claude only")
        command.add_argument("--retrieval-only", action="store_true", help="only show the pages")
    return parser


def main() -> None:
    """Run one command."""
    # Windows consoles default to a legacy encoding that cannot print math symbols.
    sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args()

    if args.command == "index":
        pdfs = find_pdfs(args.folder)
        if not pdfs:
            sys.exit(f"No PDF files found in {args.folder}")
        run_index(pdfs, args.pages)
    elif args.command == "sample":
        print("Downloading OpenStax Calculus Volume 1 (40 MB, CC BY-NC-SA 4.0) ...")
        run_index([download_sample(Path("data"))], SAMPLE_PAGES)
    elif args.command == "ask":
        run_ask(args)
    elif args.command == "eval":
        run_eval(args)
