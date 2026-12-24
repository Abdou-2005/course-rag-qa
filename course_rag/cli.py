"""Command line: `python -m course_rag index | ask | eval | sample`."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from course_rag.evaluate import evaluate_retrieval, load_questions, retrieval_report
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
    index, built = build_or_load(pdfs, INDEX_DIR, pages)
    status = f"Indexed in {time.perf_counter() - start:.0f}s" if built else "Index is up to date"
    print(f"{status}: {len(index.pages)} pages, {len(index.chunk_text)} chunks.")


def print_hits(hits: list[Hit], question: str) -> None:
    """List the retrieved pages with a highlighted snippet of each."""
    before, after = ("\033[1;33m", "\033[0m") if sys.stdout.isatty() else ("**", "**")
    for number, hit in enumerate(hits, start=1):
        print(f"\n{number}. {hit.page.title}")
        print("   " + highlight(snippet(hit.passage, question), question, before, after))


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

    commands.add_parser("eval", help="measure retrieval on the questions in eval/")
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
        print_hits(load_index().search(args.question, args.k, args.retriever), args.question)
    elif args.command == "eval":
        questions = load_questions(QUESTIONS)
        print(retrieval_report(evaluate_retrieval(load_index(), questions), questions))
