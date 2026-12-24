"""Page retrieval: BM25, local embeddings, and a hybrid of both, with an on-disk cache."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from course_rag.ingest import CHUNK_WORDS, OVERLAP_WORDS, Page, load_pdf, split_page

RETRIEVERS = ("bm25", "embed", "hybrid")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RRF_K = 60  # standard constant from the RRF paper (Cormack et al., 2009)
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i if in is it of on or that the this to "
    "we what when where which why with you".split()
)

Embedder = Callable[[list[str]], np.ndarray]


@dataclass(frozen=True)
class Hit:
    """A retrieved page, its score, and the passage that made it match."""

    page: Page
    score: float
    passage: str


def tokenize(text: str) -> list[str]:
    """Lowercase words without stopwords (used by BM25 and by the highlighter)."""
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


@lru_cache(maxsize=1)
def _load_model():
    # Imported here because it takes seconds, and BM25 does not need it.
    from sentence_transformers import SentenceTransformer
    from transformers.utils import logging

    logging.disable_progress_bar()
    try:  # after the first download, work offline
        return SentenceTransformer(EMBEDDING_MODEL, device="cpu", local_files_only=True)
    except OSError:
        return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def embed_texts(texts: list[str]) -> np.ndarray:
    """Unit-length MiniLM vectors, so a dot product is the cosine similarity."""
    return _load_model().encode(texts, normalize_embeddings=True, show_progress_bar=False)


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = RRF_K) -> dict[int, float]:
    """Merge rankings: each one gives an item 1 / (k + rank). Raw scores are not compared."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return scores


class Index:
    """Searchable pages. Matching happens on chunks, results are whole pages."""

    def __init__(self, pages: list[Page], embeddings: np.ndarray, embedder: Embedder = embed_texts):
        self.pages = pages
        self.embeddings = embeddings
        self.embedder = embedder
        chunked = [(i, chunk.text) for i, page in enumerate(pages) for chunk in split_page(page)]
        self.chunk_page = [i for i, _ in chunked]  # chunk number -> page number in self.pages
        self.chunk_text = [text for _, text in chunked]
        self.bm25 = BM25Okapi([tokenize(text) for text in self.chunk_text])

    @classmethod
    def build(cls, pages: list[Page], embedder: Embedder = embed_texts) -> Index:
        """Embed every chunk of every page."""
        texts = [chunk.text for page in pages for chunk in split_page(page)]
        return cls(pages, embedder(texts), embedder)

    def _rank_pages(self, chunk_scores: np.ndarray) -> dict[int, tuple[float, int]]:
        """Best chunk per page, best page first: {page: (score, chunk)}. Zero scores are dropped."""
        best: dict[int, tuple[float, int]] = {}
        for chunk in np.argsort(-chunk_scores, kind="stable"):
            if chunk_scores[chunk] > 0:
                best.setdefault(self.chunk_page[chunk], (float(chunk_scores[chunk]), int(chunk)))
        return best

    def search(self, query: str, k: int | None = 5, retriever: str = "hybrid") -> list[Hit]:
        """The k best pages for a question (all matching pages if k is None)."""
        if retriever not in RETRIEVERS:
            raise ValueError(f"retriever must be one of {RETRIEVERS}")
        rankings = []
        if retriever in ("bm25", "hybrid"):
            rankings.append(self._rank_pages(np.array(self.bm25.get_scores(tokenize(query)))))
        if retriever in ("embed", "hybrid"):
            rankings.append(self._rank_pages(self.embeddings @ self.embedder([query])[0]))

        if retriever == "hybrid":
            scores = reciprocal_rank_fusion([list(ranking) for ranking in rankings])
        else:
            scores = {page: score for page, (score, _) in rankings[0].items()}

        hits = []
        for page in sorted(scores, key=scores.__getitem__, reverse=True)[:k]:
            # Show the matching chunk from whichever retriever ranked this page higher.
            source = min((r for r in rankings if page in r), key=lambda r: list(r).index(page))
            hits.append(Hit(self.pages[page], scores[page], self.chunk_text[source[page][1]]))
        return hits

    def save(self, folder: Path, fingerprint: dict) -> None:
        """Write pages as JSON and vectors as .npy (no pickle, so it is safe to load)."""
        folder.mkdir(parents=True, exist_ok=True)
        data = {"fingerprint": fingerprint, "pages": [asdict(page) for page in self.pages]}
        (folder / "index.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        np.save(folder / "embeddings.npy", self.embeddings)

    @classmethod
    def load(cls, folder: Path, embedder: Embedder = embed_texts) -> Index:
        """Read a saved index; BM25 is rebuilt from the text in milliseconds."""
        data = json.loads((folder / "index.json").read_text(encoding="utf-8"))
        pages = [Page(**page) for page in data["pages"]]
        return cls(pages, np.load(folder / "embeddings.npy"), embedder)


def fingerprint(pdfs: list[Path], page_range: tuple[int, int] | None) -> dict:
    """Everything the index depends on. If it changes, the cache is stale."""
    return {
        "files": [[pdf.name, pdf.stat().st_size, pdf.stat().st_mtime_ns] for pdf in pdfs],
        "page_range": list(page_range) if page_range else None,
        "chunking": [CHUNK_WORDS, OVERLAP_WORDS],
        "model": EMBEDDING_MODEL,
    }


def build_or_load(
    pdfs: list[Path],
    folder: Path,
    page_range: tuple[int, int] | None = None,
    embedder: Embedder = embed_texts,
) -> tuple[Index, bool]:
    """Return (index, was_built): reuse the cache unless the PDFs or settings changed."""
    wanted = fingerprint(pdfs, page_range)
    saved = folder / "index.json"
    if saved.exists() and json.loads(saved.read_text(encoding="utf-8"))["fingerprint"] == wanted:
        return Index.load(folder, embedder), False
    pages = [page for pdf in pdfs for page in load_pdf(pdf, page_range)]
    if not pages:
        raise ValueError("No text found. Scanned PDFs need OCR first.")
    index = Index.build(pages, embedder)
    index.save(folder, wanted)
    return index, True
