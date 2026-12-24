"""PDF -> pages -> chunks. Every chunk keeps the file and page it came from."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

# MiniLM reads at most 256 tokens, so long pages are split into smaller windows.
CHUNK_WORDS = 130
OVERLAP_WORDS = 30


@dataclass(frozen=True)
class Page:
    """Text of one PDF page (or a piece of it: chunks use the same shape)."""

    source_file: str
    page: int  # 1-based position in the PDF, i.e. the number a PDF viewer shows
    text: str

    @property
    def key(self) -> tuple[str, int]:
        return (self.source_file, self.page)

    @property
    def title(self) -> str:
        return f"{self.source_file}, p. {self.page}"


def clean_text(text: str) -> str:
    """Rejoin tall brackets, which PDFs draw as separate pieces (⎛ ⎝x⎞ ⎠ -> (x))."""
    for top, bottom, bracket in ("⎛⎝(", "⎡⎣["):
        text = re.sub(rf"\s*{top}\s*{bottom}\s*", bracket, text)
    for top, bottom, bracket in ("⎞⎠)", "⎤⎦]"):
        text = re.sub(rf"\s*{top}\s*{bottom}", bracket, text)
    return text.strip()


def load_pdf(path: Path, page_range: tuple[int, int] | None = None) -> list[Page]:
    """Extract the text of each page, skipping pages with no text (e.g. scans)."""
    reader = PdfReader(path)
    first, last = page_range or (1, len(reader.pages))
    pages = []
    for number in range(max(first, 1), min(last, len(reader.pages)) + 1):
        text = clean_text(reader.pages[number - 1].extract_text())
        if text:
            pages.append(Page(path.name, number, text))
    return pages


def split_page(page: Page, size: int = CHUNK_WORDS, overlap: int = OVERLAP_WORDS) -> list[Page]:
    """Split a page into overlapping word windows; a short page stays whole."""
    words = list(re.finditer(r"\S+", page.text))
    chunks = []
    for start in range(0, len(words), size - overlap):
        window = words[start : start + size]
        text = page.text[window[0].start() : window[-1].end()]
        chunks.append(Page(page.source_file, page.page, text))
        if start + size >= len(words):
            break
    return chunks


def find_pdfs(folder: Path) -> list[Path]:
    """All PDFs in a folder, in a stable order."""
    return sorted(folder.glob("*.pdf"))
