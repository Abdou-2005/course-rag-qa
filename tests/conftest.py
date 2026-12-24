"""Shared helpers: a tiny PDF writer and a fake embedder, so tests need no network."""

from pathlib import Path

import numpy as np
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


def write_pdf(path: Path, page_texts: list[str]) -> None:
    """Write a PDF with one line of Helvetica text per page ("" makes a blank page)."""
    writer = PdfWriter()
    for text in page_texts:
        page = writer.add_blank_page(width=600, height=800)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        fonts = DictionaryObject({NameObject("/F1"): font})
        page[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): fonts})
        if text:
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)


# Each axis groups words with a related meaning, imitating what a real model learns.
TOPICS = [{"derivative", "slope", "rate"}, {"limit", "approaches"}, {"integral", "area"}]


def fake_embed(texts: list[str]) -> np.ndarray:
    """Embed a text as normalised counts of the topic words it contains."""
    rows = [[sum(w in topic for w in t.lower().split()) for topic in TOPICS] for t in texts]
    vectors = np.array(rows, dtype=np.float32) + 1e-6
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
