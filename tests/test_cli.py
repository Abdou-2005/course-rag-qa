import pytest
from conftest import write_pdf

from course_rag.cli import page_range, run_index


def test_scanned_pdf_gives_a_clear_message(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_pdf(tmp_path / "scan.pdf", ["", ""])  # pages without a text layer
    with pytest.raises(SystemExit, match="OCR"):
        run_index([tmp_path / "scan.pdf"], None)


def test_page_range():
    assert page_range("131-348") == (131, 348)
    assert page_range("7") == (7, 7)
