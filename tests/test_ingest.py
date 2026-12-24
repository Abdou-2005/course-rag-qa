from conftest import write_pdf

from course_rag.ingest import Page, clean_text, load_pdf, split_page


def test_page_numbers_survive_parsing_and_blank_pages(tmp_path):
    pdf = tmp_path / "slides.pdf"
    write_pdf(pdf, ["limits", "", "derivatives"])
    pages = load_pdf(pdf)
    assert [(p.source_file, p.page, p.text) for p in pages] == [
        ("slides.pdf", 1, "limits"),
        ("slides.pdf", 3, "derivatives"),  # page 2 is blank, page 3 keeps its number
    ]


def test_page_range_keeps_the_original_numbers(tmp_path):
    pdf = tmp_path / "slides.pdf"
    write_pdf(pdf, ["one", "two", "three", "four"])
    assert [p.page for p in load_pdf(pdf, (2, 3))] == [2, 3]
    assert [p.page for p in load_pdf(pdf, (3, 99))] == [3, 4]


def test_long_page_is_split_with_overlap_and_keeps_its_page():
    words = [f"w{i}" for i in range(25)]
    chunks = split_page(Page("book.pdf", 7, " ".join(words)), size=10, overlap=3)
    assert all(c.key == ("book.pdf", 7) for c in chunks)
    assert chunks[0].text.split() == words[:10]
    assert chunks[1].text.split() == words[7:17]  # starts 3 words before the previous end
    assert {w for c in chunks for w in c.text.split()} == set(words)


def test_short_page_is_one_chunk():
    page = Page("book.pdf", 1, "The chain rule")
    assert split_page(page) == [page]


def test_clean_text_rejoins_tall_brackets():
    assert clean_text("f\n⎛\n⎝g(x)\n⎞\n⎠ is") == "f(g(x)) is"
