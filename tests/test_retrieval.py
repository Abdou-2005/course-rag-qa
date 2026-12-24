import pytest
from conftest import fake_embed, write_pdf

from course_rag.ingest import Page
from course_rag.retrieval import Index, build_or_load, reciprocal_rank_fusion

PAGES = [
    Page("calc.pdf", 10, "the limit describes what a function approaches"),
    Page("calc.pdf", 11, "the derivative of a function at a point"),
    Page("calc.pdf", 12, "the integral measures area under a curve"),
    Page("calc.pdf", 13, "exercises about polynomials and trigonometry"),
]


@pytest.fixture
def index():
    return Index.build(PAGES, fake_embed)


def test_bm25_finds_the_page_with_the_exact_word(index):
    hits = index.search("What is an integral?", retriever="bm25")
    assert [hit.page.page for hit in hits] == [12]  # pages without the word are not returned


def test_embeddings_find_a_paraphrase_that_bm25_misses(index):
    question = "slope"  # not on any page, but related to "derivative"
    assert index.search(question, retriever="bm25") == []
    assert index.search(question, k=1, retriever="embed")[0].page.page == 11


@pytest.mark.parametrize("retriever", ["bm25", "embed", "hybrid"])
def test_every_retriever_ranks_the_obvious_page_first(index, retriever):
    top = index.search("limit approaches", k=2, retriever=retriever)[0]
    assert (top.page.source_file, top.page.page) == ("calc.pdf", 10)
    assert "limit" in top.passage


def test_each_page_is_returned_once_even_if_several_chunks_match():
    long_page = Page("calc.pdf", 5, "limit " * 400)
    index = Index.build([long_page, *PAGES], fake_embed)
    numbers = [hit.page.page for hit in index.search("limit", k=None)]
    assert len(numbers) == len(set(numbers))


def test_unknown_retriever_is_rejected(index):
    with pytest.raises(ValueError):
        index.search("limit", retriever="magic")


def test_rrf_rewards_agreement_between_rankings():
    scores = reciprocal_rank_fusion([[1, 2, 3], [2, 4, 1]], k=60)
    assert max(scores, key=scores.get) == 2
    assert scores[2] == pytest.approx(1 / 62 + 1 / 61)


def test_cache_is_reused_until_the_settings_change(tmp_path):
    pdf = tmp_path / "slides.pdf"
    write_pdf(pdf, ["limit", "derivative", "integral"])
    cache = tmp_path / ".index"

    first, built = build_or_load([pdf], cache, embedder=fake_embed)
    assert built
    again, built = build_or_load([pdf], cache, embedder=fake_embed)
    assert not built
    assert again.pages == first.pages
    assert again.search("derivative")[0].page.key == ("slides.pdf", 2)

    _, built = build_or_load([pdf], cache, page_range=(1, 2), embedder=fake_embed)
    assert built
