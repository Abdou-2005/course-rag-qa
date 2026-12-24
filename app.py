"""One-page web app: `streamlit run app.py`."""

import html

import streamlit as st

from course_rag.cli import INDEX_DIR
from course_rag.generate import DEFAULT_MODEL, NO_CREDENTIALS, answer_question
from course_rag.render import highlight
from course_rag.retrieval import RETRIEVERS, Index
from course_rag.sample import SAMPLE_NAME

SAMPLE_CREDIT = (
    "Demo source: *Calculus Volume 1*, Strang and Herman, OpenStax, "
    "[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Download for free at "
    "https://openstax.org/details/books/calculus-volume-1."
)


@st.cache_resource(show_spinner="Loading the index…")
def load_index(modified: float) -> Index:
    """Keep the index in memory. `modified` changes when it is rebuilt, which reloads it."""
    return Index.load(INDEX_DIR)


st.set_page_config(page_title="Course Q&A", page_icon="📘")
st.title("Course Q&A")
st.write("Answers come only from the course pages, with the page number behind each claim.")

index_file = INDEX_DIR / "index.json"
if not index_file.exists():
    st.warning("No index yet. Run `python -m course_rag sample`, then reload this page.")
    st.stop()
index = load_index(index_file.stat().st_mtime)

with st.sidebar:
    retriever = st.radio("Retriever", RETRIEVERS, index=RETRIEVERS.index("hybrid"))
    k = st.slider("Pages to retrieve", 1, 10, 5)
    model = st.text_input("Claude model", DEFAULT_MODEL)

with st.form("ask"):
    question = st.text_input("Question", key="question", placeholder="What is the chain rule?")
    st.form_submit_button("Ask", type="primary")

if question.strip():
    with st.spinner("Searching the pages and writing an answer…"):
        hits = index.search(question, k, retriever)
        answer = answer_question(question, [hit.page for hit in hits], model)

    if answer.text:
        st.markdown(answer.text.replace("$", r"\$"))  # a bare $ would start a LaTeX formula
    if answer.problem:
        (st.info if answer.problem == NO_CREDENTIALS else st.warning)(answer.problem)

    with st.expander(f"Retrieved pages ({len(hits)})", expanded=not answer.text):
        for hit in hits:
            st.markdown(f"**{hit.page.title}**")
            st.html(highlight(html.escape(hit.passage), question, "<mark>", "</mark>"))

if any(page.source_file == SAMPLE_NAME for page in index.pages):
    st.caption(SAMPLE_CREDIT)
