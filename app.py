"""One-page web app: `streamlit run app.py`."""

import html

import streamlit as st

from course_rag.answer import Answer
from course_rag.cli import INDEX_DIR
from course_rag.generate import BACKENDS, answer_question, default_model, unavailable
from course_rag.render import highlight
from course_rag.retrieval import RETRIEVERS, Index
from course_rag.sample import SAMPLE_NAME

BACKEND_NAMES = {"ollama": "Local model (free)", "anthropic": "Claude API (paid)"}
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
    backend = st.radio("Answers from", BACKENDS, format_func=BACKEND_NAMES.get)
    # The key gives each backend its own box, so switching shows the right default.
    model = st.text_input("Model", default_model(backend), key=f"model-{backend}")

with st.form("ask"):
    question = st.text_input("Question", key="question", placeholder="What is the chain rule?")
    st.form_submit_button("Ask", type="primary")

if question.strip():
    with st.spinner("Searching the pages and writing an answer…"):
        hits = index.search(question, k, retriever)
        off = unavailable(backend, model)
        pages = [hit.page for hit in hits]
        answer = Answer(problem=off) if off else answer_question(question, pages, backend, model)

    if answer.text:
        # Outside LaTeX answers, a bare $ is money and must not start a formula.
        st.markdown(answer.text if answer.latex else answer.text.replace("$", r"\$"))
    if answer.problem:
        (st.info if off else st.warning)(answer.problem)

    with st.expander(f"Retrieved pages ({len(hits)})", expanded=not answer.text):
        for hit in hits:
            st.markdown(f"**{hit.page.title}**")
            st.html(highlight(html.escape(hit.passage), question, "<mark>", "</mark>"))

if any(page.source_file == SAMPLE_NAME for page in index.pages):
    st.caption(SAMPLE_CREDIT)
