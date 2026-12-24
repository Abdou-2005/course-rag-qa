# course-rag-qa

Ask a Calculus question and get an answer drawn only from the course PDF, with the exact page behind
each claim. If the material doesn't cover the question, the app says so.

![The app answering a question about nested functions in retrieval-only mode: the first page it finds, p. 295, states the chain rule](docs/screenshot.png)

*Retrieval-only mode, which needs no API key. The question never mentions the chain rule, but the
first page found is the one that introduces it. With a key, Claude's cited answer appears above the
pages.*

## How it works

```mermaid
flowchart LR
    A[PDF] --> B[Pages<br/>split into chunks]
    B --> C[BM25<br/>exact words]
    B --> D[MiniLM embeddings<br/>meaning]
    C --> E[Rank fusion<br/>top 5 pages]
    D --> E
    E --> F[Claude<br/>with citations]
    F --> G["Answer with [p. 296]<br/>references"]
```

1. **Read.** Each PDF page is extracted on its own. Long pages are split into overlapping chunks, and
   every chunk keeps its file name and page number.
2. **Retrieve.** BM25 finds pages that share the question's words. A small embedding model, run
   locally, finds pages with a similar meaning. Reciprocal rank fusion merges the two rankings.
3. **Answer.** The five best pages go to Claude, each as a separate document. Claude's API returns the
   passage behind each claim, so the page numbers come from the source and not from the model's memory.

| File | Job |
| --- | --- |
| [course_rag/ingest.py](course_rag/ingest.py) | PDF to pages to chunks |
| [course_rag/retrieval.py](course_rag/retrieval.py) | BM25, embeddings, rank fusion, index cache |
| [course_rag/generate.py](course_rag/generate.py) | Prompt, API request, citations to page numbers |
| [course_rag/evaluate.py](course_rag/evaluate.py) | Retrieval metrics and answer checks |
| [course_rag/cli.py](course_rag/cli.py), [app.py](app.py) | Command line and web page |

## Quickstart

You need Python 3.11 or newer.

```bash
git clone https://github.com/Abdou-2005/course-rag-qa && cd course-rag-qa
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m course_rag sample      # downloads the demo textbook (40 MB) and indexes two chapters
streamlit run app.py             # or: python -m course_rag ask "What is the chain rule?"
```

**Without an API key**, everything except the written answer works: you see the best pages with the
matching words highlighted. To turn on answers:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

**With your own slides**, put the PDFs in `data/` (git-ignored) and run `python -m course_rag index data/`.

Page numbers are positions in the PDF, the number a PDF viewer shows. In the demo textbook, p. 296 is
the page printed as 288.

## Evaluation

[eval/questions.jsonl](eval/questions.jsonl) has 15 questions on the limits and derivatives chapters
(218 pages). Twelve have answers, six worded like the textbook and six paraphrased the way a student
might ask. The other three are not covered by these chapters.

`python -m course_rag eval` reports how often a page that answers the question is ranked first, in the
top 3 or in the top 5, and the mean reciprocal rank (MRR):

| Retriever | hit@1 | hit@3 | hit@5 | MRR |
| --- | --- | --- | --- | --- |
| BM25 | 0.67 | 0.75 | 0.83 | 0.73 |
| Embeddings | 0.67 | **0.92** | **0.92** | 0.77 |
| Hybrid | **0.83** | **0.92** | **0.92** | **0.87** |

### What I learned

- **BM25 wins on exact terms.** For "What is the quotient rule for derivatives?" it ranks the right
  page first. Embeddings rank it third, behind a chapter glossary and the chain rule page.
- **Embeddings win when the wording differs.** For "If a function has a derivative somewhere, can it
  still have a jump there?" they rank a correct page third and BM25 tenth, because the book says
  "differentiable" and "continuous".
- **BM25 can confuse using a term with explaining it.** Its first result for the Intermediate Value
  Theorem is a worked example that repeats the name, not the page that states the theorem.
- **Every method fails on "How do I differentiate x raised to the power x?"** The PDF text flattens
  xˣ to `xx`, so there is nothing to match. Better formula extraction would help more here than a
  better retriever.

**How far to trust this.** Twelve questions is a small set, so one question moves a score by 0.08. A
page counts as correct only if it answers the question by itself. The answer key was written before
running any retriever. Reading the top results of all three then turned up three correct pages it had
missed, and these were added.

**Answers are not scored yet.** With credentials, the same command also checks that each answer cites
a correct page and that the three uncovered questions get "Not in the material". So far this part has
only been tested against a mocked API.

## Limitations and next steps

- **Formulas.** Text extraction loses exponents, fractions and root signs. The prompt warns Claude
  about this. The next step is extracting formulas as LaTeX, or sending Claude the page image.
- **Scanned slides and handwritten notes.** These have no text layer, so they need OCR first.
- **Spoken questions.** Speech-to-text with Whisper could feed the same pipeline.
- **OneNote.** Course notes could be ingested from a PDF export, keeping page references.
- **Larger evaluation.** Real student questions, labelled by more than one person.

## Tests

`pytest` runs in seconds and needs no key or network. The tests cover page numbers surviving chunking,
retrieval on a small fixture, and mapping citations to pages. `ruff check .` is clean.

## Author

Abderrahman Fatihi, Computer Science student at Al Akhawayn University (AUI),
[github.com/Abdou-2005](https://github.com/Abdou-2005)

## Source and license of the demo material

The demo uses *Calculus Volume 1* by Gilbert Strang and Edwin "Jed" Herman, OpenStax, © 2018 Rice
University, licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Download for free at <https://openstax.org/details/books/calculus-volume-1>. The book is downloaded by
the `sample` command and is not included in this repository. The screenshot shows a short excerpt.
