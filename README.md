# course-rag-qa

Ask a Calculus question and get an answer drawn only from the course PDF, with the exact page behind
each claim. If the material doesn't cover the question, the app says so.

It is free and private: search and answers both run on your own computer.

![The app explaining how to differentiate a nested function with the chain rule, citing pages 295 and 296](docs/screenshot.png)

*A real answer from the local model. The question never mentions the chain rule, but the search finds
the pages that introduce it.*

**[Read the full documentation](docs/DOCUMENTATION.md)**: how each part works, the formulas, the
evaluation, and a comparison of the free local model with the Claude API.

## How it works

```mermaid
flowchart LR
    A[PDF] --> B[Pages<br/>split into chunks]
    B --> C[BM25<br/>exact words]
    B --> D[MiniLM embeddings<br/>meaning]
    C --> E[Rank fusion<br/>top 5 pages]
    D --> E
    E --> F[Local model<br/>via Ollama]
    F --> H[Citation check]
    H --> G["Answer with [p. 296]<br/>references"]
```

1. **Read.** Each PDF page is extracted on its own. Long pages are split into overlapping chunks, and
   every chunk keeps its file name and page number.
2. **Retrieve.** BM25 finds pages that share the question's words. A small embedding model, run
   locally, finds pages with a similar meaning. Reciprocal rank fusion merges the two rankings.
3. **Answer.** The five best pages go to a small language model that runs on your computer. It must cite
   a page for its claims.
4. **Check.** The code looks up every cited page. A page that was not retrieved is flagged. An answer
   without any valid citation is replaced by "Not in the material" and the closest pages.

The Claude API is an optional, paid alternative to the local model.

| File | Job |
| --- | --- |
| [course_rag/ingest.py](course_rag/ingest.py) | PDF to pages to chunks |
| [course_rag/retrieval.py](course_rag/retrieval.py) | BM25, embeddings, rank fusion, index cache |
| [course_rag/generate.py](course_rag/generate.py) | Chooses the local model or Claude |
| [course_rag/local.py](course_rag/local.py) | Local model with Ollama, citation check |
| [course_rag/claude.py](course_rag/claude.py) | Claude API with native citations |
| [course_rag/evaluate.py](course_rag/evaluate.py) | Retrieval metrics and answer checks |
| [course_rag/cli.py](course_rag/cli.py), [app.py](app.py) | Command line and web page |

## Quickstart

You need Python 3.11 or newer and [Ollama](https://ollama.com/download).

```bash
git clone https://github.com/Abdou-2005/course-rag-qa && cd course-rag-qa
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
ollama pull qwen3.5:4b           # the local language model (3.3 GB)
python -m course_rag sample      # downloads the demo textbook (40 MB) and indexes two chapters
streamlit run app.py             # or: python -m course_rag ask "What is the chain rule?"
```

The model needs about 4 GB of memory. It is fast on a GPU and slower without one. Any other Ollama model
works with `--model`.

**Without Ollama**, you still see the best pages with the matching words highlighted.

**With the Claude API** (paid), set `ANTHROPIC_API_KEY` and add `--backend anthropic`, or choose it in the
app's sidebar.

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

### Answers from the local model

The same command checks that each answer cites a correct page, and that uncovered questions are refused.
The [fresh set](eval/holdout.jsonl) has 12 more questions, written to test the last change to the answer
code, with the key fixed before the model saw them.

| `qwen3.5:4b` | Main set | Fresh set |
| --- | --- | --- |
| Cites a correct page | 11/12 | 5/6 |
| Uncovered question refused | 3/3 | 5/6 |
| Median seconds per answer (RTX 5080 laptop GPU) | 1.7 | 1.3 |

Without the GPU, three test questions took 20 to 25 seconds each.

A correct page does not guarantee a correct answer. In one case the model cited a right page but wrongly
said that the material had no answer. The [documentation](docs/DOCUMENTATION.md#8-evaluation) lists every
kind of failure, and all answers are saved in [eval/](eval). The Claude backend has only been tested
against a fake API, so it has no scores yet.

## Limitations and next steps

- **Formulas.** Text extraction loses exponents, fractions and root signs. The prompt warns the
  model about this. The next step is extracting formulas as LaTeX, or using a model that reads images.
- **Scanned slides and handwritten notes.** These have no text layer, so they need OCR first.
- **Spoken questions.** Speech-to-text with Whisper could feed the same pipeline.
- **OneNote.** Course notes could be ingested from a PDF export, keeping page references.
- **Larger evaluation.** Real student questions, labelled by more than one person.

## Tests

`pytest` runs in seconds and needs no model, key or network. The tests cover page numbers surviving
chunking, retrieval on a small fixture, and checking citations with a fake Ollama server and Claude API. `ruff check .` is clean.

## Author

Abderrahman Fatihi, Computer Science student at Al Akhawayn University (AUI),
[github.com/Abdou-2005](https://github.com/Abdou-2005)

## Source and license of the demo material

The demo uses *Calculus Volume 1* by Gilbert Strang and Edwin "Jed" Herman, OpenStax, © 2018 Rice
University, licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Download for free at <https://openstax.org/details/books/calculus-volume-1>. The book is downloaded by
the `sample` command and is not included in this repository. The screenshot shows a short excerpt.
