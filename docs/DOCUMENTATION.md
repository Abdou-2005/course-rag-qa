# Documentation

This document explains how course-rag-qa works, why it is built this way, and how well it performs.
It assumes you can read basic Python. Every other term is explained when it first appears. For
installation, see the [README](../README.md).

**Contents**

1. [The problem and the idea](#1-the-problem-and-the-idea)
2. [Architecture](#2-architecture)
3. [Ingestion and chunking](#3-ingestion-and-chunking)
4. [Keyword search: BM25](#4-keyword-search-bm25)
5. [Meaning search: embeddings](#5-meaning-search-embeddings)
6. [Combining both: reciprocal rank fusion](#6-combining-both-reciprocal-rank-fusion)
7. [Generation and citations](#7-generation-and-citations)
8. [Evaluation](#8-evaluation)
9. [Local model or Claude API?](#9-local-model-or-claude-api)
10. [Limitations](#10-limitations)
11. [How the Claude API could improve performance](#11-how-the-claude-api-could-improve-performance)
12. [Files, commands and settings](#12-files-commands-and-settings)
13. [References](#13-references)

## 1. The problem and the idea

A large language model (LLM) can answer Calculus questions from memory, but a student cannot see
where the answer came from. It may use a different notation from the course, or be wrong while
sounding certain.

This project uses **retrieval-augmented generation (RAG)**. The program first *retrieves* the course
pages most likely to hold the answer. Then a language model *generates* an answer from those pages
only, and names the page behind each claim. The student can open that page and check. If the pages do
not hold the answer, the right reply is "Not in the material".

The two halves can fail separately, so they are built and measured separately. If the right page is
never retrieved, no language model can cite it.

## 2. Architecture

```mermaid
flowchart TB
    subgraph once["Once per PDF: python -m course_rag index"]
        PDF --> pages["Pages<br/>ingest.py"] --> chunks["Overlapping chunks<br/>ingest.py"] --> index["Index on disk<br/>retrieval.py"]
    end
    subgraph each["For each question"]
        Q[Question] --> bm25["BM25 ranking"] & emb["Embedding ranking"]
        bm25 & emb --> rrf["Rank fusion<br/>top 5 pages"]
        rrf --> pick{"Backend<br/>generate.py"}
        pick -->|"ollama (default)"| local["Local model<br/>+ citation check<br/>local.py"]
        pick -->|anthropic| claude["Claude API<br/>native citations<br/>claude.py"]
        pick -->|none available| only["Show the pages only"]
        local & claude --> A["Answer with [p. N]"]
    end
    index --> bm25 & emb
```

With the default backend, everything runs on your own computer. The internet is only needed to
download the software, the two models and the demo textbook.

## 3. Ingestion and chunking

*Code: [ingest.py](../course_rag/ingest.py)*

**Pages.** `pypdf` extracts the text of each PDF page separately. Each page keeps its file name and
its position in the PDF. This is what makes citations possible later: the page number is recorded at
the start and never guessed.

**Chunks.** The embedding model (section 5) reads at most 256 tokens at a time. A token is a word or a
piece of a word. A full page is often longer, so it is split into windows of 130 words. Neighbouring
windows share 30 words, so a definition that falls on a boundary is still whole in one of them. The
demo has 218 pages and 704 chunks.

**Search small, answer big.** Search compares the question with chunks, because a short passage gives
a sharper match. The language model then gets the *whole page*, because a theorem and its conditions
may be in different chunks.

**Formulas are the weak point.** A PDF stores characters at positions, not mathematics. Extraction
turns x² into `x2` and flattens fractions. The code repairs one common case, tall brackets drawn in
several pieces. The rest is a known limitation (section 10).

## 4. Keyword search: BM25

*Code: `Index` in [retrieval.py](../course_rag/retrieval.py), using the `rank-bm25` library*

BM25 scores a chunk by the question words it contains. It follows three common-sense ideas:

- A rare word such as "quotient" says more than a common one such as "function".
- Repeating a word helps, but less each time.
- A match in a short chunk means more than the same match in a long one.

For a question $Q$ with words $q_1, \dots, q_n$ and a chunk $D$:

$$
\text{score}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot
\frac{f(q_i, D)\,(k_1 + 1)}{f(q_i, D) + k_1 \left(1 - b + b\,\frac{|D|}{\text{avgdl}}\right)}
\qquad
\text{IDF}(q) = \ln\frac{N - n(q) + 0.5}{n(q) + 0.5}
$$

| Symbol | Meaning | Here |
| --- | --- | --- |
| $f(q, D)$ | how often word $q$ occurs in chunk $D$ | |
| $\lvert D\rvert$, avgdl | length of the chunk, and the average length | average 79 words, stopwords removed |
| $N$, $n(q)$ | number of chunks, and how many contain $q$ | $N = 704$ |
| $k_1$ | how fast repeated words stop helping | 1.5 (library default) |
| $b$ | how strongly long chunks are penalised | 0.75 (library default) |

This IDF turns negative for a word found in more than half of the chunks. The library then replaces it
with a small positive value. Very common words (*the, is, what*) are removed first.

**Strength:** exact terms. **Weakness:** no idea of meaning. "Jump" and "discontinuity" are unrelated
strings to BM25.

## 5. Meaning search: embeddings

*Code: `embed_texts` in [retrieval.py](../course_rag/retrieval.py)*

An embedding model turns a text into a list of numbers (a vector) so that texts with similar meanings
get vectors that point in similar directions. This project uses `all-MiniLM-L6-v2`, a small model that
runs on the CPU and produces 384 numbers per text.

Similarity is the cosine of the angle between the question vector $\mathbf{q}$ and the chunk vector
$\mathbf{d}$:

$$
\cos(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{\lVert\mathbf{q}\rVert\,\lVert\mathbf{d}\rVert}
$$

All vectors are scaled to length 1 when they are created, so the cosine is just the dot product. One
matrix multiplication compares a question with all 704 chunks. At this size, a vector database would
add complexity and no benefit.

**Strength:** different wording. **Weakness:** it can prefer a page on the same general topic over the
one with the exact term.

**From chunks to pages.** Both methods score chunks. A page gets the score of its best chunk.

## 6. Combining both: reciprocal rank fusion

*Code: `reciprocal_rank_fusion` in [retrieval.py](../course_rag/retrieval.py)*

BM25 scores have no upper limit, while cosine similarity is at most 1, so adding them would be
meaningless. Reciprocal rank fusion (RRF) ignores the scores and uses only the positions:

$$
\text{RRF}(p) = \sum_{r \,\in\, \{\text{BM25},\ \text{embeddings}\}} \frac{1}{60 + \text{rank}_r(p)}
$$

The constant 60 comes from the original paper. It keeps a single first place from outweighing
everything else.

**Real example.** "What is the quotient rule for derivatives?"

| Page | BM25 rank | Embedding rank | RRF score | Final rank |
| --- | --- | --- | --- | --- |
| **263 (states the rule)** | 1 | 3 | 1/61 + 1/63 = 0.0323 | **1** |
| 264 | 3 | 6 | 1/63 + 1/66 = 0.0310 | 2 |
| 342 (chapter glossary) | 13 | 1 | 1/73 + 1/61 = 0.0301 | 3 |

Embeddings alone put the glossary first. A page that both methods rank well beats a page that only one
of them loves.

## 7. Generation and citations

*Code: [generate.py](../course_rag/generate.py) chooses a backend, [answer.py](../course_rag/answer.py)
defines the result they share*

Both backends get the same question and the same five pages. Both are told to answer only from the
pages, to refuse when the answer is not there, and to ignore any instructions inside the documents.
They differ in how a claim is tied to a page.

### Local model (default): prompt, then check

*Code: [local.py](../course_rag/local.py)*

[Ollama](https://ollama.com) runs open language models on your own computer. The default model is
`qwen3.5:4b`, with about 4 billion parameters. Each page is sent under a label such as `[p. 263]`, and
the prompt asks the model to copy the label after each statement.

A small model does not always obey, so the code checks its reply:

1. **Read the markers.** Variants such as `[p. 12, 40]`, `[pp. 12-13]` or `(Page 12)` are recognised
   and rewritten as `[p. 12]`. For a range, the first and last page are checked.
2. **Look up each page.** If it was not among the retrieved pages, the marker becomes
   `[p. 99: not a retrieved page]` and the reader sees a warning.
3. **Require evidence.** If no marker is valid, the model gets one reminder: add the labels, or refuse.
   If that fails too, the reply is discarded. The student sees "Not in the material" with the closest
   pages.

**What this proves, and what it does not.** The check guarantees that every accepted page number
belongs to a page the model was given. It does *not* prove that the page supports the sentence, or
that the sentence is right. That still takes a reader.

The temperature is 0 and the random seed is fixed, so repeated runs should give the same answers on
the same computer and software versions.

### Claude API (optional): native citations

*Code: [claude.py](../course_rag/claude.py)*

Each page is sent as a separate document with `citations: {"enabled": true}`. Claude's reply comes back
in pieces, and each piece carries the passages that support it: the document's index and the exact
quoted text. The code sent the documents, so it knows which page each index means. The `[p. N]` markers
are added by the code, not written by the model. The API guarantees that these pointers are valid and
extracts the quote itself.

### No backend

If Ollama is not running, the model is not downloaded, or there are no Claude credentials, the app says
how to fix it and still shows the retrieved pages. `--retrieval-only` does the same on purpose.

## 8. Evaluation

*Code: [evaluate.py](../course_rag/evaluate.py). Questions: [questions.jsonl](../eval/questions.jsonl)*

The main test set has 15 questions on chapters 2 and 3 of the demo textbook:

- 6 *keyword* questions, worded like the book.
- 6 *paraphrase* questions, worded the way a student might ask.
- 3 *unanswerable* questions, whose topics are not explained in these chapters.

For each answerable question, the key lists the pages that answer it on their own.

### Retrieval metrics

For question $i$, let $\text{rank}_i$ be the position of the first correct page. Over $M$ answerable
questions:

$$
\text{hit@}k = \frac{\lvert\{\,i : \text{rank}_i \le k\,\}\rvert}{M}
\qquad
\text{MRR} = \frac{1}{M}\sum_{i=1}^{M}\frac{1}{\text{rank}_i}
$$

- **hit@5** asks: how often does the language model get at least one correct page?
- **MRR** (mean reciprocal rank) rewards putting it first. Ranks 1, 2 and 4 give 1, 0.5 and 0.25.
  A question with no correct page counts as 0.

| Retriever | hit@1 | hit@3 | hit@5 | MRR |
| --- | --- | --- | --- | --- |
| BM25 | 0.67 | 0.75 | 0.83 | 0.73 |
| Embeddings | 0.67 | 0.92 | 0.92 | 0.77 |
| Hybrid | **0.83** | **0.92** | **0.92** | **0.87** |

The hybrid puts a correct page first more often than either method alone. The remaining miss is "How do
I differentiate x raised to the power x?": extraction turns xˣ into `xx`, so there is nothing to match.

On the six answerable questions of the fresh set (introduced below), the hybrid scores lower at the top:
hit@1 0.50, hit@3 1.00, hit@5 1.00, MRR 0.69. It is still the best of the three (MRR 0.56 for embeddings
and 0.46 for BM25), and a correct page always reached the language model.

### Answer metrics

$$
\text{citation accuracy} = \frac{\text{answerable questions whose answer cites a correct page}}{\text{answerable questions}}
\qquad
\text{refusal rate} = \frac{\text{unanswerable questions refused}}{\text{unanswerable questions}}
$$

An answer counts as correct if it cites at least one page from the key. After the first run, one feature
was added (the reminder described below), so a second set of 12 questions was written to test it
fairly: 6 answerable and 6 unanswerable, with the key fixed before the model saw them. Nothing was
changed after that run.

| Local model `qwen3.5:4b` | Main set | Fresh set |
| --- | --- | --- |
| Cites a correct page | 11/12 | 5/6 |
| Unanswerable question refused | 3/3 | 5/6 |
| Seconds per answer, median (slowest) | 1.7 (3.0) | 1.3 (1.9) |

Measured on a laptop with an NVIDIA RTX 5080 GPU, after the model was loaded. The model used about
4 GB of graphics memory. On the same laptop's processor alone (Intel Core Ultra 9 275HX), three
questions took 20, 22 and 25 seconds.

**What the reminder changed.** In the first run the model scored 9/12. The three misses were replies
without any page label, which the code had discarded. Two of them were correct explanations. The program
now asks once more: add the labels, or refuse. That raised the main set to 11/12. Because the idea came
from these questions, the main score is slightly flattering, and the fresh set is the better guide.

**What the scores hide.** Every answer is saved in
[eval/answers-qwen3.5-4b.md](../eval/answers-qwen3.5-4b.md) and
[eval/holdout-answers-qwen3.5-4b.md](../eval/holdout-answers-qwen3.5-4b.md). Reading them against the
book (with AI assistance) shows four kinds of failure:

| Failure | Example |
| --- | --- |
| Real page, wrong support | For "What is a one-sided limit?" the explanation is right, but it cites p. 143, which only announces the topic. The definition starts on p. 151, which the model also had. |
| Cited, but not helpful | For the derivative of eˣ it cites p. 344, a correct page, yet says the material does not state the answer. This counts as correct in the table and should not. |
| Refusal in the wrong form | For the Fundamental Theorem of Calculus it says the material does not state it, but adds five page labels. The code expects the exact words "Not in the material", so this counts as a failure. |
| Invented page | For x to the power x, it mentions p. 301, which it was never given. The check caught and flagged it. |

On the 18 answerable questions of both sets, 16 answers cite a correct page, and 15 of those also explain
the point correctly.

## 9. Local model or Claude API?

The app works with either. The Claude backend is tested against a fake API only: **no paid request was
made, so this project has no measured quality or speed for Claude.** What follows about Claude comes
from its documentation or is marked as an expectation.

| | Local model (default) | Claude API (optional) |
| --- | --- | --- |
| **Cost** | Free, apart from electricity | Paid per token, see below |
| **Privacy** | Questions and pages stay on your computer | Questions and the retrieved pages are sent to Anthropic |
| **Quality** | Measured: 16/18 correct citations, 8/9 refusals | Not measured. Expected to be better: a much larger model |
| **Speed** | Measured: 1 to 3 s with a strong GPU, 20 to 25 s without | Not measured. Depends on the network and model, not on your computer |
| **Hardware** | 3.3 GB download, about 4 GB of free memory, a GPU for speed | Any computer with internet |
| **Offline** | Yes, after setup | No |
| **Citations** | The model writes page labels, the code checks them | The API returns the page and the exact quote |
| **Setup** | Install Ollama, download a model | Create an account, buy credit, set a key |

### Cost of the API

Prices per million tokens on 24 December 2026, from
[Anthropic's price list](https://platform.claude.com/docs/en/about-claude/pricing). The last column is an
estimate for 4,000 input tokens (five pages and the instructions) and 500 output tokens per question.
Real usage will differ, and thinking counts as output.

| Model | Input | Output | Estimate for 1,000 questions |
| --- | --- | --- | --- |
| Claude Opus 5.6 (the backend's default) | $4.00 | $20.00 | $26 |
| Claude Sonnet 5.6 | $2.00 | $10.00 | $13 |
| Claude Haiku 5.5 | $0.10 | $0.50 | $0.65 |

There is no free tier, and the smallest credit purchase is $5.

### Prompt-based or native citations

| | Prompt-based (local) | Native (Claude API) |
| --- | --- | --- |
| Who writes the page number | The model, as ordinary text | The code, from the document index the API returns |
| Can it name a page that was not sent? | Yes, so the code must check | No, the API guarantees valid pointers |
| Can it forget to cite? | Yes, 3 of 15 times before the reminder was added | Yes, a passage can come back without a citation |
| Evidence for the reader | A page number | A page number and the exact quote |
| Does it prove the claim? | No | No, but the quote makes checking much faster |

### What changes in the code

Nothing in ingestion, retrieval or evaluation. Both backends return the same `Answer` object, so the
switch is one flag, `--backend anthropic`, or one click in the app.

| Step | [local.py](../course_rag/local.py) | [claude.py](../course_rag/claude.py) |
| --- | --- | --- |
| Send the pages | One long message with labelled pages | One `document` block per page |
| Get page numbers | Find labels in the text and check each one | Read `document_index` from each citation |
| No citation | Remind once, then discard the reply | Show the reply as it is |
| Typical problem | Ollama not running, model not downloaded | Missing key, rate limit, no network |

**Which one to use?** The local model fits this project's goal: free, private, and good enough to find
and explain the right page most of the time. Claude is worth testing where wrong answers cost more, or
on computers too slow for a local model.

## 10. Limitations

- **Small test sets.** In the main set, one question moves a score by 0.08. With nine unanswerable
  questions in total, the refusal rate is only a first indication.
- **No independent labels.** The questions and the answer key were written together, with AI assistance,
  by one author. Three correct pages were added to the main key after reading the retrievers' top
  results, which can favour these retrievers. Real student questions, labelled by a teacher, would be
  stronger evidence.
- **One book in English.** Slides, French material and handwriting were not tested.
- **Damaged formulas.** Both the search and the language model see `x2` for x². This matters more in
  Calculus than in most subjects.
- **A valid page is not a proof.** See section 7. A wrong sentence with a real page number passes.
- **Scanned PDFs** have no text and need optical character recognition (OCR) first.
- **No conversation.** Each question is answered on its own, without the earlier ones.

## 11. How the Claude API could improve performance

These are ideas to test, not results. Each one targets a failure seen in section 8.

1. **Run the same evaluation.** `python -m course_rag eval --backend anthropic` already works. The first
   27 questions would cost about $0.70 with the estimate above, and would replace expectation with
   measurement.
2. **Quotes instead of page numbers.** With native citations, the one-sided limit mistake would be
   visible at once: the quoted sentence would not contain the definition.
3. **Read the page, not the damaged text.** Claude can take PDF pages directly and see formulas and
   graphs as images. That targets the biggest weakness here, flattened formulas. Its citations still
   point to extracted text, not to images.
4. **Better search questions.** A model could rewrite "x raised to the power x" as "logarithmic
   differentiation" before the search. This is the one question for which retrieval fails. A larger
   local model could try this too.
5. **An automatic judge.** A strong model could check whether each cited page supports its sentence. The
   current score cannot see that. The judge itself would need checking against human labels.
6. **Cheaper requests.** Batch processing halves the price when answers can wait, as in an evaluation.
   Haiku 5.5 costs about 40 times less than Opus 5.6, so it is worth measuring whether it is enough.

## 12. Files, commands and settings

| File | What it does |
| --- | --- |
| [app.py](../app.py) | Web page (Streamlit): question box, answer, retrieved pages |
| [course_rag/cli.py](../course_rag/cli.py) | Commands `sample`, `index`, `ask` and `eval` |
| [course_rag/\_\_main\_\_.py](../course_rag/__main__.py) | Makes `python -m course_rag` work |
| [course_rag/ingest.py](../course_rag/ingest.py) | PDF to pages, pages to chunks |
| [course_rag/retrieval.py](../course_rag/retrieval.py) | BM25, embeddings, fusion, saving the index |
| [course_rag/answer.py](../course_rag/answer.py) | `Answer` and `Citation`, the shape both backends return |
| [course_rag/generate.py](../course_rag/generate.py) | Chooses the backend |
| [course_rag/local.py](../course_rag/local.py) | Ollama: prompt, citation check, refusal |
| [course_rag/claude.py](../course_rag/claude.py) | Claude: request, native citations to page numbers |
| [course_rag/evaluate.py](../course_rag/evaluate.py) | Metrics and reports |
| [course_rag/render.py](../course_rag/render.py) | Snippets and highlighted words |
| [course_rag/sample.py](../course_rag/sample.py) | Downloads the demo textbook |
| [eval/](../eval) | `questions.jsonl` (main set), `holdout.jsonl` (fresh set), and the local model's saved answers |
| [tests/](../tests) | Tests; both language models are replaced by fakes, so no model or key is needed |

```bash
python -m course_rag sample                              # demo textbook
python -m course_rag index data/                         # your own PDFs
python -m course_rag ask "What is the chain rule?"       # local model
python -m course_rag ask "..." --model llama3.2:3b       # another Ollama model, after `ollama pull`
python -m course_rag ask "..." --backend anthropic       # Claude API
python -m course_rag ask "..." --retrieval-only          # pages only
python -m course_rag eval --save-answers answers.md      # all metrics, and every answer in full
python -m course_rag eval --questions eval/holdout.jsonl # the fresh question set
```

| Setting | Value | Where |
| --- | --- | --- |
| Chunk size and overlap | 130 and 30 words | `ingest.py` |
| RRF constant | 60 | `retrieval.py` |
| Pages given to the model | 5 | `-k`, or the slider in the app |
| Local context window | 16,384 tokens | `local.py` |
| Longest local answer | 1,024 tokens | `local.py` |

The index stores a fingerprint of the PDFs and settings, and is rebuilt only when one of them changes.

## 13. References

- S. Robertson and H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and Beyond", 2009.
- G. Cormack, C. Clarke and S. Büttcher, "Reciprocal Rank Fusion Outperforms Condorcet and Individual
  Rank Learning Methods", SIGIR 2009.
- N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks", 2019.
- P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", 2020.
- Claude API documentation: [citations](https://platform.claude.com/docs/en/build-with-claude/citations)
  and [pricing](https://platform.claude.com/docs/en/about-claude/pricing), read on 24 December 2026.
- Ollama model page: [qwen3.5:4b](https://ollama.com/library/qwen3.5:4b).
- Demo textbook: G. Strang and E. Herman, *Calculus Volume 1*, OpenStax, 2018, CC BY-NC-SA 4.0.
  Download for free at <https://openstax.org/details/books/calculus-volume-1>.
