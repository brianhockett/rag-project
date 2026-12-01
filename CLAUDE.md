# DS4221 Movie RAG

## The project

This is our final project for DS4221 Advanced Databases (UVA, Fall 2026), worth 30% of the grade. The team is Brian Hockett, Vinith Jayamani and Aidan Mayhue. The spec is at https://researcher111.github.io/AdvanceDatabase/project.html.

The system answers questions about movie plots, such as "In Jaws, how do they kill the shark?", and cites the movies its answer came from.

- **Corpus:** the CMU Movie Summary Corpus: 42,306 Wikipedia plot summaries plus Freebase metadata. We load 42,204 of them.
- **Starting point:** Lab 9 (microvector: exact and IVF vector search) and Lab 10 (micro_rag: chunk → embed → retrieve → prompt → answer) from https://github.com/researcher111/AdvanceDatabase.
- **Storage:** a local DuckDB file, `data/movies.duckdb`, with the four tables the spec asks for. No hosted database.
- **Retrieval:**
  - EmbeddingGemma 2 (`google/embeddinggemma-2`, 768 dimensions) vectors in a FAISS IVF index, which the system uses, and an exact Flat index as the baseline;
  - BM25 keyword search (`rank_bm25`, approved by the professor), fused with vector search by reciprocal rank fusion. This hybrid search is our one stretch goal.
- **Generation:** any OpenAI-compatible endpoint, set in `.env`. We use NVIDIA's free API (`nvidia/nemotron-3.5-lightning-30b-a3b`). The spec says the course endpoint or a local model, with nothing paid, so this still needs the professor's OK.
- **Evaluation:**
  - recall@5 and MRR over each question's top 5 chunks, counted per movie, on our 25 questions and the partner team's 10, reported separately;
  - human grades for every answer (accuracy and compliance);
  - a failure analysis.

`README.md` is the public guide: setup, the run order, what reproduces exactly, the schema, and a map of where each spec requirement is met. This file is the team's working brief. Keep the two consistent.

**Grading:**

| Part | Weight |
|---|---|
| End-to-end system | 25% |
| Retrieval layer | 25% |
| Evaluation | 25% |
| Report and presentation | 15% |
| Milestones | 10% |

**Deadlines (2026):**

| Date | Deadline | State |
|---|---|---|
| Thu Oct 29 | Proposal | Submitted (`docs/proposal.pdf`) |
| Thu Nov 12 | Retrieval milestone | Past. The repo has no record of the 5 example queries shown. |
| Thu Nov 19 | Question swap with the partner team | Their 10 questions are in the set and measured. Which 10 of ours we sent isn't recorded; the report should say. |
| Mon Nov 23 | Team target for hybrid search | Done |
| Thu Dec 3 | Workshop | Ready: everything runs and the numbers exist |
| Mon Dec 7, 11:59 pm | Final report, 6–8 pages, plus the repo | Not started |
| Tue Dec 8 | Presentation: 8 minutes, live demo, questions | Not started |

## Status (Tue Dec 1)

All the code is done; the rebuild and its results were committed in `6a61450` ("Completed code and rerun"). On Dec 1 Brian deleted every generated file and rebuilt from scratch, following the README. The rebuild reproduced the Nov 26 retrieval results exactly. The results and figures from that run are committed. Grading of `data/answers.csv` started Dec 1 in Google Sheets, with draft scores for a1–a9. What's left is grading, the report and the presentation (see [Work left](#work-left)).

| File | What it does | State |
|---|---|---|
| `unzip.py` | Extracts `plot_summaries.txt`, `movie.metadata.tsv` and `README.txt` from the committed `data/MovieSummaries.tar.gz` | Done |
| `ingest.py` | Cleans the text, creates the four tables, loads 42,204 movies into `documents` (102 dropped: 99 with no metadata, 3 empty after cleaning) and reloads `eval_questions` from `data/eval_questions.jsonl` on every run | Done |
| `build_index.py` | Chunks, embeds, fills `chunks` and `embeddings`, builds the FAISS and BM25 indexes, and appends its timings to `data/build_times.json` | Done. Dec 1 build: 90,207 chunks in 31.5 min |
| `movie_rag.py` | Shared code, in the role of Lab 10's `micro_rag.py`: the embedding model, `tokenize()`, `Retriever` (vector, keyword and hybrid search), `build_prompt()`, `chat()`, `parse_reply()` and `answer()` | Done; the prompt is frozen |
| `ask.py` | Command line: a question in, the 5 retrieved chunks, the cited movies and the answer out. With no question it keeps asking, for the demo. | Done |
| `app.py` | Streamlit page for the demo (`streamlit run app.py`): the same answer plus the work behind it, with a sidebar to switch search method (hybrid, vector, keyword) and index (IVF, Flat) | Done |
| `measure_retrieval.py` | Recall@5 and MRR for five runs: vector-Flat, vector-IVF, BM25, hybrid-Flat, hybrid-IVF | Done; run Dec 1 |
| `measure_speed.py` | The `nprobe` sweep (FAISS only) and the queries per second of each run's whole search | Done; run Dec 1 |
| `measure_answers.py` | Runs the real system (hybrid, IVF, top 5) on every question and writes the grading sheet; won't overwrite it | Done; run Dec 1 |
| `evaluation.ipynb` | Draws the report's figures from the result files into `plots/` (PNG at 300 dpi, and PDF). Runs no searches. | Done; run Dec 1. Re-run after grading for the answer-quality figure. |
| `data/eval_questions.jsonl` | 35 questions (see [Evaluation questions](#evaluation-questions)) | Done |

### Results from the Dec 1 run (committed)

These are the numbers the report's tables come from. Retrieval matched the Nov 26 run exactly; timings vary by about 10% between runs.

**Retrieval** (`data/retrieval_results.csv`; "found" = a correct movie among the 5 chunks' movies):

| Run | Ours (25): found, recall@5, MRR | Partner (10): found, recall@5, MRR |
|---|---|---|
| vector-Flat | 19, 0.760, 0.644 | 9, 0.850, 0.900 |
| vector-IVF | 18, 0.720, 0.638 | 8, 0.750, 0.800 |
| BM25 | 19, 0.760, 0.623 | 8, 0.717, 0.725 |
| hybrid-Flat | 20, 0.800, 0.664 | 9, 0.792, 0.900 |
| hybrid-IVF (the system) | 18, 0.720, 0.638 | 8, 0.692, 0.800 |

Missed by every run: a1, a8, b5 and p1. Over all 35 questions, vector-IVF and hybrid-IVF each find 26.

**IVF tradeoff** (`data/nprobe_sweep.csv`, FAISS alone, one question at a time): Flat takes 10.2 ms. IVF with 1,201 lists finds this share of the exact top 5 at each `nprobe`:

| `nprobe` | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| Share of the exact top 5 | 0.646 | 0.720 | 0.800 | 0.886 | 0.931 |
| Time | 0.35 ms | 0.65 ms | 1.08 ms | 2.35 ms | 4.18 ms |

At `nprobe` 64, IVF is 4.3× faster than Flat.

**Whole searches** (`data/query_speed.csv`, including embedding the question and the DuckDB lookup):

| Run | vector-Flat | vector-IVF | BM25 | hybrid-Flat | hybrid-IVF |
|---|---|---|---|---|---|
| Time | 115.5 ms | 65.9 ms | 221.0 ms | 336.7 ms | 304.8 ms |
| Queries per second | 8.7 | 15.2 | 4.5 | 3.0 | 3.3 |

**Build** (`data/build_times.json`): 31.5 min on an RTX 4070 Laptop GPU (8 GB) with 20 CPU threads.

| Step | Time |
|---|---|
| Loading the model | 7.5 s |
| Chunking | 97 s |
| Embedding | 29.2 min (51.5 chunks/s) |
| IVF training | 11.5 s |
| Adding to IVF | 1.7 s |
| Flat | 2.1 s |
| BM25 | 11.6 s |

The Nov 15 build took 28.6 min at 57.3 chunks/s.

**Answers** (`data/answers.csv`):
- Retrieval found a correct movie for 26 of 35 questions, and 26 answers cite a correct movie.
- Compared with Nov 26, the retrieval is identical, and 16 answers are worded differently. Hosted LLM output isn't reproducible, and the prompt also changed by one word.

### Practical notes

- **Startup:** a one-question `ask.py` run took 30 s on Dec 1, 12.6 s of it loading the model and indexes and most of the rest imports. The keep-asking mode pays that once, so use it for the demo.
- **Database lock:** while one process has `movies.duckdb` open for writing, no other process can open it, even read-only. Close the DuckDB CLI or start it with `duckdb -readonly`.
- **Old databases:** a database from before Nov 15 has a `config` column in `chunks`; `build_index.py` stops with a message instead of using it.

## Evaluation questions

`data/eval_questions.jsonl` holds 35 questions, each written by someone who read the summary behind it (the spec requires human-written questions). `ingest.py` checks every `relevant_doc_ids` entry against `documents`.

- **Ours (25), written Nov 15:** Aidan wrote `a1`–`a9`, Brian `b1`–`b9` and Vinith `v1`–`v7`.
- **The partner team's (10), added Nov 26:** Mason wrote `p1`–`p5` and Ian `p6`–`p10`. Questions whose `q_id` starts with `p` are reported separately.

The kinds of question we actually have:

| Kind | Ours | Partner | Example |
|---|---|---|---|
| A question about the plot of a known movie: a detail, an explanation or a summary | 17: a2, a5, a6, a8, a9, b1–b4, b6, b7, b9, v1, v2, v5–v7 | 7: p2–p4, p6, p8–p10 | "Why does Snape kill Dumbledore?" |
| Naming the movie from a description of its plot | 8: a1, a3, a4, a7, b5, b8, v3, v4 | 2: p1, p7 | "What movie involves a string of murders themed after the seven deadly sins?" |
| A question about metadata | none | 1: p5 (order the Godfather films by runtime) | |

Cases worth knowing within those kinds:
- **The character is named but the movie isn't:** a8, b2, b4, b6 and b7 (for example "How did Anakin Skywalker turn into Darth Vader?").
- **The answer isn't in the corpus**, though the movie is: a2 (the Matrix summary never mentions a cat), p4 (the Scarface summary never names Al Pacino) and p5 (`ingest.py` doesn't keep runtimes). See [Settled decisions](#settled-decisions).
- **More than one correct movie:** a1 (2), b6 (2), p2 (4) and p5 (3). a7 has a second valid answer in the corpus, The Devil's Nightmare, that isn't in its label.
- **No questions ask us to list movies on a topic**, even though the proposal promised that kind (see below).

## The proposal and what changed

`docs/proposal.pdf` is the original plan, not the spec. The project has moved away from it in places, and the report should explain each difference. If new work would drop something else the proposal promised, say so before making the change.

| The proposal said | What we have | For the report |
|---|---|---|
| Three kinds of question: plot details, naming a movie, and listing movies on a topic ("What are some movies about time travel?") | The first two kinds, plus three "answer not in the corpus" questions. No listing questions. | Say listing was dropped and why, unless questions are added before the final numbers (which means re-running the measure scripts and the notebook) |
| Compare chunk sizes | One chunking: at most 256 tokens, overlapping by 32 (decided Nov 15) | Why 256, and why the comparison was dropped |
| Compare brute-force and approximate search | Flat vs IVF, plus vector vs BM25 vs hybrid | As planned, with one more comparison |
| recall@k and MRR | recall@5 and MRR, one k (5, the chunks the LLM gets) | — |
| An LLM judge with spot checks | People grade every answer for accuracy and compliance | The spec allows "a graded rubric"; plan a second grader's spot check |
| Metadata including runtime | Runtime isn't ingested | Explains why p5 can't be answered |
| FAISS `IndexIVFFlat` and EmbeddingGemma 2 | As proposed | — |
| The four tables with keys, `embeddings` keyed by `chunk_id` | As proposed, plus columns (`release_date`, `genres`, `languages`, `summary`, `version`). `ingest.py` is the current schema. | The spec's key is `(chunk_id, model)`; say why ours differs |
| (Not in the proposal) | Hybrid search with BM25 and RRF, the Streamlit demo page, and the NVIDIA endpoint | The hybrid search is the stretch goal; the endpoint needs the professor's OK |

## How the code works

### How the files connect

```
data/MovieSummaries.tar.gz            (committed to git)
        │  unzip.py
        ▼
data/MovieSummaries/plot_summaries.txt, movie.metadata.tsv
        │  ingest.py  ◄── data/eval_questions.jsonl
        ▼
data/movies.duckdb   documents · chunks · embeddings · eval_questions
        │  build_index.py   chunk → embed → fill chunks + embeddings → build indexes
        ▼
data/flat.faiss, ivf.faiss, bm25.pkl, chunk_ids.json   (+ build_times.json)
        │  movie_rag.py     Retriever, build_prompt(), chat(), answer()
        ▼
ask.py, app.py     question in → 5 chunks → answer citing [doc_id]
measure_*.py       → data/*.csv  → evaluation.ipynb → plots/
```

Every script after `ingest.py` reads from `movies.duckdb`, never from the raw files. Retrieval returns chunk IDs, and joining `chunks` to `documents` gives each hit the `doc_id` and title the answer cites. `build_index.py` (for chunks) and `movie_rag.py` (for questions) share one `tokenize()` and one way of loading the embedding model.

### Retrieval

- **Chunking** (our own code): one chunking for the whole corpus, based on Lab 9's `chunk_text()`.
  - Windows hold at most 256 of the embedding model's tokens, with 32 tokens of overlap.
  - Decoding a window and encoding it again can add a token or two where the window cuts a word, so a window that comes to more than 256 tokens is shortened until it fits.
  - `chunk_id` is `doc_id:version:tok256:ordinal`, such as `74830:v1:tok256:3`. The spec asks for the chunking setting in every `chunk_id`, so `tok256` (`CHUNKING` in `build_index.py`) stays, and must change if the window or overlap changes.
- **Embedding:** `google/embeddinggemma-2` through `sentence-transformers`, loaded the way Lab 9's `embedding_demo.py` does it.
  - Each chunk is embedded as `title: <title> | text: <chunk text>`, because summaries rarely name their own movie. Questions use the model's `SearchQuery` prompt.
  - On an NVIDIA GPU the model runs in bfloat16, 2–3× faster than float32, with vectors that match float32's to a mean cosine of 0.9999. Elsewhere it runs in float32.
  - Vectors are scaled to unit length in float32, so inner product equals cosine. They're stored in `embeddings.vector`, so the indexes can be rebuilt without re-embedding.
  - `build_index.py` embeds the longest chunks first, in GPU batches of 64 (`EMBED_BATCH`), and saves every 2,048 chunks, so a re-run after a crash resumes.
- **Vector index:** FAISS `IndexIVFFlat` with inner product is what the system uses; `IndexFlatIP` is the exact baseline the spec requires. `nlist` is about 4√N, capped so each list gets at least 39 training vectors: 1,201 lists for 90,207 chunks. `NPROBE` is 64 (see [Settled decisions](#settled-decisions)).
- **Index files**, all in `data/`, with their paths in `movie_rag.py`:
  - `flat.faiss` and `ivf.faiss`;
  - `chunk_ids.json`: the `chunk_id` of each FAISS id and BM25 row, in `chunk_id` order;
  - `bm25.pkl`.

  `Retriever` checks on load that these match the `chunks` table, and stops with a message if they don't.
- **Keyword search:** `rank_bm25`'s `BM25Okapi` over each chunk's title, text and genres. The title is included so "In Jaws, …" can match "Jaws". The tokenizer lowercases, strips accents, splits on `[a-z0-9]+`, drops stopwords (Lab 10's list plus question words such as "movie" and "film") and Snowball-stems, with a cache on the stemmer. `rank_bm25` scores every chunk in Python, which is why BM25 takes about 220 ms per question. It's the stretch goal, not the index the system relies on.
- **Fusion:** reciprocal rank fusion of each search's top 50: score = Σ 1/(60 + rank). `Retriever.retrieve(question, k, mode)` takes `mode` = `"vector"`, `"keyword"` or `"hybrid"` (the default).

### Generation

- **The prompt** (frozen; `build_prompt()`) follows Lab 10's shape:
  1. The instruction: `Answer using ONLY the sources below. Do not answer based on information not included in the sources. If the sources do not include the information needed to answer the question, explain what information is missing.`
  2. One `[doc_id] Title (year): text` source per movie, holding its retrieved chunks in plot order, joined by ` ... `. The year tells remakes apart, such as the four Titanics.
  3. The question.
  4. The reply format: a `Cited: [doc_id], [doc_id]` line, then `Answer: your answer`.
- **The request** (`chat()`) is Lab 10's: one user message posted to `LLM_BASE_URL/chat/completions` with the standard library. We add:
  - `temperature` 0;
  - `max_tokens` 1,024 (`MAX_TOKENS`), so a model stuck repeating itself stops after about 5 s, and a cut-off reply ends with `[reply cut off at 1,024 tokens]`;
  - `chat_template_kwargs.enable_thinking` false, which turns off Nemotron's reasoning trace.
- **Settings:** the three `LLM_*` values come from `.env` through `python-dotenv`, and a value set in the shell wins. Any failure raises `RuntimeError` with a one-line reason.
- **The output:** `answer()` splits the reply with `parse_reply()` and returns three sections:
  - `5 Chunks Retrieved:`;
  - `Document(s) Cited for Answer:`, which flags any `doc_id` that wasn't retrieved;
  - `Answer:`.

  Without `LLM_BASE_URL`, or when the request fails, it prints the prompt instead, so the demo keeps going.
- **No frameworks:** the spec allows LangChain or LlamaIndex in this step only. The labs use neither, and neither do we.

### Evaluation code

- **Metrics** count movies, with one k everywhere: `TOP_K` = 5, the number of chunks the LLM gets. Each run's 5 chunks are reduced to their movies in rank order, and recall@5 and MRR are computed against `relevant_doc_ids`. The `nprobe` sweep's share of the exact top 5 uses the same k.
- **`measure_speed.py`** times FAISS alone for the sweep, and whole searches, as `ask.py` runs them, for queries per second.
- **`measure_answers.py`** writes `data/answers.csv` with:
  - `q_id`, `question`, `correct_movies`, `retrieved_movies`, `recall_at_5`, `reciprocal_rank`, `cited_movies` and `answer`;
  - four columns the graders fill in:
    - `accuracy_score`, 1–10: how correct and complete the answer is;
    - `compliance_score`, 1–10: how well the answer follows the prompt, using only the sources, citing them, and saying what's missing;
    - `total_score`, 2–20: their sum. Brian enters it in Google Sheets while grading; the notebook reads it as entered and doesn't compute it.
    - `explanation`.
- **`evaluation.ipynb`** writes these figures to `plots/`, each as PNG and PDF:
  - `retrieval_quality`, `flat_vs_ivf`, `ann_vs_bm25_vs_hybrid` and `retrieval_by_question`;
  - `nprobe_tradeoff`, `query_speed` and `build_time`;
  - after grading, `answer_quality`: accuracy and compliance, split by whether retrieval found a correct movie.

### How we follow the labs

The pipeline keeps Lab 10's stages and function boundaries. The differences are where the data lives, the embedding model and the index library, plus the pieces a 42k-document corpus and the evaluation needed.

| Stage | Labs | Ours |
|---|---|---|
| Corpus | `corpus.py`: Python lists | `unzip.py` + `ingest.py` → DuckDB tables with keys |
| Chunk | `chunk_corpus()`: groups of ~60 words | Windows of at most 256 model tokens, 32 overlapping, with stable IDs |
| Embed | Hashed word counts, 2,048 dimensions | EmbeddingGemma 2, 768 dimensions, stored in `embeddings` |
| Index | microvector `BruteForceIndex` / `IVFIndex`, rebuilt in memory on every run | FAISS `IndexFlatIP` / `IndexIVFFlat` (`n_clusters` → `nlist`, `probe` → `nprobe`), built once by `build_index.py` and saved to disk |
| Retrieve | `Retriever.retrieve()` | The same class and return shape, plus BM25 and RRF |
| Prompt and answer | `build_prompt()`, `answer()` | The same functions, with one source per movie and a `Cited:` reply format |
| Command line and metrics | `ask.py`, `measure_rag.py` | `ask.py`, `measure_*.py` |
| New | — | `build_index.py` (the lab embeds every chunk on each start, which doesn't scale to 42k summaries and a neural model), `evaluation.ipynb` and `app.py` |

## What we tried

For the report's "design decisions and what was tried":

- **Nov 9:** the first full pipeline, adapted from Lab 10.
- **Nov 15:**
  - Dropped the chunk-size comparison and settled on one chunking, with a hard 256-token cap.
  - Raised `nprobe` from 8 to 64; vector-IVF went from 16 to 18 of our questions found.
- **Nov 19:**
  - Generation started working against NVIDIA's API.
  - A prompt line asking the model to say when it wasn't confident was added; it was dropped Nov 26.
  - A version with six numbered grounding and citation rules was tried and reverted, because the team found its answers worse.
- **Along the way (date not recorded):** the model was switched to bfloat16 on NVIDIA GPUs, which is 2–3× faster than float32 and gives vectors with a mean cosine of 0.9999 to float32's.
- **Nov 26:**
  - Lab 10's `Cite as [doc_id]` became the `Cited:` reply line: the model had cited nothing in 5 of 5 test answers, and cited in 4 of 4 with the line.
  - Sources became one per movie instead of one per chunk. When all 5 chunks came from Scarface, the model had repeated `[267848]` until the request timed out.
  - `MAX_TOKENS` was added.
  - The partner team's questions were added, all three measure scripts were run, and the notebook was written.
- **Dec 1:**
  - The grading sheet changed: one 1–10 `score` became `accuracy_score`, `compliance_score` and `total_score`. On Nov 26, a2, p4 and p5 had been answered from the model's own knowledge, and one score couldn't separate "right" from "grounded". `cites_correct_movie` (which counted those three as correct) and `question_set` were dropped; the notebook tells the sets apart by `q_id`.
  - The prompt's "the questions" was fixed to "the question".
  - The results were committed.
  - The README was rewritten.
  - Everything was rebuilt from scratch, and retrieval reproduced exactly.

## Material for the report

From the per-question ranks (`data/retrieval_by_question.csv`) and the Dec 1 answers:

- **Missed by every run:** a1 (a vague description), a8 (Return of the Jedi retrieved instead of A New Hope), b5 (The Departed) and p1 (Finding Nemo).
- **Hybrid vs vector, both on IVF:** each finds 26 of 35, so neither is clearly better on this many questions.
  - Hybrid helps on questions with distinctive exact words: a2 (rank 5 → 1), b9 (2 → 1) and v3 (missed → 4).
  - It hurts some others: a6 (4 → missed), a7 (1 → 2) and a9 (1 → 5).
  - Character-only questions (b2, b4, b6, b7) were already rank 1 with vector search alone.
- **Fusion drops BM25-only hits:** BM25 found a3 (rank 4), a4 (rank 1) and v4 (rank 1), and hybrid-IVF lost all three. RRF rewards chunks both searches agree on: a chunk ranked 1st by BM25 alone scores 1/61 ≈ 0.016, below one ranked 10th in both (2/70 ≈ 0.029).
- **IVF vs Flat:** hybrid-Flat finds a6 and v4 (both at rank 5); hybrid-IVF doesn't.
- **Right movie, wrong chunk:** p6. The Groundhog Day summary names the song, but the retrieved chunks don't, so the model correctly says it isn't in the sources.
- **Answer not in the corpus:** a2 now says so correctly; p4 still answers "Al Pacino" from the model's own knowledge; p5 orders the films without runtimes and includes the wrong Godfather (2007).
- **Draft grading notes (a1–a9):**
  - a6 summarized The Legend of the Titanic, an animated film about mice, without saying the 1997 film wasn't among its sources;
  - a8 answered from Return of the Jedi without saying how the Death Star was destroyed;
  - a9 misread its source, saying Vader had the stolen plans (Leia did).

## Work left

| By | Work |
|---|---|
| Now | Ask the professor whether NVIDIA's free API is allowed. If it isn't, `answers.csv` has to be regenerated with another model before grading is worth finishing. |
| Now | Write down how to score accuracy for "answer not in the corpus" questions (a2, p4, p5) and for p6, then apply that rule to all of them |
| Thu Dec 3 | Finish grading all 35 answers in Google Sheets, with a second teammate re-grading about 10 as a spot check. Download over `data/answers.csv` with the column names unchanged, re-run the notebook, and commit. |
| Mon Dec 7 | The 6–8 page report and its PDF in `docs/`: architecture, design decisions and what was tried, result tables, an honest failure analysis, a contribution paragraph per member, the AI-assistance credit, the endpoint used, the proposal changes above, why the `embeddings` key differs, and which 10 questions went to the partner team |
| Tue Dec 8 | Slides in `docs/`, an 8-minute talk, and the live demo with `ask.py`'s keep-asking mode or `app.py`. Rehearse with questions outside the evaluation set, and have a fallback if the API or Wi-Fi fails: echo mode still shows retrieval. Every member should be able to explain every line (the spec's rule for using AI). |

## Settled decisions

Don't reopen these or flag them as problems:
- **The `embeddings` primary key is `chunk_id` alone.** Every embedding uses the same model, so `model` is recorded but isn't part of the key, as in our proposal. The spec's table shows `(chunk_id, model)`, so the report should say why we differ.
- **What git holds:**
  - `data/MovieSummaries.tar.gz` stays committed, so a fresh clone can reproduce everything without a download.
  - The extracted files, `movies.duckdb` and the index files stay gitignored: the scripts rebuild them, and the database and FAISS files are each over GitHub's 100 MB limit.
  - The measurement results are committed (changed Dec 1): `build_times.json`, the `measure_*.py` CSVs and `answers.csv`. They hold the numbers behind the report, the timings can't be reproduced on other hardware, and the notebook needs them on a fresh clone. Commit them from one machine's final run.
  - `.env` holds each person's LLM settings and key and is gitignored; `.env.example` is the committed template.
  - `.vscode/` is gitignored, because editor settings are personal.
  - `streamlit` isn't in `requirements.txt`; the README says to install it separately.
- **The layout is flat and lab-style:** the scripts sit in the repo root, with no packages and no Makefile. The README lists the scripts in run order. PDFs go in `docs/`. Figures go in `plots/`, written by `evaluation.ipynb`, and are committed.
- **BM25 uses `rank_bm25`**, which the professor approved. Don't hand-roll it.
- **One chunking, windows of at most 256 tokens** (decided Nov 15). The comparisons are Flat vs IVF and vector vs BM25 vs hybrid.
- **One k, no LLM judge** (decided Nov 15). Recall and MRR are reported at k = 5 only. Answer quality is graded by people (accuracy and compliance, each 1–10, their total, and an explanation), which the spec allows as "a graded rubric".
- **a2, p4 and p5 stay in the question set** (decided Dec 1). Their movie is right and known, but its summary doesn't hold the answer. The spec labels questions at the document level, so they count toward the 25 and retrieval scores them normally. The correct answer is to say the information is missing, so the report presents them as "answer not in the corpus" questions.
- **`NPROBE` stays 64** (decided Dec 1). Past 64, each extra millisecond buys much less recall:
  - Dec 1: 32 → 64 gained 8.6 points for 1.27 ms; 64 → 128 gains 4.5 points for 1.83 ms. That's 6.8 points per ms against 2.5.
  - Nov 26 times gave 7.2 against 1.6.
  - The relative growth in time is less clear-cut: +117% then +78% on Dec 1, against +84% then +107% on Nov 26. So argue from points per millisecond.
- **No per-step timing in `measure_speed.py`** (decided Dec 1). The spec asks for build time, queries per second and the speed-vs-recall tradeoff, and the FAISS-only sweep covers the tradeoff. In whole searches, vector-Flat is about 50 ms slower than vector-IVF, but FAISS alone accounts for only 7.9 ms of that. So the report compares Flat and IVF speed with the sweep's numbers, and uses `query_speed.csv` only for each run's queries per second.

## Formatting rules

`ingest.py` is the reference: every new Python script should look like it. Some of these rules break PEP 8 on purpose, so **never run black, ruff format, autopep8 or isort** on this repo. They would undo rules 1 and 2.

### 1. Imports go longest line first

Put all imports in one block under a `# Imports` comment.
- Sort them by the length of the whole line, longest first. Break ties alphabetically.
- Mix `from x import y` and `import x` lines together. Don't split them into standard-library, third-party and local groups.

```python
# Imports
from pathlib import Path
import pandas as pd
import duckdb
import html
import json
import csv
import re
```

### 2. Spaces around every `=`

Every `=` in Python code gets a space on both sides. That includes keyword arguments and default parameter values, not just assignments.

```python
def search(question, k = 10):
with open(EVAL_QUESTIONS, encoding = "utf-8") as f:
for row in csv.reader(f, delimiter = "\t", quoting = csv.QUOTE_NONE):
```

The rule doesn't apply inside strings, SQL or URLs (`?curid=74830`), or to version pins in `requirements.txt`.

### 3. requirements.txt

- Pin every package with `==`, one per line.
- Sort the lines longest first, breaking ties alphabetically.
- Add a package only when code actually imports it or the team uses its command. Four exceptions are pinned deliberately; don't remove them:
  - `torchvision` and `pillow`: `sentence-transformers` loads EmbeddingGemma 2's image processor even for text, and fails without them;
  - `pyarrow`: DuckDB's `to_arrow_table()` needs it, and `build_index.py` uses that to read the vectors back about 13× faster;
  - `transformers`: pinned to the version Lab 9 verified with the model.
- Keep `duckdb` and `duckdb-cli` on the same version, so the command-line tool can always open files the Python code wrote.

```
duckdb-cli==2.0.0
duckdb==2.0.0
pandas==3.1.1
```

### 4. Script layout

Every script has these parts, in this order (see the template at the end):

1. **A module docstring.** It says:
   - what the script does;
   - which files it reads and writes, listed and indented four spaces with descriptions lined up in a column;
   - what happens when it's run again;
   - how to run it, as `Run:` or `Run after <script>:` followed by the indented command.
2. **The `# Imports` block.**
3. **Constants**, in UPPER_SNAKE_CASE, grouped under short section comments such as `# Data paths` or `# Schema: ...`. Build every path from `DATA = Path(__file__).parent / "data"` so the script works from any working directory.
4. **Functions**, each with a `# Function to <what it does>` comment line directly above the `def`.
5. **`main()`**, with `# Main function` above it.
6. **The entry point**, with `# Run the main function if this script is executed directly.` above it.

Leave two blank lines between functions.

### 5. Comments and docstrings

- **Docstrings:** every function except `main()` has one.
  - Start with a one-sentence summary ending in a period, then a blank line.
  - Then give the details: input and output formats, edge cases, and a concrete example where it helps (`Example: "Orca{{'}}s" -> "Orca's"`).
- **Block comments:** inside a function, split the code into short blocks separated by blank lines. Put a comment above each block saying what it does and why, written as a sentence.
- **Arrows:** show transformations with `->`, for example `# blank -> NULL` or `# ([[Aishwarya , -> (Aishwarya ,`.
- **Trailing comments:** when consecutive lines have short trailing comments, line them up in one column.
- **No type hints.**

### 6. Strings, output and errors

- Use double quotes for strings. Use single quotes only where they're needed inside an f-string expression or a SQL string literal.
- Use f-strings for all formatted output.
  - Put thousands separators on counts (`{n_rows:,}`).
  - Use `:<` and `:>` widths for aligned tables.
- Split a long `print` into adjacent f-strings, with the second line lined up under the first quote.
- Scripts print their progress and a short summary of what they did, in the style of the labs: row counts, and what was skipped and why.
- When an input file has an expected kind of problem, stop with a clear message, not a traceback: `raise SystemExit(f"{EVAL_QUESTIONS.name} line {line_number}: {e}")`.
- Open text files with `encoding = "utf-8"`.

### 7. Names

- Use snake_case for functions and variables, and UPPER_SNAKE_CASE for constants.
- Name counts `n_<things>` (`n_rows`, `n_documents`).
- Give DataFrame names a `_df` ending (`documents_df`, `questions_df`).
- Call the DuckDB connection `con`.

### 8. SQL and DuckDB

- Write SQL keywords in upper case and function names in lower case: `SELECT count(*) FILTER (WHERE release_date IS NULL)`.
- Put multi-line SQL in a triple-quoted string, indented inside the call.
- In `CREATE TABLE` statements, line up column names, types and `--` comments in columns, and comment every column.
- Insert DataFrames in one statement: `INSERT INTO <table> BY NAME SELECT * FROM <name>_df`. Never insert rows one at a time with `executemany`. For the documents table that took 116 s, against 0.3 s for one statement.
- Use f-strings in SQL only for fixed names written in the code, such as table names. Pass values as `?` parameters.
- Only one process can write to `movies.duckdb` at a time. Close the connection with `con.close()` when you're done.

### Template for a new script

```python
"""One-sentence summary of what this script does.

Reads:
    data/movies.duckdb      documents table

and writes:
    data/example.json       what is in it

What happens on a re-run, and how to start over.

Run after ingest.py:
    python example.py
"""

# Imports
from pathlib import Path
import duckdb
import json

# Data paths
DATA = Path(__file__).parent / "data"
DB_PATH = DATA / "movies.duckdb"
OUTPUT = DATA / "example.json"


# Function to count movies per genre
def count_genres(con, limit = 10):
    """Return the most common genres as {genre: n_movies}.

    Example: {"Drama": 19135, "Comedy": 10468, ...}
    """
    # One row per (movie, genre) pair, then count each genre.
    rows = con.execute("""
        SELECT genre, count(*) AS n_movies
        FROM (SELECT unnest(genres) AS genre FROM documents)
        GROUP BY genre
        ORDER BY n_movies DESC
        LIMIT ?
    """, [limit]).fetchall()
    return dict(rows)


# Main function
def main():
    con = duckdb.connect(DB_PATH, read_only = True)
    genres = count_genres(con)
    con.close()

    with open(OUTPUT, "w", encoding = "utf-8") as f:
        json.dump(genres, f, indent = 2)
    print(f"Wrote {len(genres)} genres to {OUTPUT.name}")


# Run the main function if this script is executed directly.
if __name__ == "__main__":
    main()
```
