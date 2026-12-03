# DS4221 Movie RAG

Final project for DS4221 Advanced Databases (UVA, Fall 2026), worth 30% of the grade, by Brian Hockett, Vinith Jayamani and Aidan Mayhue. The spec is https://researcher111.github.io/AdvanceDatabase/project.html. The system answers questions about movie plots, such as "In Jaws, how do they kill the shark?", and cites the movies its answer came from.

- **Corpus:** the CMU Movie Summary Corpus (42,306 Wikipedia plot summaries with Freebase metadata, CC BY-SA). We load 42,204 into a local DuckDB file, `data/movies.duckdb`, and split them into 90,207 chunks.
- **Retrieval:** EmbeddingGemma 2 (`google/embeddinggemma-2`, 768 dimensions) vectors in a FAISS IVF index, with an exact Flat index as the brute-force baseline, plus BM25 keyword search (`rank_bm25`, approved by the professor) fused by reciprocal rank fusion. The hybrid search is our one stretch goal. The default configuration is hybrid search on the IVF index.
- **Generation:** `nvidia/nemotron-3.5-lightning-30b-a3b` on NVIDIA's free API, set in `.env`. The spec allows only the course endpoint or a local model, with nothing paid; the professor approved this API on Dec 2.
- **Evaluation:** recall@5 and MRR, counted per movie, on our 25 questions and the partner team's 10, reported separately; human grades for every answer; a failure analysis.

`README.md` is the public guide: a short description of the project and a step-by-step reproduction, including getting the NVIDIA API key (the embedding model isn't gated, so no Hugging Face account is needed). Keep it short: it gives only general results and the temperature caveat, and links the report, `docs/final_report.pdf`, for the details and numbers. This file is the working brief for Claude. Keep the two consistent.

Grading: end-to-end system 25%, retrieval layer 25%, evaluation 25%, report and presentation 15%, milestones 10%.

## Where things stand (Wed Dec 3)

- **Code:** finished. The last full rebuild (Dec 1, from scratch, following the README) reproduced the earlier retrieval results exactly, and its results and plots are committed (`6a61450`, `47c0155`).
- **Results:** final. Every number in the paper was checked against `data/` on Dec 3 (see [Results](#results)).
- **Grading:** in progress in Google Sheets. a1–a9 are graded; the repo's `data/answers.csv` has no grades yet.
- **Paper:** being written in Overleaf, section by section (see [Writing the paper](#writing-the-paper)).
- **Presentation:** not started.
- **Uncommitted changes** exist. Commit only when asked.

| Date | Deadline | State |
|---|---|---|
| Thu Oct 29 | Proposal (`docs/proposal.pdf`) | Submitted |
| Thu Nov 12 | Retrieval milestone | Past (the repo has no record of the 5 example queries) |
| Thu Nov 19 | Question swap | Done; the partner team's 10 questions are in the set |
| Thu Dec 3 | Work day | Ready |
| Mon Dec 7, 11:59 pm | Report, 6–8 pages, plus the repo | In progress |
| Tue Dec 8 | 8-minute presentation, live demo, questions | Not started |

### Work left

| Area | Work |
|---|---|
| Grading | Finish all 35 answers. Team members grade each other's questions; nobody grades their own, and there is no second-grader spot check. Download the sheet over `data/answers.csv` with the column names unchanged, re-run the notebook, and commit. |
| Paper | Write the Introduction, Failure Analysis and Conclusion, and Vinith's and Aidan's contribution paragraphs, in about 550–600 words in all. Fill Table 5 and the 4.5 and Conclusion placeholders from the grades. Fix the Use of AI paragraph: the partner team wrote 10 of the 35 questions, and it should name the free, approved NVIDIA API. Say somewhere that hybrid search is the stretch goal. Consider two or three sentences on what we tried (see [What we tried](#what-we-tried)). Delete the red `\todo` text, export the PDF as `docs/final_report.pdf` (the README links to that name, and `.gitignore` doesn't catch it) and commit it. |
| Presentation | Slides in `docs/` for an 8-minute talk. Rehearse the demo (`ask.py` keep-asking mode or `app.py`) with questions outside the evaluation set, and prepare for an identification question, the system's weak spot. Echo mode is the fallback if the API or Wi-Fi fails. Every member must be able to explain every line of code. |
| Repo | Commit the pending changes. |

## Writing the paper

### Files

- **`docs/claude_template.tex`** is the paper: it holds every approved section, the tables and the TikZ ERD. Brian copies it into Overleaf (pdfLaTeX with `newtx` Times). The `nprobe` figure is uploaded there as `figures/nprobe_tradeoff.pdf`.
- **`docs/claude_draft.txt`** mirrors the .tex as plain text (headings and prose, no tables or figures, every line indented four spaces). For sections the .tex doesn't have yet, it holds Claude's reference text for the teammates writing them. When a change goes into the .tex, make the same change in the .txt.
- **`docs/claude_draft.pdf`** is an old Dec 2 draft; ignore it.
- All three are gitignored. The final PDF must not use those names.

### How Brian works

Brian reviews each section in chat before it goes into the .tex. Show proposed text for review, and write it in only once he approves, unless he says to edit the .tex directly. Say when a change adds length.

### Style

- Formal academic prose: almost no bullet lists, no bold lead-ins, sentences of moderate length (no long comma chains and no very short sentences).
- American spelling ("labeled").
- Code names use the template's `\code{doc_id}` macro, which needs no escaping but drops spaces, so write `(\code{chunk_id}, \code{model})`. In captions use `\texttt{relevant\_doc\_ids}`.
- No references section and no citations: the project uses no papers.
- Don't mention the proposal, the course labs, or the development history in Design Decisions. Describe the design as it is.
- Question types are **plot questions** (they name a movie or one of its characters and ask about its plot) and **identification questions** (they describe a plot and ask which movie it is), plus one **metadata** question.
- Don't name the partner team's members in the paper.

### Structure and decisions

- Title block: "Retrieval-Augmented Question Answering over Movie Plot Summaries", the authors, one line for course, university and date, and the repo link https://github.com/brianhockett/rag-project. There is no abstract.
- 1 Introduction (unwritten). 2 RAG Architecture: 2.1 Architecture Overview, 2.2 Database Schema with the ERD (Figure 1). 3 Design Decisions: 3.1 Chunking, 3.2 Embedding and IVF Indexing, 3.3 Hybrid Search, 3.4 Prompt Design. 4 Results: an opening paragraph on the questions, metrics and grading, then 4.1 Our Questions vs. the Partner Team's (Table 1), 4.2 Configuration 1: Brute-Force vs. IVF Index (Table 2), 4.3 Configuration 2: Vector Index vs. Keyword Search vs. Hybrid (Table 3), 4.4 Time Analysis (Figure 2, Table 4, build times in text), 4.5 Answer Quality (Table 5). 5 Failure Analysis, with run-in paragraphs Generic plot descriptions, Films that share names, Fusion settings and Ungrounded answers (unwritten in the .tex). 6 Conclusion (unwritten). 7 Contributions and Use of AI.
- Configuration 1 compares vector search only; the paper never reports hybrid search on the Flat index. "Hybrid" in a table means hybrid on IVF. Table 4 includes Vector (Flat) as the baseline.
- Section 4.3 says the failure analysis explains, through the fusion settings, why hybrid search falls between BM25 and vector search. Section 4.5 says the model doesn't flag sources that don't match the question. The Failure Analysis must deliver both.

### Page budget

The limit is 8 pages. Page 7 is about 97% full, so page 8 (about 550–600 words) is all that's left for the unwritten sections. `[H]` pins Figure 2 and Tables 4 and 5; if one leaves a gap at the bottom of a page, switching it to `[htbp]` lets it float.

### Checking the paper compiles

`newtx` isn't installed locally. Copy the .tex to a scratch folder, replace `\usepackage{newtxtext,newtxmath}` with `\usepackage{lmodern}\usepackage{mathptmx}`, put `plots/nprobe_tradeoff.pdf` at `figures/nprobe_tradeoff.pdf` beside it, and run `pdflatex` twice. Check the log for errors and overfull boxes. To look at pages, render them with `pypdfium2`, installed into a scratch folder (it isn't in the venv).

## Results

From the Dec 1 run; every number below was checked against `data/` on Dec 3. "Found" means a correct movie is among the movies of the top 5 chunks.

**Retrieval** (`data/retrieval_results.csv`):

| Run | Ours (25): found, recall@5, MRR | Partner (10): found, recall@5, MRR | All 35: found |
|---|---|---|---|
| vector-Flat | 19, 0.760, 0.644 | 9, 0.850, 0.900 | 28 |
| vector-IVF | 18, 0.720, 0.638 | 8, 0.750, 0.800 | 26 |
| BM25 | 19, 0.760, 0.623 | 8, 0.717, 0.725 | 27 |
| hybrid-Flat (not in the paper) | 20, 0.800, 0.664 | 9, 0.792, 0.900 | 29 |
| hybrid-IVF (the system) | 18, 0.720, 0.638 | 8, 0.692, 0.800 | 26 |

The system over all 35: recall@5 0.712, MRR 0.684 (means of `answers.csv`).

**By question type** (from `data/retrieval_by_question.csv`; found / total):

| Run | Ours: plot, identification | Partner: plot, identification, metadata |
|---|---|---|
| vector-Flat | 16/17, 3/8 | 7/7, 1/2, 1/1 |
| vector-IVF | 16/17, 2/8 | 6/7, 1/2, 1/1 |
| BM25 | 13/17, 6/8 | 6/7, 1/2, 1/1 |
| hybrid-IVF | 15/17, 3/8 | 6/7, 1/2, 1/1 |

- The system misses 9 questions: a1, a3, a4, a6, a8, b5, p1, p3 and v4. Six of them are identification questions.
- IVF loses p3 (Flat rank 1) and v3 (Flat rank 5) for vector search.
- Missed by every run: a1, a8, b5 and p1.
- BM25 finds a3 (rank 4), a4 (1) and v4 (1); hybrid-IVF loses all three. Hybrid lowers a9 from rank 1 to 5 and drops a6, which vector-IVF had at rank 4.

**Fusion arithmetic:** a chunk ranked first by one search alone scores 1/61 ≈ 0.0164, and a chunk anywhere in both top-50 lists scores at least 2/110 ≈ 0.0182. So any chunk both searches return outranks every chunk only one returns.

**IVF trade-off** (`data/nprobe_sweep.csv`, FAISS alone, one question at a time): Flat takes 10.22 ms. IVF with 1,201 lists:

| `nprobe` | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|
| Share of the exact top 5 | 0.646 | 0.720 | 0.800 | 0.886 | 0.931 |
| ms per question | 0.35 | 0.65 | 1.08 | 2.35 | 4.18 |

At 64, IVF is 4.3× faster than Flat. 32 → 64 gains 8.6 points for 1.27 ms; 64 → 128 gains 4.5 points for 1.82 ms.

**Whole searches** (`data/query_speed.csv`, including embedding the question and the DuckDB lookup): vector-Flat 115.5 ms (8.7/s), vector-IVF 65.9 ms (15.2/s), BM25 221.0 ms (4.5/s), hybrid-Flat 336.7 ms (3.0/s), hybrid-IVF 304.8 ms (3.3/s).

**Build** (`data/build_times.json`, RTX 4070 Laptop GPU with 8 GB, 20 CPU threads): 31.5 min in total. Loading the model 7.5 s, chunking 96.8 s, embedding 29.2 min (93%, 51.5 chunks/s), Flat 2.1 s, IVF training and filling 13.2 s, BM25 11.6 s, other steps 8.8 s.

**Answers** (`data/answers.csv`):
- Every answer cites at least one source, and none cites a movie that wasn't retrieved. The 26 answers that cite a correct movie are exactly the 26 questions retrieval found.
- 19 of those 26 also cite another movie, usually one the answer doesn't use.
- All 9 answers to missed questions name or describe a wrong movie with confidence; none flags the mismatch.
- p4 answers "Al Pacino" from the model's own knowledge. p5 orders the Godfather films "by runtime" with no runtimes in its sources. a2 and p6 correctly say the information is missing; for p6 the song is in a Groundhog Day chunk that wasn't retrieved.

**Corpus statistics** (from the database): 22% of summaries contain their own title (the Jaws summary never says "Jaws"); the median summary is 186 words and a full 256-token window holds about 209; 53% of movies fit in one chunk and 71% in two; the longest summary has 28 chunks; four films are titled exactly "Titanic".

## Evaluation questions

`data/eval_questions.jsonl` holds 35 questions, each written by someone who read the summary behind it. Comment lines start with `#`. `ingest.py` reloads the questions on every run and checks every `relevant_doc_ids` entry against `documents`.

- **Ours (25):** Aidan wrote `a1`–`a9`, Brian `b1`–`b9`, Vinith `v1`–`v7`.
- **The partner team's (10):** Mason wrote `p1`–`p5`, Ian `p6`–`p10`. Questions whose `q_id` starts with `p` are reported separately.
- **Identification questions:** a1, a3, a4, a7, b5, b8, v3, v4 (ours) and p1, p7 (partner). **Metadata:** p5. Everything else is a plot question.
- **Special cases:**
  - the character is named but not the movie: a8, b2, b4, b6, b7;
  - the answer isn't in the corpus: a2 (no cat in the Matrix summary), p4 (no actors in Scarface's) and p5 (runtimes aren't ingested);
  - more than one correct movie: a1 (2), b6 (2), p2 (4), p5 (3). a7 has a second valid answer, The Devil's Nightmare, that its label lacks.

## How the code works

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

Every script after `ingest.py` reads from the database, never the raw files. `ingest.py` loads `documents` only into an empty table, so a re-run leaves the documents alone. Retrieval returns chunk IDs, and the `chunks` → `documents` join gives each hit the `doc_id`, title and year the answer cites. `movie_rag.py` holds the shared code and keeps Lab 10's stage and function boundaries.

- **Chunking** (`build_index.py`): windows of at most 256 of the embedding model's tokens with 32 tokens of overlap; a window that re-encodes to more than 256 tokens is shortened until it fits. `chunk_id` is `doc_id:version:tok256:ordinal`, such as `74830:v1:tok256:3`. `CHUNKING = "tok256"` must change if the window or overlap changes.
- **Embedding:** through `sentence-transformers`. Each chunk is embedded as `title: <title> | text: <chunk>`; the title goes in only at embedding time and isn't stored in `chunks.text`. Questions use the `SearchQuery` prompt. bfloat16 on an NVIDIA GPU (mean cosine 0.9999 to float32), float32 elsewhere. Vectors are unit length and stored in `embeddings.vector`. The build embeds the longest chunks first, in batches of 64, and saves every 2,048 chunks, so it resumes after a crash.
- **Indexes:** `IndexIVFFlat` (inner product, `nlist` = round(4√N) = 1,201, capped at N/39) and `IndexFlatIP`. `NPROBE` = 64. `chunk_ids.json` maps FAISS ids and BM25 rows to chunk IDs; `Retriever` stops with a message if the index files don't match the `chunks` table.
- **Keyword search:** `BM25Okapi` over each chunk's title, text and genres. The tokenizer lowercases, strips accents, splits on `[a-z0-9]+`, drops stopwords (common words plus question words such as "movie", "film", "plot") and Snowball-stems. `rank_bm25` scores every chunk in Python, about 220 ms per question.
- **Fusion:** RRF over each search's top 50 (`N_CANDIDATES`), score = Σ 1/(60 + rank), ranks counted from 1. `Retriever.retrieve(question, k, mode)` takes `mode` = `"vector"`, `"keyword"` or `"hybrid"` (the default).
- **Prompt** (`build_prompt()`, frozen): an instruction to answer only from the sources and say what's missing; one `[doc_id] Title (year): text` source per movie, ordered by its best chunk, with its chunks in plot order joined by ` ... `; the question; and a required `Cited: [doc_id], [doc_id]` line, then `Answer:`.
- **Request** (`chat()`): one message to `LLM_BASE_URL/chat/completions` with the standard library, `temperature` 0, `max_tokens` 1,024, and `enable_thinking` false. The `LLM_*` settings come from `.env`, and the shell wins. Without `LLM_BASE_URL`, or when the request fails, it prints the prompt instead (echo mode).
- **Output** (`answer()`): the 5 chunks, the cited movies (flagging any `doc_id` that wasn't retrieved) and the answer.
- **No frameworks:** no LangChain or LlamaIndex anywhere.
- **Evaluation scripts:** `measure_retrieval.py` scores the five runs. `measure_speed.py` times FAISS alone for the `nprobe` sweep and whole searches for queries per second. `measure_answers.py` runs the system on every question and writes `answers.csv`, with `accuracy_score`, `compliance_score` (each 1–10), `total_score` (2–20, entered by the graders) and `explanation` for the graders; it won't overwrite an existing file.
- **`evaluation.ipynb`** draws every figure into `plots/` (PNG at 300 dpi, and PDF) from the result files and runs no searches. Run it headless with `.venv-rag/bin/jupyter execute --inplace evaluation.ipynb` (`nbconvert` isn't installed). Unchanged inputs give byte-identical plots. Only `nprobe_tradeoff` is in the paper. After grading it also draws `answer_quality` and prints the mean scores Table 5 needs.

## What we tried

For a few sentences on "what we tried", which the spec asks the report to cover:
- One chunking with a hard 256-token cap; a planned comparison of chunk sizes was dropped (Nov 15).
- `nprobe` raised from 8 to 64 on Nov 15: vector-IVF went from 16 to 18 of our questions found.
- bfloat16 on the GPU: 2–3× faster embedding than float32.
- Prompt variants:
  - a line asking the model to say when it wasn't confident (dropped);
  - six numbered grounding rules (reverted, because the answers were worse);
  - Lab 10's "Cite as [doc_id]" produced no citations in 5 of 5 test answers, while the `Cited:` reply line produced them in 4 of 4;
  - sources changed from one per chunk to one per movie, after the model repeated `[267848]` until it timed out when all five chunks came from Scarface;
  - `max_tokens` was added.
- The grading sheet changed from one score to accuracy and compliance (Dec 1). An earlier run had answered a2, p4 and p5 from the model's own knowledge, and one score couldn't separate right from grounded.

## Settled decisions

Don't reopen these or flag them as problems:
- **The `embeddings` key is `chunk_id` alone.** Every vector comes from one model, so `model` is recorded but isn't part of the key. The spec's table shows `(chunk_id, model)`, but it also allows a row keyed by `chunk_id` when the index stores the vectors (FAISS). The paper explains the choice in 2.2.
- **What git holds:**
  - `data/MovieSummaries.tar.gz` stays committed, so a fresh clone reproduces everything without a download.
  - The extracted corpus, `movies.duckdb` and the index files stay gitignored; the scripts rebuild them, and several are over GitHub's 100 MB limit.
  - The measurement results are committed (`build_times.json`, the `measure_*.py` CSVs, `answers.csv`), because the timings can't be reproduced on other hardware and the notebook needs them.
  - `.env` is gitignored (`.env.example` is the template), and so is `.vscode/`.
  - `streamlit` is in `requirements.txt` (added Dec 3).
- **Layout:** flat and lab-style. Scripts in the repo root, no packages, no Makefile. PDFs in `docs/`. Figures in `plots/`, written by the notebook and committed.
- **`app.py`'s look** comes from `.streamlit/config.toml` (navy sidebar, warm off-white page, Deploy button hidden), which Streamlit reads from the working directory, so the app starts from the repo root. One CSS rule (`PAGE_CSS`) widens the centered column to 1,100 px so the chunk table fits; Streamlit has no setting for it. The four sidebar examples (two plot, two identification) aren't in the evaluation set and were checked on Dec 3 to retrieve the right movie first.
- **BM25 uses `rank_bm25`**, which the professor approved. Don't hand-roll it.
- **One chunking** (windows of at most 256 tokens). The comparisons are Flat vs IVF and vector vs BM25 vs hybrid.
- **One k, human grading:** recall and MRR at k = 5 only, the chunks the LLM gets. People grade the answers (no LLM judge, and no spot check).
- **a2, p4 and p5 stay in the question set.** Their movie is in the corpus but the answer isn't, so the correct response is to say the information is missing.
- **`NPROBE` stays 64**, argued from points of recall per millisecond: 6.8 for 32 → 64 against 2.5 for 64 → 128.
- **No per-step timing in `measure_speed.py`.** The FAISS-only sweep covers the speed trade-off. Whole searches include more than the index (vector-Flat is about 50 ms slower than vector-IVF, but FAISS accounts for only 7.9 ms of that), so the paper compares the indexes with the sweep and uses `query_speed.csv` only for queries per second.
- **Paper content:** no references, no abstract, no proposal, no architecture figure, and nothing on which 10 questions we sent the partner team.

## Practical notes

- **Startup:** a one-question `ask.py` run takes about 30 s, mostly loading the model, indexes and imports. The keep-asking mode pays that once, so use it for the demo.
- **Database lock:** while one process has `movies.duckdb` open for writing, no other process can open it, even read-only. Close the DuckDB CLI or start it with `duckdb -readonly`.
- **Old databases:** a database from before Nov 15 has a `config` column in `chunks`; `build_index.py` stops with a message instead of using it.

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
