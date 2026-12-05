# DS4221 Movie RAG

Final project for DS4221 Advanced Databases (UVA, Fall 2026), worth 30% of the course grade, by Brian Hockett, Vinith Jayamani and Aidan Mayhue. The spec is https://researcher111.github.io/AdvanceDatabase/project.html. The system answers questions about movie plots, such as "In Jaws, how do they kill the shark?", and cites the movies its answer came from.

- **Corpus:** the CMU Movie Summary Corpus (42,306 Wikipedia plot summaries with Freebase metadata, CC BY-SA). 42,204 of them load into a local DuckDB file, `data/movies.duckdb`, as 90,207 chunks.
- **Retrieval:** EmbeddingGemma 2 (`google/embeddinggemma-2`, 768 dimensions) vectors in a FAISS IVF index, with an exact Flat index as the brute-force baseline, plus BM25 keyword search (`rank_bm25`), fused by reciprocal rank fusion. Hybrid search is our one stretch goal and the default configuration, run on the IVF index.
- **Generation:** `nvidia/nemotron-3.5-lightning-30b-a3b` on NVIDIA's free API, set in `.env`. The spec allows only the course endpoint or a local model, with nothing paid; the professor approved this API.
- **Evaluation:** recall@5 and MRR, counted per movie, on our 25 questions and the partner team's 10, reported separately; two human grades for every answer; a failure analysis.

**Rubric:** end-to-end system 25%, retrieval layer 25%, evaluation 25%, report and presentation 15%, milestones 10%. **Ground rules:** AI help is allowed with attribution, but every member must be able to explain every line of code; the evaluation questions are written by people who read the corpus; chunking, indexing and retrieval must be our own code (we use no LangChain or LlamaIndex anywhere).

**Where things live:**
- `README.md` is the public guide: a short description and a step-by-step reproduction, including getting the NVIDIA API key (the embedding model isn't gated, so no Hugging Face account is needed). It gives only general results and the temperature caveat, and links the report for the numbers. Keep it short and consistent with this file.
- `docs/` holds the PDFs: `proposal.pdf` and the report, `final_report.pdf`. `plots/` holds the notebook's figures.
- The results are in the committed files under `data/` (`retrieval_results.csv`, `retrieval_by_question.csv`, `nprobe_sweep.csv`, `query_speed.csv`, `build_times.json`, `answers.csv`) and in the report. Take numbers from there, never from memory.

## Schedule

| Date | Deliverable |
|---|---|
| Thu Oct 29 | Proposal (`docs/proposal.pdf`) |
| Thu Nov 12 | Retrieval milestone: top-k retrieval from the command line, 5 example queries |
| Thu Nov 19 | Question swap: 10 questions to and from the partner team |
| Thu Dec 3 | Work day |
| Mon Dec 7, 11:59 pm | Report (6–8 pages) plus the repo |
| Tue Dec 8 | 8-minute presentation, live demo, questions |

## Working with Brian

- **Commits:** commit only when asked. Brian usually makes the commits and exports the report PDF himself.
- **Paper:** show proposed text in chat first, and write it into the .tex only once Brian approves, unless he says to edit the .tex directly. Change only what he approved, answer the rest in chat, and say what you changed. Say when a change adds length.
- **Shared files:** Brian and his teammates also edit the .tex directly, so read it again before changing it.
- **Formatters:** never run black, ruff format, autopep8 or isort (see [Formatting rules](#formatting-rules)).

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

Every script after `ingest.py` reads from the database, never the raw files. `ingest.py` loads `documents` only into an empty table, so a re-run leaves the documents alone; it loads title, release date, genres and languages from the metadata. Retrieval returns chunk IDs, and the `chunks` → `documents` join gives each hit the `doc_id`, title and year the answer cites. `movie_rag.py` holds the shared code and keeps Lab 10's stage and function boundaries.

- **Chunking** (`build_index.py`): windows of at most 256 of the embedding model's tokens with 32 tokens of overlap; a window that re-encodes to more than 256 tokens is shortened until it fits. `chunk_id` is `doc_id:version:tok256:ordinal`, such as `74830:v1:tok256:3`. `CHUNKING = "tok256"` must change if the window or overlap changes.
- **Embedding:** through `sentence-transformers`. Each chunk is embedded as `title: <title> | text: <chunk>`, because most summaries never name their own movie; the title goes in only at embedding time and isn't stored in `chunks.text`. Questions use the `SearchQuery` prompt. bfloat16 on an NVIDIA GPU (mean cosine 0.9999 to float32), float32 elsewhere. Vectors are unit length and stored in `embeddings.vector`. The build embeds the longest chunks first, in batches of 64, and saves every 2,048 chunks, so it resumes after a crash.
- **Indexes:** `IndexIVFFlat` (inner product, `nlist` = round(4√N) = 1,201, capped at N/39) and `IndexFlatIP`. `NPROBE` = 64. `chunk_ids.json` maps FAISS ids and BM25 rows to chunk IDs; `Retriever` stops with a message if the index files don't match the `chunks` table.
- **Keyword search:** `BM25Okapi` over each chunk's title, text and genres. The tokenizer lowercases, strips accents, splits on `[a-z0-9]+`, drops stopwords (common words plus question words such as "movie", "film", "plot") and Snowball-stems. `rank_bm25` scores every chunk in Python, with no inverted index, so it is the slowest part of a hybrid search.
- **Fusion:** RRF over each search's top 50 (`N_CANDIDATES`), score = Σ 1/(60 + rank) (`RRF_K` = 60), ranks counted from 1. `Retriever.retrieve(question, k, mode)` takes `mode` = `"vector"`, `"keyword"` or `"hybrid"` (the default).
- **Prompt** (`build_prompt()`, frozen): an instruction to answer only from the sources and say what's missing; one `[doc_id] Title (year): text` source per movie, ordered by its best chunk, with its chunks in plot order joined by ` ... `; the question; and a required `Cited: [doc_id], [doc_id]` line, then `Answer:`.
- **Request** (`chat()`): one message to `LLM_BASE_URL/chat/completions` with the standard library, `temperature` 0, `max_tokens` 1,024, and `enable_thinking` false. The `LLM_*` settings come from `.env`, and the shell wins. Without `LLM_BASE_URL`, or when the request fails, it prints the prompt instead (echo mode).
- **Output** (`answer()`): the 5 chunks, the cited movies (flagging any `doc_id` that wasn't retrieved) and the answer.
- **Evaluation scripts:** `measure_retrieval.py` scores the five runs (vector, keyword and hybrid; vector and hybrid on both indexes). `measure_speed.py` times FAISS alone for the `nprobe` sweep and whole searches for queries per second. `measure_answers.py` runs the system on every question and writes `answers.csv`, with `accuracy_score`, `compliance_score` (each 1–10), `total_score` (2–20, entered by the graders) and `explanation`; it won't overwrite an existing file.
- **`evaluation.ipynb`** draws every figure into `plots/` (PNG at 300 dpi, and PDF) from the result files and prints the mean grades; it runs no searches. Run it headless with `.venv-rag/bin/jupyter execute --inplace evaluation.ipynb` (`nbconvert` isn't installed). Unchanged inputs give byte-identical plots. Only `nprobe_tradeoff` is in the paper.

## Evaluation questions

`data/eval_questions.jsonl` holds 35 questions, each written by someone who read the summary behind it. Comment lines start with `#`. `ingest.py` reloads the questions on every run and checks every `relevant_doc_ids` entry against `documents`.

- **Authors:** ours (25) are `a1`–`a9` by Aidan, `b1`–`b9` by Brian and `v1`–`v7` by Vinith. The partner team's 10 are `p1`–`p10` and are reported separately.
- **Types:** **plot questions** name a movie or one of its characters and ask about its plot. **Identification questions** describe a plot and ask which movie it is: a1, a3, a4, a7, b5, b8, v3, v4, p1 and p7. p5 is the one **metadata** question.
- **Special cases:**
  - the character is named but not the movie: a8, b2, b4, b6, b7;
  - the answer isn't in the corpus: a2 (no cat in the Matrix summary), p4 (no actors in Scarface's) and p5 (runtimes aren't ingested);
  - more than one correct movie: a1 (2), b6 (2), p2 (4), p5 (3). a7 has a second valid answer, The Devil's Nightmare, that its label lacks.

## Settled decisions

Don't reopen these or flag them as problems:
- **The `embeddings` key is `chunk_id` alone.** Every vector comes from one model, so `model` is recorded but isn't part of the key. The spec's table shows `(chunk_id, model)`, but it also allows a row keyed by `chunk_id` when the index stores the vectors (FAISS). The paper explains the choice in 2.2.
- **What git holds:**
  - `data/MovieSummaries.tar.gz` is committed, so a fresh clone reproduces everything without a download.
  - The extracted corpus, `movies.duckdb` and the index files are gitignored; the scripts rebuild them, and several are over GitHub's 100 MB limit.
  - The measurement results are committed (`build_times.json`, the `measure_*.py` CSVs, `answers.csv`), because the timings can't be reproduced on other hardware and the notebook needs them.
  - `.env` (`.env.example` is the template), `.vscode/`, the paper's source `docs/claude_template.tex` and the example deck `docs/presentation.html` are gitignored. The report, `docs/final_report.pdf`, is committed.
- **Layout:** flat and lab-style. Scripts in the repo root, no packages, no Makefile. PDFs in `docs/`. Figures in `plots/`, written by the notebook and committed.
- **`app.py`'s look** comes from `.streamlit/config.toml` (navy sidebar, warm off-white page, Deploy button hidden), which Streamlit reads from the working directory, so the app starts from the repo root. One CSS rule (`PAGE_CSS`) widens the centered column to 1,100 px so the chunk table fits; Streamlit has no setting for it. The four sidebar examples (two plot, two identification) aren't in the evaluation set and retrieve the right movie first.
- **BM25 uses `rank_bm25`**, which the professor approved. Don't hand-roll it.
- **One chunking** (windows of at most 256 tokens). The comparisons are Flat vs IVF and vector vs BM25 vs hybrid.
- **One k, human grading:** recall and MRR at k = 5 only, the chunks the LLM gets. People grade the answers (no LLM judge, and no spot check), with accuracy and compliance scored separately so that a right answer from the model's own knowledge doesn't score as grounded.
- **a2, p4 and p5 stay in the question set.** Their movie is in the corpus but the answer isn't, so the correct response is to say the information is missing.
- **`NPROBE` stays 64**, where the recall-per-millisecond curve in `nprobe_sweep.csv` flattens.
- **No per-step timing in `measure_speed.py`.** The FAISS-only sweep compares the indexes; whole searches include embedding the question and the DuckDB lookup, so `query_speed.csv` is used only for queries per second.

## Practical notes

- **Startup:** a one-question `ask.py` run takes about 30 s, mostly loading the model, indexes and imports. The keep-asking mode (`python ask.py` with no arguments) pays that once.
- **Database lock:** while one process has `movies.duckdb` open for writing, no other process can open it, even read-only. Close the DuckDB CLI or start it with `duckdb -readonly`.
- **Old databases:** a database with a `config` column in `chunks` predates the current schema; `build_index.py` stops with a message instead of using it.

## Writing the paper

`docs/claude_template.tex` is the paper's source: every section, the tables and the TikZ ERD. Brian copies it into Overleaf (pdfLaTeX, `newtx` Times, 11pt) and exports `docs/final_report.pdf`. The `nprobe` figure is uploaded there as `figures/nprobe_tradeoff.pdf`.

### Style

- Formal academic prose: almost no bullet lists, no bold lead-ins, sentences of moderate length (no long comma chains and no very short sentences).
- American spelling ("labeled").
- Code names use the template's `\code{doc_id}` macro, which needs no escaping but drops spaces, so write `(\code{chunk_id}, \code{model})`. In captions use `\texttt{relevant\_doc\_ids}`.
- Use the question-type names from [Evaluation questions](#evaluation-questions): plot, identification and metadata questions.
- Don't mention the proposal, the course labs, or the development history in Design Decisions. Describe the design as it is.
- No references, citations or abstract (the project uses no papers), no architecture figure, nothing on which 10 questions we sent the partner team, and no names of the partner team's members.

### Structure

- Title block: "Retrieval-Augmented Question Answering over Movie Plot Summaries", the authors, one line for course, university and date, and the repo link https://github.com/brianhockett/rag-project.
- 1 Introduction. 2 RAG Architecture: 2.1 Architecture Overview, 2.2 Database Schema with the ERD (Figure 1). 3 Design Decisions: 3.1 Chunking, 3.2 Embedding and IVF Indexing, 3.3 Hybrid Search, 3.4 Prompt Design. 4 Results: an opening paragraph on the questions, metrics and grading, then 4.1 Our Questions vs. the Partner Team's (Table 1), 4.2 Configuration 1: Brute-Force vs. IVF Index (Table 2), 4.3 Configuration 2: Vector Index vs. Keyword Search vs. Hybrid (Table 3), 4.4 Time Analysis (Figure 2, Table 4, build times in text), 4.5 Answer Quality (Table 5). 5 Failure Analysis, with run-in paragraphs Generic plot descriptions, Films that share names, Fusion settings and Ungrounded answers. 6 Conclusion. 7 Contributions and Use of AI.
- Configuration 1 compares vector search only; the paper never reports hybrid search on the Flat index. "Hybrid" in a table means hybrid on IVF. Table 4 includes Vector (Flat) as the baseline.
- Section 4.3 defers to the Failure Analysis on why hybrid search falls between BM25 and vector search, and Section 4.5 says the model doesn't flag sources that don't match the question. The Failure Analysis must deliver both.

### Length

The limit is 8 pages, and the paper is written up to it at 11pt. The spec sets no font size; don't propose another one. `[H]` pins Figure 2 and Tables 4 and 5; if one leaves a gap at the bottom of a page, switching it to `[htbp]` lets it float.

### Checking it compiles

`newtx` isn't installed locally. Copy the .tex to a scratch folder, replace `\usepackage{newtxtext,newtxmath}` with `\usepackage{lmodern}\usepackage{mathptmx}`, put `plots/nprobe_tradeoff.pdf` at `figures/nprobe_tradeoff.pdf` beside it, and run `pdflatex` twice. Check the log for errors and overfull boxes. To look at pages, render them with `pypdfium2`, installed into a scratch folder (it isn't in the venv).

## Presentation and demo

- **Deck:** the deck used in class is made outside this repo. `docs/presentation.html` is only an example deck built from the results, gitignored: one self-contained HTML page whose content is the `SCENES` array. To check a change, run the headless Chromium in `~/.cache/ms-playwright` with `--dump-dom` on `presentation.html?check` for the overlap report, and `--screenshot` on `?still#s=<slide>&b=<build>` (builds count from 1) to look at a build.
- **Demo:** run `streamlit run app.py` from the repo root, or `python ask.py` in keep-asking mode. Use questions outside the evaluation set, and be ready for an identification question, the system's weakest type. If the API or the Wi-Fi fails, echo mode still shows the retrieved chunks and the prompt.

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
