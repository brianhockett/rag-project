# DS4221 Movie RAG

**Ask a question about a movie's plot and get an answer that cites the movies it came from.**

![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/Storage-DuckDB-FFF000?logo=duckdb&logoColor=black)
![FAISS IVF](https://img.shields.io/badge/Vector_index-FAISS_IVF-0467DF)
![Hybrid search](https://img.shields.io/badge/Hybrid-BM25_%2B_RRF-6E44FF)

A retrieval-augmented generation (RAG) system over 42,204 Wikipedia plot summaries from the
[CMU Movie Summary Corpus](http://www.cs.cmu.edu/~ark/personas/). For each question it finds the
5 most relevant passages with a FAISS vector index and BM25 keyword search, then has an LLM answer
from those passages only, citing each movie by its Wikipedia ID.

```text
$ python ask.py "In Jaws, how do they kill the shark?"
5 Chunks Retrieved:
1173339:v1:tok256:4: Jaws 3-D - Chunk 4
74830:v1:tok256:3:   Jaws - Chunk 3
74830:v1:tok256:0:   Jaws - Chunk 0
3556701:v1:tok256:5: Grizzly - Chunk 5
74830:v1:tok256:4:   Jaws - Chunk 4

Document(s) Cited for Answer:
1173339: Jaws 3-D
74830:   Jaws

Answer:
In Jaws, the shark is killed when Brody shoots a pressurized scuba tank … causing the tank to
explode and blow the shark to pieces.
```

<sub>Abridged. Your answer's wording will differ: see [why LLM answers differ between runs](#why-llm-answers-differ-between-runs).</sub>

Final project for DS4221 Advanced Databases (UVA, Fall 2026) by Brian Hockett, Vinith Jayamani and Aidan Mayhue.

## Contents

- **Run it:** [Quick start](#quick-start) · [Setup](#setup) · [Build the database and indexes](#build-the-database-and-indexes) · [Ask questions](#ask-questions) · [Reproduce the evaluation](#reproduce-the-evaluation) · [What reproduces exactly](#what-reproduces-exactly)
- **Understand it:** [How it works](#how-it-works) · [Database schema](#database-schema) · [Where each requirement is met](#where-each-requirement-is-met) · [Repository layout](#repository-layout)
- **Help:** [Troubleshooting](#troubleshooting) · [Credits](#credits)

## Quick start

Every command runs from the repo root. Each step is explained in the sections below.

```bash
git clone https://github.com/brianhockett/rag-project.git
cd rag-project
python3.13 -m venv .venv-rag
source .venv-rag/bin/activate          # Windows: .venv-rag\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                   # then put your LLM key in .env

python unzip.py                        # extract the corpus
python ingest.py                       # load the movies into DuckDB
python build_index.py                  # chunk, embed and index (~28 min on a laptop GPU)
python ask.py "In Jaws, how do they kill the shark?"
```

## Setup

### What you need

| | |
|---|---|
| **Python** | 3.13 |
| **Disk** | About 10 GB: 6.5 GB of Python packages (mostly PyTorch), 1.5 GB for the embedding model, which downloads on first use, and 1.2 GB for the database and indexes |
| **GPU** | Optional. On an NVIDIA GPU the full build takes about 28 minutes (ours: RTX 4070 Laptop, 8 GB). Without one, embedding runs on the CPU and takes much longer. |
| **LLM** | Any OpenAI-compatible chat endpoint. Only answers need it; retrieval and the retrieval metrics run without one. |

### Install

```bash
python3.13 -m venv .venv-rag
source .venv-rag/bin/activate          # Windows: .venv-rag\Scripts\activate
pip install -r requirements.txt
```

### Choose the LLM

Copy the template and fill in your endpoint and key. `.env` is gitignored, so your key stays on your machine.

```bash
cp .env.example .env
```

```ini
LLM_BASE_URL=https://integrate.api.nvidia.com/v1
LLM_API_KEY=your-key
LLM_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b
```

| Option | `LLM_BASE_URL` | Notes |
|---|---|---|
| NVIDIA API (what we used) | `https://integrate.api.nvidia.com/v1` | Free key from [build.nvidia.com](https://build.nvidia.com) |
| Course endpoint | the URL given in class | Use the key and model name from class |
| Local model server, such as Ollama | `http://localhost:11434/v1` | No key needed |

A value set in the shell overrides `.env`. Without `LLM_BASE_URL`, the scripts run in **echo mode**: `ask.py` prints the prompt it would have sent instead of an answer.

## Build the database and indexes

Run these once, in order. Each one prints what it did.

| Step | Command | Time | Writes |
|---|---|---|---|
| 1 | `python unzip.py` | seconds | `data/MovieSummaries/`: the plot summaries and movie metadata |
| 2 | `python ingest.py` | ~1 min | `data/movies.duckdb`: the four tables, with `documents` (42,204 movies) and `eval_questions` filled |
| 3 | `python build_index.py` | ~28 min (GPU) | the `chunks` and `embeddings` tables (90,207 chunks), `data/flat.faiss`, `data/ivf.faiss`, `data/chunk_ids.json`, `data/bm25.pkl`, and `data/build_times.json` |

`build_index.py` saves its work as it goes. If it stops partway, run it again and it picks up where it left off.

## Ask questions

**From the command line.** Starting up takes about 20–30 seconds while the model and indexes load. After that, each answer takes a few seconds.

```bash
python ask.py "In Jaws, how do they kill the shark?"   # answer one question and exit
python ask.py                                          # keep asking until you enter a blank line
```

Each answer shows the 5 retrieved chunks, the movies the answer cites, and the answer. A cited movie that wasn't among the retrieved chunks is flagged.

**In a browser.** `app.py` answers the same way and also shows each chunk's score, the full prompt, and a switch between search methods and indexes. Streamlit isn't in `requirements.txt`, so install it first:

```bash
pip install streamlit
streamlit run app.py                   # then open http://localhost:8501
```

## Reproduce the evaluation

Run after [building the indexes](#build-the-database-and-indexes):

| Command | Time | Writes |
|---|---|---|
| `python measure_retrieval.py` | ~1 min | `data/retrieval_results.csv`: recall@5, MRR and questions found for each search run, our questions and the partner team's side by side<br>`data/retrieval_by_question.csv`: the rank of the first correct movie for every question and run |
| `python measure_speed.py` | ~3 min | `data/nprobe_sweep.csv`: IVF's recall against exact search, and its speed, at each `nprobe`<br>`data/query_speed.csv`: milliseconds and queries per second for each search run |
| `python measure_answers.py` | ~2 min | `data/answers.csv`: the system's answer to every question, with columns for the team's grades |

Then open `evaluation.ipynb`, pick the `.venv-rag` kernel and choose **Run All**. It reads the files above and draws every figure into `plots/` in a few seconds, without running any searches.

**The five search runs** compared are vector search on the exact index (Flat), vector search on the IVF index, BM25 keyword search, and hybrid search on each index. Scores are at the document level: the 5 retrieved chunks become a list of movies, and recall@5 and MRR are computed against each question's correct movies.

**Our results are committed** in `data/` and `plots/`, so you can compare your run with ours, or re-draw the figures without running anything. Re-running a measure script overwrites its files, except `measure_answers.py`, which won't replace `data/answers.csv` because that file holds the team's grades. Rename it first to make a new one.

<p>
  <img src="plots/retrieval_quality.png" alt="Recall@5 and MRR for each search run" width="49%">
  <img src="plots/nprobe_tradeoff.png" alt="IVF recall versus query time for each nprobe" width="49%">
</p>

### Evaluation questions

`data/eval_questions.jsonl` holds 35 questions, each written by a person who read the summaries behind it:

- **25 of ours:** `a1`–`a9` by Aidan, `b1`–`b9` by Brian, `v1`–`v7` by Vinith;
- **10 from our partner team:** `p1`–`p10`, by Mason and Ian, reported separately as a held-out test.

```json
{"q_id": "b4", "question": "What is the name of the town where Lightning McQueen gets stuck?", "relevant_doc_ids": [920613], "author": "Brian"}
```

`relevant_doc_ids` are labeled at the document level. After editing the file, run `python ingest.py` again: it reloads the questions and leaves everything else alone.

## What reproduces exactly

| Output | Reproduces? | Why |
|---|---|---|
| Documents, chunks and chunk IDs | Exactly | Same archive, same cleaning, same tokenizer |
| Embeddings and retrieval metrics | Very closely | On an NVIDIA GPU the model runs in bfloat16; elsewhere it runs in float32, whose vectors match to a cosine of about 0.9999. A near-tie between two chunks can occasionally swap their order. |
| Build and query timings | No | They depend on the hardware. Ours come from an RTX 4070 Laptop GPU with 20 CPU threads, recorded in `data/build_times.json`. |
| LLM answers | No | See below |

### Why LLM answers differ between runs

> [!IMPORTANT]
> **Exact LLM responses can't be reproduced, even with an identical prompt and `temperature` 0.**
> Running `ask.py` or `measure_answers.py` again can give answers that differ in wording, length and sometimes content.
>
> Temperature 0 makes the model pick its most likely next word every time, but a hosted model computes those likelihoods on shared GPUs that batch many users' requests together. The batch changes the order of the floating-point arithmetic, which shifts the numbers very slightly. When two words are nearly tied, the pick can flip, and the rest of the answer follows a different path from there. The provider can also update the model behind the same name.
>
> That is why `data/answers.csv` is committed: it holds the exact answers the team graded. Retrieval runs locally and doesn't have this problem: on the same hardware, the LLM receives the same 5 chunks for each question every time.

## How it works

```mermaid
flowchart LR
    TAR["MovieSummaries.tar.gz"] -->|unzip.py| RAW["plot summaries<br/>+ metadata"]
    RAW -->|ingest.py| DB[("movies.duckdb")]
    DB -->|"build_index.py<br/>chunk, embed"| IDX["FAISS Flat + IVF<br/>BM25"]
    Q["Question"] --> RET["Retriever<br/>vector + BM25, fused"]
    IDX --> RET
    DB --> RET
    RET -->|"top 5 chunks"| PROMPT["Prompt"]
    PROMPT --> LLM["LLM"]
    LLM --> ANS["Answer citing doc_ids"]
```

Every script after `ingest.py` reads from DuckDB, never from the raw files. Retrieval returns chunk IDs, and joining `chunks` to `documents` gives each hit the movie title and `doc_id` the answer cites.

| Stage | What we use |
|---|---|
| **Chunking** | Windows of at most 256 tokens (the embedding model's tokens), overlapping by 32. Our own code, in `build_index.py`. |
| **Chunk IDs** | `doc_id:version:chunking:ordinal`, such as `74830:v1:tok256:3`, so IDs stay stable across runs |
| **Embedding** | [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2), 768 dimensions. Each chunk is embedded as `title: <movie title> \| text: <chunk>`, because summaries rarely name their own movie. |
| **Vector index** | FAISS `IndexIVFFlat` with inner product: about 4√N lists (1,201 for 90,207 chunks), searching the 64 nearest (`nprobe`). `IndexFlatIP` is the exact baseline. |
| **Keyword search** | [`rank_bm25`](https://github.com/dorianbrown/rank_bm25) `BM25Okapi` over each chunk's title, text and genres, after lowercasing, removing stopwords and stemming |
| **Fusion** | Reciprocal rank fusion of each search's top 50: score = Σ 1 / (60 + rank) |
| **Generation** | The top 5 chunks, grouped into one source per movie, sent in a single prompt. `temperature` 0, replies capped at 1,024 tokens. |
| **Metrics** | Recall@5 and MRR at the document level; human grades for answer accuracy and compliance |

<details>
<summary><b>The exact prompt</b> (from <code>build_prompt()</code> in <code>movie_rag.py</code>)</summary>

```text
Answer using ONLY the sources below. Do not answer based on information not included in the sources. If the sources do not include the information needed to answer the question, explain what information is missing.

[<doc_id>] <title> (<year>): <chunk text> ... <chunk text>

[<doc_id>] <title> (<year>): <chunk text>

Question: <question>

Reply in exactly this format:
Cited: [doc_id], [doc_id] (every source your answer uses)
Answer: your answer
```

Each movie's retrieved chunks appear in plot order, joined by ` ... `. The year tells remakes apart, such as the four Titanics.

</details>

## Database schema

Defined in `ingest.py`. Explore it with the DuckDB command-line tool: `duckdb -readonly data/movies.duckdb`.

| Table | Key | Columns |
|---|---|---|
| `documents` | PK `doc_id` | `doc_id`, `title`, `release_date`, `genres`, `languages`, `summary`, `version`, `source`, `ingested_at` |
| `chunks` | PK `chunk_id`, FK `doc_id` → `documents` | `chunk_id`, `doc_id`, `ordinal`, `text`, `n_tokens` |
| `embeddings` | PK `chunk_id`, FK `chunk_id` → `chunks` | `chunk_id`, `model`, `dim`, `vector` |
| `eval_questions` | PK `q_id` | `q_id`, `question`, `relevant_doc_ids`, `author` |

- `doc_id` is the movie's Wikipedia page ID, and `source` links to its page.
- `ingest.py` checks every `relevant_doc_ids` entry against `documents` before loading the questions.
- `embeddings` keeps each vector, so the indexes can be rebuilt without embedding again. Its key is `chunk_id` alone, because every vector comes from the same model.

## Where each requirement is met

| [Project requirement](https://researcher111.github.io/AdvanceDatabase/project.html) | Where |
|---|---|
| Real corpus, at least ~500 documents or ~2,000 chunks | 42,204 movies and 90,207 chunks ([schema](#database-schema)) |
| Tables designed with keys | [Database schema](#database-schema); `docs/proposal.pdf` |
| A real index, not a linear scan | FAISS `IndexIVFFlat` in `movie_rag.py` |
| Brute-force baseline | FAISS `IndexFlatIP`; the Flat runs in `measure_retrieval.py` |
| At least 25 human-written questions with known sources | [Evaluation questions](#evaluation-questions) |
| Recall@k and MRR | `measure_retrieval.py` → `data/retrieval_results.csv` |
| Answer quality, as a graded rubric | `measure_answers.py` → `data/answers.csv`, graded by the team |
| At least two configurations compared | Flat vs IVF, and vector vs BM25 vs hybrid |
| Partner team's questions reported next to ours | `p1`–`p10`, in their own rows and figures |
| Index build time, queries per second, recall-vs-speed tradeoff | `data/build_times.json`, `data/query_speed.csv`, `data/nprobe_sweep.csv` |
| Live demo with cited answers | `ask.py` and `app.py` ([Ask questions](#ask-questions)) |
| One stretch goal | Hybrid retrieval: BM25 + vector with reciprocal rank fusion |
| Chunking and retrieval in our own code | Our own chunking, search and fusion code; FAISS for the index, which the spec allows; no LangChain or LlamaIndex |

## Repository layout

Scripts are listed in the order you run them.

| File | What it does |
|---|---|
| `unzip.py` | Extracts the plot summaries and metadata from the corpus archive |
| `ingest.py` | Cleans the text, creates the four tables, and loads the movies and evaluation questions |
| `build_index.py` | Chunks, embeds, and builds the FAISS and BM25 indexes |
| `movie_rag.py` | Shared code: the embedding model, the searches, the prompt and the LLM call |
| `ask.py` | Command-line question answering, for the demo |
| `app.py` | The same in a web page (Streamlit), with the work behind each answer |
| `measure_retrieval.py`, `measure_speed.py`, `measure_answers.py` | The evaluation |
| `evaluation.ipynb` | Draws the report's figures from the measurement results |
| `data/` | Committed: the corpus archive, the evaluation questions and our results. Generated and gitignored: the extracted corpus, the database and the indexes. |
| `plots/` | Figures for the report, as PNG and PDF |
| `docs/` | Our proposal; the report and slides go here too |
| `CLAUDE.md` | The project brief for Claude Code, the AI coding assistant we used ([Credits](#credits)) |

## Troubleshooting

<details>
<summary><b>"Could not set lock on file … movies.duckdb"</b></summary>

Only one program can write to the database at a time, and while one has it open for writing, no other can open it at all. Close the DuckDB command-line tool, or open it read-only with `duckdb -readonly data/movies.duckdb`, and don't run two pipeline scripts at once.

</details>

<details>
<summary><b><code>ask.py</code> prints a prompt instead of an answer</b></summary>

Either `LLM_BASE_URL` isn't set (echo mode), or the request failed. The last line gives the reason: HTTP 401 means a wrong key, 404 a wrong URL or model name, and 429 that the provider is rate-limiting you. `measure_answers.py` pauses 2 seconds between questions to avoid 429s.

</details>

<details>
<summary><b>"No flat.faiss … in data/" or "The index files don't match movies.duckdb"</b></summary>

The indexes are missing or were built from a different database. Run `python build_index.py`.

</details>

<details>
<summary><b><code>build_index.py</code> stopped partway, or ran out of GPU memory</b></summary>

Run it again: it saves every 2,048 chunks and resumes. If the GPU runs out of memory, lower `EMBED_BATCH` (64 by default, which fits in 8 GB) in `build_index.py`.

</details>

<details>
<summary><b>The embedding model won't download</b></summary>

Open [google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) on Hugging Face and accept its terms if it asks, then log in with `hf auth login` and run the script again.

</details>

<details>
<summary><b><code>measure_answers.py</code> says answers.csv already exists</b></summary>

That file holds the team's grades, so the script won't overwrite it. Rename it, then run the script again.

</details>

## Credits

- **Team:** Brian Hockett, Vinith Jayamani and Aidan Mayhue, for DS4221 Advanced Databases at UVA, Fall 2026 ([project description](https://researcher111.github.io/AdvanceDatabase/project.html)).
- **Starting point:** Lab 9 (microvector) and Lab 10 (micro_rag) from [researcher111/AdvanceDatabase](https://github.com/researcher111/AdvanceDatabase). Our pipeline keeps Lab 10's stages and function boundaries.
- **Partner team:** Mason and Ian wrote questions `p1`–`p10`.
- **Corpus:** the [CMU Movie Summary Corpus](http://www.cs.cmu.edu/~ark/personas/), released under a Creative Commons Attribution-ShareAlike license. David Bamman, Brendan O'Connor and Noah A. Smith, "Learning Latent Personas of Film Characters," ACL 2013.
- **AI assistance:** as the course allows with attribution, we wrote parts of the code and documentation with help from [Claude Code](https://claude.com/claude-code), Anthropic's AI coding assistant. `CLAUDE.md` is the project brief it worked from. The evaluation questions were written by people who read the summaries, as the project requires.
