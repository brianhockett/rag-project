# DS4221 Movie RAG

Ask a question about a movie's plot and get an answer that cites the movies it came from.
The system searches 42,204 Wikipedia plot summaries from the
[CMU Movie Summary Corpus](http://www.cs.cmu.edu/~ark/personas/), picks the 5 most relevant
passages, and gives them to an LLM to answer.

Final project for DS4221 Advanced Databases (UVA, Fall 2026), by Brian Hockett, Vinith Jayamani and Aidan Mayhue.

## Setup

You need Python 3.13. A GPU is optional, but building the index without one is much slower.

```bash
python3 -m venv .venv-rag
source .venv-rag/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then put your LLM API key in .env
```

`.env` chooses the LLM. Any OpenAI-compatible endpoint works: the course endpoint, a local
model server such as Ollama, or NVIDIA's API as in `.env.example`.

## Build and ask

Run these once, in this order, from the repo root:

```bash
python unzip.py         # extract the corpus from data/MovieSummaries.tar.gz
python ingest.py        # load the movies into data/movies.duckdb
python build_index.py   # chunk, embed and index: about 25 min on a laptop GPU, and it resumes if stopped
```

Then ask questions:

```bash
python ask.py "In Jaws, how do they kill the shark?"   # answer one question
python ask.py                                          # keep asking until you enter a blank line
```

Each answer shows the 5 retrieved chunks, the movies the answer cites, and the answer itself.
Without an LLM in `.env`, `ask.py` prints the prompt it would have sent instead.

To ask in a browser instead, run `app.py`. It shows the same answer plus the work behind it, and
lets you switch between search methods. Streamlit isn't in `requirements.txt`, so install it first:

```bash
pip install streamlit
streamlit run app.py    # then open http://localhost:8501
```

If a script can't open the database, close the DuckDB command-line tool, or open it with `duckdb -readonly`.

## Evaluate

```bash
python measure_retrieval.py   # recall@5 and MRR for each search method
python measure_speed.py       # IVF speed against accuracy, and queries per second
python measure_answers.py     # the LLM's answer to every question, for the team to grade
```

Each script saves its results as CSV files in `data/`. Then open `evaluation.ipynb` with the
`.venv-rag` kernel and choose *Run All* to draw the figures into `plots/`.

The evaluation questions are in `data/eval_questions.jsonl`: 25 written by us and 10 by our
partner team (their IDs start with `p`).

## What's in the repo

| File | What it does |
|---|---|
| `movie_rag.py` | Shared code: the embedding model, the searches (vector, BM25 keyword and hybrid), the prompt and the LLM call |
| `unzip.py`, `ingest.py`, `build_index.py` | Build the database and the search indexes |
| `ask.py` | Ask questions from the command line |
| `app.py` | Ask questions in a web page (Streamlit), with the retrieved chunks, scores and prompt |
| `measure_*.py`, `evaluation.ipynb` | Measure the system and plot the results |
| `data/` | The corpus archive and the evaluation questions. Everything else in it is generated. |
| `plots/` | Figures for the report |
| `docs/proposal.pdf` | Our project proposal |
