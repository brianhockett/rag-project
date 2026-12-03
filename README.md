# DS4221 Movie RAG

A retrieval-augmented generation (RAG) system that answers questions about movie plots and cites the movies its answers come from. It searches 42,204 Wikipedia plot summaries from the [CMU Movie Summary Corpus](http://www.cs.cmu.edu/~ark/personas/) with a FAISS vector index and BM25 keyword search, then has a language model answer from the five best passages only.

Final project for DS4221 Advanced Databases (University of Virginia, Fall 2026) by Brian Hockett, Vinith Jayamani and Aidan Mayhue. See the [project description](https://researcher111.github.io/AdvanceDatabase/project.html).

```text
$ python ask.py "In Jaws, how do they kill the shark?"
5 Chunks Retrieved:
1173339:v1:tok256:4: Jaws 3-D - Chunk 4
74830:v1:tok256:3:   Jaws - Chunk 3
...

Document(s) Cited for Answer:
1173339: Jaws 3-D
74830:   Jaws

Answer:
In Jaws, the shark is killed when Brody shoots a pressurized scuba tank … causing the tank to
explode and blow the shark to pieces.
```

## How it works

1. `unzip.py` extracts the corpus from the archive committed in `data/`.
2. `ingest.py` cleans the summaries and loads them into a local DuckDB database, `data/movies.duckdb`, with four tables: `documents`, `chunks`, `embeddings` and `eval_questions`.
3. `build_index.py` splits each summary into chunks of at most 256 tokens, embeds them with Google's EmbeddingGemma 2, and builds three indexes: a FAISS IVF index, which the system uses, an exact FAISS Flat index as the brute-force baseline, and a BM25 keyword index.
4. For each question, `movie_rag.py` runs vector and keyword search, merges the two rankings with reciprocal rank fusion, and sends the five best chunks to a language model, which answers from them and cites each movie by its Wikipedia page ID.
5. `ask.py` (command line) and `app.py` (a Streamlit page) answer questions. The `measure_*.py` scripts and `evaluation.ipynb` produce the evaluation.

`data/` holds the corpus archive, the 35 evaluation questions and our measured results, `plots/` the figures, and `docs/` the proposal and the report. The database and index files are rebuilt by the scripts, so they aren't in git.

The report, [`docs/final_report.pdf`](docs/final_report.pdf), describes the architecture, the database schema and the design decisions in detail, along with the full evaluation.

## Reproducing the project

Run every command from the repository root, with the virtual environment from step 2 activated. A full run takes about 40 minutes on a laptop with an NVIDIA GPU, most of it the embedding in step 5.

### 1. Check what you need

- **Python 3.13.**
- **About 10 GB of free disk:** 6.5 GB of Python packages, about 1.5 GB for the embedding model and about 1 GB for the database and indexes.
- **An NVIDIA GPU**, strongly recommended. With one, step 5 takes about 30 minutes; on a CPU alone it takes much longer.

### 2. Get the code and install the packages

```bash
git clone https://github.com/brianhockett/rag-project.git
cd rag-project
python3.13 -m venv .venv-rag
source .venv-rag/bin/activate          # Windows: .venv-rag\Scripts\activate
pip install -r requirements.txt
```

### 3. Get an API key for the language model

Answers come from `nvidia/nemotron-3.5-lightning-30b-a3b` through NVIDIA's free API.

1. Go to [build.nvidia.com](https://build.nvidia.com) and sign in, or create a free NVIDIA account.
2. Open any model's page, choose **Get API Key**, then generate a key and copy it. It starts with `nvapi-`.
3. Copy the settings template and put your key in it:

   ```bash
   cp .env.example .env
   ```

   ```ini
   LLM_BASE_URL=https://integrate.api.nvidia.com/v1
   LLM_API_KEY=nvapi-your-key
   LLM_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b
   ```

`.env` is gitignored, so the key stays on your machine. Any OpenAI-compatible endpoint can replace NVIDIA's, such as a local Ollama server (`LLM_BASE_URL=http://localhost:11434/v1`, with no key). Without `LLM_BASE_URL`, the scripts print the prompt they would have sent instead of an answer, so retrieval still works.

### 4. Build the database

```bash
python unzip.py                        # extract the plot summaries and metadata (seconds)
python ingest.py                       # load 42,204 movies and the evaluation questions (about 1 minute)
```

### 5. Build the indexes

```bash
python build_index.py                  # chunk, embed and index 90,207 chunks (about 30 minutes on a GPU)
```

The script saves its progress as it goes. If it stops, run it again and it picks up where it left off.

### 6. Ask questions

```bash
python ask.py "In Jaws, how do they kill the shark?"   # answer one question
python ask.py                                          # keep asking until you enter a blank line
streamlit run app.py                                   # a web page at http://localhost:8501
```

The first answer takes about 30 seconds while the model and indexes load, and later answers take a few seconds. Each answer lists the five retrieved chunks, the movies it cites and the answer itself.

### 7. Reproduce the evaluation

```bash
python measure_retrieval.py            # recall@5 and MRR for each search configuration (about 1 minute)
python measure_speed.py                # search speed and IVF's speed-accuracy trade-off (about 3 minutes)
python measure_answers.py              # the system's answer to every question, for grading (about 2 minutes)
```

Then open `evaluation.ipynb` in VS Code or Jupyter, select the `.venv-rag` kernel and choose **Run All** to draw the figures in `plots/`.

The scripts write their results to `data/`, where our committed copies let you compare your run with ours. `measure_answers.py` won't overwrite `data/answers.csv`, which holds the team's grades, so rename that file first to make a new one. Retrieval results match ours closely, and timings depend on the hardware.

## Results

We evaluated the system on 35 questions, 25 of ours and 10 from a partner team, each written by someone who had read the summary behind it. For each question we checked whether the right movie was among the five retrieved chunks (recall@5 and MRR), timed the search, and graded the answer by hand. In brief:

- **Plot questions work well.** When a question names a movie or one of its characters, the system usually retrieves that movie and answers from its summary.
- **Identification questions are the weak spot.** When a question describes a plot and asks which movie it is, the right movie is often missed. Keyword search does better on these than vector search.
- **The IVF index is several times faster than exact search** and finds most of the same chunks, losing only a little retrieval accuracy.
- **The three search methods perform about the same overall,** and hybrid search doesn't improve on the better of vector and keyword search alone.
- **Answers cite only what was retrieved,** but when retrieval misses the right movie, the model answers confidently about the wrong one instead of saying so.

The report has the full numbers, and `data/` holds the measurements behind them.

> **Note:** the language model runs at temperature 0, but a hosted model still doesn't return identical text every time, so your answers may be worded differently from those in `data/answers.csv`. Retrieval results don't change from run to run.

## Credits

- **Corpus:** the CMU Movie Summary Corpus, released under a Creative Commons Attribution-ShareAlike license. D. Bamman, B. O'Connor and N. A. Smith, "Learning Latent Personas of Film Characters," ACL 2013.
- **Starting point:** Labs 9 and 10 from [researcher111/AdvanceDatabase](https://github.com/researcher111/AdvanceDatabase).
- **Partner team:** Mason and Ian wrote evaluation questions `p1`–`p10`.
- **AI assistance:** we wrote parts of the code and documentation with help from [Claude Code](https://claude.com/claude-code), which also helped draft the report with the instructor's approval. `CLAUDE.md` is the brief it worked from. All 3 team members read the summaries and wrote our evaluation questions.
