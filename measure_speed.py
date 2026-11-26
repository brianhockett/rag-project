"""Measure how fast each search is, and how much accuracy IVF gives up for its speed.

Reads:
    data/movies.duckdb                  eval_questions, chunks and documents tables
    data/flat.faiss, data/ivf.faiss     both FAISS indexes (loaded by movie_rag.Retriever)
    data/chunk_ids.json, data/bm25.pkl  the chunk_id list and the BM25 index

and writes:
    data/nprobe_sweep.csv               for each nprobe value: ANN recall@5, ms per query and queries per second
    data/query_speed.csv                for each search run: ms per query and queries per second

IVF groups the chunk vectors into clusters (about 1,200 for the full corpus)
and searches only the nprobe clusters closest to the question. Checking more
clusters is slower but misses fewer chunks. The sweep tries several nprobe
values. For each one, ANN recall@5 is the share of the exact top 5 chunks
(from the Flat index, which checks every vector) that IVF also returns. It
needs no answer labels, because it measures how close IVF gets to the exact
search, not whether the chunks are right.

The test queries are the evaluation questions, ours and the partner team's.
The sweep times FAISS alone. query_speed.csv times whole searches the way
ask.py runs them, including embedding the question and looking up the chunks
in DuckDB. Every timing runs one question at a time, skips one warm-up search
and averages over several passes. Index build times are in
data/build_times.json, written by build_index.py.

The database is only read. A re-run overwrites both CSV files.

Run after build_index.py:
    python measure_speed.py
"""

# Imports
from movie_rag import DATA, DB_PATH, NPROBE, TOP_K, Retriever, embed_query, load_model
from measure_retrieval import RUNS, load_questions
import pandas as pd
import numpy as np
import duckdb
import time

# Data paths
SWEEP_CSV = DATA / "nprobe_sweep.csv"
SPEED_CSV = DATA / "query_speed.csv"

# Sweep and timing settings
NPROBES = [1, 2, 4, 8, 16, 32, 64, 128]         # nprobe values to try (IVF clusters checked per search)
FAISS_PASSES = 20                               # times through the questions when timing FAISS alone, which is fast
RETRIEVE_PASSES = 3                             # times through the questions for full searches (fewer, because BM25 is slow)
ANN_RECALL = f"ann_recall_at_{TOP_K}"           # name of the ANN recall column, e.g. ann_recall_at_5


# Function to time single-query searches
def time_searches(search, queries, passes):
    """Return the average milliseconds per call of search(query), over all queries and passes.

    It runs search once before starting the clock, because the first search is
    slower while things warm up.
    """
    search(queries[0])
    start = time.perf_counter()
    for _ in range(passes):
        for query in queries:
            search(query)
    return (time.perf_counter() - start) * 1000 / (passes * len(queries))


# Function to sweep nprobe
def sweep_nprobe(flat, ivf, vectors):
    """Return one row for Flat and one per nprobe value, with ANN recall, ms per query and queries per second.

    vectors holds one embedded question per row. Only the FAISS search is
    timed, so the rows compare the indexes and leave out embedding the question.
    Example: an ANN recall of 0.9 means IVF returned 9 of every 10 chunks in the exact top 5.
    """
    # Find the exact top 5 chunks for every question, so IVF's results can be compared with them. Then time Flat.
    _, exact_ids = flat.search(vectors, TOP_K)
    flat_ms = time_searches(lambda vector: flat.search(vector[None], TOP_K), vectors, FAISS_PASSES)
    rows = [{"index": "Flat", "nprobe": None, ANN_RECALL: 1.0,
             "ms_per_query": round(flat_ms, 3), "queries_per_second": round(1000 / flat_ms)}]

    # Try each nprobe value. Skip values above the number of clusters, which only happens with a small test index.
    for nprobe in [n for n in NPROBES if n <= ivf.nlist]:
        ivf.nprobe = nprobe
        _, ivf_ids = ivf.search(vectors, TOP_K)
        recall = np.mean([len(set(found) & set(exact)) / TOP_K for found, exact in zip(ivf_ids, exact_ids)])
        ms = time_searches(lambda vector: ivf.search(vector[None], TOP_K), vectors, FAISS_PASSES)
        rows.append({"index": "IVF", "nprobe": nprobe, ANN_RECALL: round(float(recall), 3),
                     "ms_per_query": round(ms, 3), "queries_per_second": round(1000 / ms)})
    ivf.nprobe = NPROBE                         # put back the setting ask.py uses

    # Int64 keeps nprobe a whole number while allowing a blank in the Flat row.
    sweep_df = pd.DataFrame(rows)
    sweep_df["nprobe"] = sweep_df["nprobe"].astype("Int64")
    return sweep_df


# Function to time each search run end to end
def time_runs(retrievers, questions):
    """Return ms per query and queries per second for each run in RUNS.

    These are whole searches, as ask.py runs them, so the time includes
    embedding the question and looking up the chunks in DuckDB.
    """
    rows = []
    for name, mode, index in RUNS:
        ms = time_searches(lambda question: retrievers[index].retrieve(question, TOP_K, mode), questions, RETRIEVE_PASSES)
        rows.append({"run": name, "ms_per_query": round(ms, 1), "queries_per_second": round(1000 / ms, 1)})
        print(f"  {name:<12} {ms:7.1f} ms")
    return pd.DataFrame(rows)


# Main function
def main():
    # Use the evaluation questions as the test queries.
    con = duckdb.connect(DB_PATH, read_only = True)
    questions = load_questions(con)["question"].tolist()
    con.close()

    # Load the embedding model once and share it between a Retriever for each FAISS index.
    # The IVF one starts at the NPROBE setting from movie_rag.py.
    model = load_model()
    retrievers = {index: Retriever(index, model) for index in ["flat", "ivf"]}
    ivf = retrievers["ivf"].index
    print(f"{len(questions)} questions; IVF index of {ivf.ntotal:,} vectors in {ivf.nlist:,} lists")

    # Embed every question once, then run the nprobe sweep on FAISS alone.
    vectors = np.vstack([embed_query(model, question) for question in questions])
    sweep_df = sweep_nprobe(retrievers["flat"].index, ivf, vectors)
    sweep_df.to_csv(SWEEP_CSV, index = False)

    # Print the sweep, marking the nprobe value that movie_rag.py uses now.
    print(f"\n{'Index':<6} {'nprobe':>6} {f'ANN recall@{TOP_K}':>14} {'ms/query':>9} {'queries/s':>10}")
    for _, row in sweep_df.iterrows():
        nprobe = "-" if pd.isna(row["nprobe"]) else row["nprobe"]
        marker = "   <- NPROBE now" if nprobe == NPROBE else ""
        print(f"{row['index']:<6} {nprobe:>6} {row[ANN_RECALL]:>14.3f} {row['ms_per_query']:>9.3f} "
              f"{row['queries_per_second']:>10,}{marker}")

    # Time whole searches, the way ask.py runs them.
    print(f"\nFull searches, {RETRIEVE_PASSES} passes over the questions:")
    speed_df = time_runs(retrievers, questions)
    speed_df.to_csv(SPEED_CSV, index = False)

    # Print how fast each run is.
    print(f"\n{'Run':<12} {'ms/query':>9} {'queries/s':>10}")
    for _, row in speed_df.iterrows():
        print(f"{row['run']:<12} {row['ms_per_query']:>9.1f} {row['queries_per_second']:>10.1f}")
    print(f"\nWrote {SWEEP_CSV.name} and {SPEED_CSV.name}")


# Run the main function if this script is executed directly.
if __name__ == "__main__":
    main()
