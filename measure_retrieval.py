"""Measure how well each kind of search finds the right movies, on our questions and the partner team's.

Reads:
    data/movies.duckdb                  eval_questions, chunks and documents tables
    data/flat.faiss, data/ivf.faiss     both FAISS indexes (loaded by movie_rag.Retriever)
    data/chunk_ids.json, data/bm25.pkl  the chunk_id list and the BM25 index

and writes:
    data/retrieval_results.csv          recall@5, MRR and questions found, per question set and run
    data/retrieval_by_question.csv      for each question and run, the rank of the first correct movie

There are five runs. Vector search runs on each FAISS index, BM25 keyword
search runs once, and hybrid search runs on each index. Flat is the exact
index, which compares the question with every chunk. IVF groups the chunks
into clusters and searches only the closest few, so it is faster but can miss
some. Hybrid search merges the vector and BM25 rankings with reciprocal rank
fusion (RRF).

Each run takes the TOP_K chunks the LLM would get and turns them into a list
of movies, best first, with each movie listed once. Both scores compare those
movies with the question's relevant_doc_ids:
    recall@5    the share of the question's correct movies that the search found
    MRR         the average of 1 / (rank of the first correct movie), counting 0 when none was found
Questions whose q_id starts with "p" are the partner team's, and they get their own rows.

The database is only read. A re-run overwrites both CSV files.

Run after build_index.py:
    python measure_retrieval.py
"""

# Imports
from movie_rag import DATA, DB_PATH, TOP_K, Retriever, load_model
import pandas as pd
import duckdb

# Data paths
SUMMARY_CSV = DATA / "retrieval_results.csv"
BY_QUESTION_CSV = DATA / "retrieval_by_question.csv"

# The runs to compare, as (name, search mode, FAISS index). BM25 doesn't use FAISS, so it just borrows the IVF Retriever.
RUNS = [
    ("vector-Flat", "vector", "flat"),
    ("vector-IVF", "vector", "ivf"),
    ("BM25", "keyword", "ivf"),
    ("hybrid-Flat", "hybrid", "flat"),
    ("hybrid-IVF", "hybrid", "ivf"),
]
RECALL = f"recall_at_{TOP_K}"                   # name of the recall column, e.g. recall_at_5


# Function to load the evaluation questions
def load_questions(con):
    """Return eval_questions as a DataFrame, with a question_set column of "ours" or "partner".

    The partner team's questions are the ones whose q_id starts with "p". If
    the table is empty, the script stops with a message, because there is
    nothing to measure.
    """
    questions_df = con.execute("SELECT q_id, question, relevant_doc_ids FROM eval_questions ORDER BY q_id").df()
    if questions_df.empty:
        raise SystemExit("eval_questions is empty; write data/eval_questions.jsonl, then run ingest.py")
    questions_df["question_set"] = ["partner" if q_id.startswith("p") else "ours" for q_id in questions_df["q_id"]]
    return questions_df


# Function to score one question's retrieved chunks
def score(retrieved, relevant_doc_ids):
    """Return recall, reciprocal rank and rank for one question, counting movies rather than chunks.

    First the chunks become a list of movies, best first, with each movie
    listed once. So a movie with two chunks in the top 5 counts once. rank is
    where the first correct movie appears in that list, or None if no correct
    movie was found. The reciprocal rank is 1 / rank, or 0 when rank is None.
    Example: movies [1173339, 74830, 3556701], relevant [74830] -> recall 1.0, reciprocal rank 0.5, rank 2
    """
    movies = list(dict.fromkeys(c["doc_id"] for c in retrieved))
    relevant = {int(doc_id) for doc_id in relevant_doc_ids}
    found = [movie for movie in movies if movie in relevant]
    rank = movies.index(found[0]) + 1 if found else None
    return {"recall": len(found) / len(relevant), "reciprocal_rank": 1 / rank if rank else 0.0, "rank": rank}


# Function to run every question through every run
def evaluate(retrievers, questions_df):
    """Return a DataFrame with one row per question and run, holding its recall, reciprocal rank and rank."""
    rows = []
    for name, mode, index in RUNS:
        for q in questions_df.itertuples():
            retrieved = retrievers[index].retrieve(q.question, TOP_K, mode)
            rows.append({"q_id": q.q_id, "question_set": q.question_set, "question": q.question, "run": name,
                         **score(retrieved, q.relevant_doc_ids)})
        print(f"  {name:<12} {len(questions_df)} questions")
    return pd.DataFrame(rows)


# Function to summarize each run
def summarize(results_df):
    """Return one row per question set and run, with its average recall, its MRR and how many questions it found.

    A question counts as found when at least one correct movie is in its top
    chunks. A question set with no questions, such as no partner questions yet,
    is left out.
    """
    rows = []
    for question_set in ["ours", "partner"]:
        set_df = results_df[results_df["question_set"] == question_set]
        if set_df.empty:
            continue
        for name, _, _ in RUNS:
            run_df = set_df[set_df["run"] == name]
            rows.append({"question_set": question_set, "run": name, "n_questions": len(run_df),
                         RECALL: round(run_df["recall"].mean(), 3), "mrr": round(run_df["reciprocal_rank"].mean(), 3),
                         "n_found": int(run_df["rank"].notna().sum())})
    return pd.DataFrame(rows)


# Main function
def main():
    # Load the questions first. If the table is empty, the script stops before the slow model loading.
    con = duckdb.connect(DB_PATH, read_only = True)
    questions_df = load_questions(con)
    con.close()
    n_partner = int((questions_df["question_set"] == "partner").sum())
    print(f"{len(questions_df)} questions: {len(questions_df) - n_partner} ours, {n_partner} partner")

    # Load the embedding model once and share it between a Retriever for each FAISS index.
    model = load_model()
    retrievers = {index: Retriever(index, model) for index in ["flat", "ivf"]}
    print(f"\n{len(RUNS)} runs, {TOP_K} chunks per question:")
    results_df = evaluate(retrievers, questions_df)

    # Save the summary table, which has one row per question set and run.
    summary_df = summarize(results_df)
    summary_df.to_csv(SUMMARY_CSV, index = False)

    # Save a second table with one row per question and one column per run. Each cell holds
    # the rank of the first correct movie, or stays blank if the run found none.
    ranks_df = results_df.pivot(index = ["q_id", "question_set", "question"], columns = "run", values = "rank")
    ranks_df = ranks_df[[name for name, _, _ in RUNS]].astype("Int64").reset_index()
    ranks_df.to_csv(BY_QUESTION_CSV, index = False)

    # Print the summary as a table.
    print(f"\n{'Set':<9} {'Run':<12} {f'Recall@{TOP_K}':>9} {'MRR':>6} {'Found':>7}")
    for _, row in summary_df.iterrows():
        print(f"{row['question_set']:<9} {row['run']:<12} {row[RECALL]:>9.3f} {row['mrr']:>6.3f} "
              f"{f'{row.n_found}/{row.n_questions}':>7}")
    print(f"\nWrote {SUMMARY_CSV.name} and {BY_QUESTION_CSV.name}")


# Run the main function if this script is executed directly.
if __name__ == "__main__":
    main()
