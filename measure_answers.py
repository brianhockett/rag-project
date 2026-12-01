"""Run every evaluation question through the full system and save the answers for the team to grade.

Reads:
    data/movies.duckdb      eval_questions, chunks and documents tables
    data/ivf.faiss          the IVF index, plus chunk_ids.json and bm25.pkl (loaded by movie_rag.Retriever)

and writes:
    data/answers.csv        one row per question, with the columns listed below

Each question goes through the same steps as ask.py: hybrid search on the IVF
index, the top TOP_K chunks, the prompt from movie_rag.build_prompt(), and the
LLM set in .env. The sheet has these columns:
    q_id, question                  which question it is (q_ids starting with "p" are the partner team's)
    correct_movies                  the movies the question's author marked as correct
    retrieved_movies                the movies the search found, best first
    recall_at_5, reciprocal_rank    how well the search did on this question
    cited_movies                    the movies the LLM said its answer used
    answer                          the LLM's answer, without its "Cited:" line
    accuracy_score                  left blank for a grader: 1-10, how correct and complete the answer is
    compliance_score                left blank for a grader: 1-10, how well the answer follows the prompt:
                                    it uses only the sources, cites them, and says what's missing when
                                    they don't cover the question
    total_score                     left blank for a grader: accuracy_score + compliance_score, 2-20
    explanation                     left blank for a grader: the reasons for the scores

Accuracy and compliance are scored separately because an answer can be right
without following the prompt, when the LLM answers from its own knowledge
instead of the sources. The failure analysis is written from the low scores.

Takes about two minutes for 35 questions, most of it pauses between questions
so NVIDIA's rate limit isn't hit.

Needs LLM_BASE_URL, LLM_API_KEY and LLM_MODEL in .env. If answers.csv already
exists, the script stops instead of overwriting it, because the file may
already hold the team's grades. Rename or delete it to make a new one.

Run after build_index.py:
    python measure_answers.py
"""

# Imports
from movie_rag import DATA, DB_PATH, TOP_K, Retriever, build_prompt, chat, parse_reply
from measure_retrieval import RECALL, load_questions, score
import pandas as pd
import duckdb
import time
import os

# Data paths
ANSWERS_CSV = DATA / "answers.csv"

# The same search ask.py uses: hybrid, on the IVF index that Retriever loads by default
MODE = "hybrid"

# Seconds to wait between questions. NVIDIA's free API refuses requests that come
# too fast (HTTP 429 "Too Many Requests"), which would stop the run partway through.
PAUSE_SECONDS = 2


# Function to turn a list of movies into one line of text for the sheet
def describe_movies(movies):
    """Return the movies as one string, "Title (year) [doc_id]", separated by semicolons.

    movies is a list of (doc_id, title, year) tuples. year is None when the
    movie has no release date.
    Example: [(74830, "Jaws", "1975")] -> "Jaws (1975) [74830]"
    """
    return "; ".join(f"{title} ({year or 'no date'}) [{doc_id}]" for doc_id, title, year in movies)


# Main function
def main():
    # Stop before loading anything slow if answers.csv already exists or no LLM is set up.
    if ANSWERS_CSV.exists():
        raise SystemExit(f"{ANSWERS_CSV.name} already exists and may hold the team's grades; "
                         f"rename or delete it to make a new one")
    if not os.environ.get("LLM_BASE_URL"):
        raise SystemExit("Put LLM_BASE_URL, LLM_API_KEY and LLM_MODEL in .env first (copy .env.example): answers need the LLM")

    # Load the questions, and the title and year of every movie marked as a correct answer.
    con = duckdb.connect(DB_PATH, read_only = True)
    questions_df = load_questions(con)
    titles = {row[0]: row for row in con.execute("""
        SELECT doc_id, title, left(release_date, 4)
        FROM documents
        WHERE doc_id IN (SELECT unnest(relevant_doc_ids) FROM eval_questions)
    """).fetchall()}
    con.close()

    retriever = Retriever()
    print(f"Answering {len(questions_df)} questions with {os.environ.get('LLM_MODEL') or 'the default model'}:")
    rows = []
    for q in questions_df.itertuples():
        retrieved = retriever.retrieve(q.question, TOP_K, MODE)

        # Ask the LLM. If a request fails, stop the whole run, so the sheet never mixes answers with errors.
        start = time.perf_counter()
        try:
            reply = chat(build_prompt(q.question, retrieved))
        except RuntimeError as e:
            raise SystemExit(f"{q.q_id}: {e}")
        seconds = time.perf_counter() - start

        # List each retrieved movie once, best first. These are the movies the LLM was shown.
        retrieved_movies = list(dict.fromkeys((c["doc_id"], c["title"], c["year"]) for c in retrieved))
        metrics = score(retrieved, q.relevant_doc_ids)

        # Split the reply into the movies it cites and the answer itself. A cited doc_id
        # that wasn't among the retrieved movies is one the LLM made up, so the sheet says so.
        cited, answer_text = parse_reply(reply)
        shown = {movie[0]: movie for movie in retrieved_movies}
        cited_movies = "; ".join(describe_movies([shown[doc_id]]) if doc_id in shown else f"[{doc_id}] was not retrieved"
                                 for doc_id in cited)

        rows.append({"q_id": q.q_id, "question": q.question,
                     "correct_movies": describe_movies([titles[int(doc_id)] for doc_id in q.relevant_doc_ids]),
                     "retrieved_movies": describe_movies(retrieved_movies),
                     RECALL: round(metrics["recall"], 3), "reciprocal_rank": round(metrics["reciprocal_rank"], 3),
                     "cited_movies": cited_movies or "(none)", "answer": answer_text,
                     "accuracy_score": "", "compliance_score": "", "total_score": "", "explanation": ""})
        print(f"  {q.q_id:<4} {seconds:5.1f} s   recall {metrics['recall']:.2f}")

        # Wait before the next question, so NVIDIA doesn't refuse requests for coming too fast.
        time.sleep(PAUSE_SECONDS)

    # The utf-8-sig encoding lets Excel show accents and curly quotes (like O’Hare) correctly.
    pd.DataFrame(rows).to_csv(ANSWERS_CSV, index = False, encoding = "utf-8-sig")
    print(f"\nWrote {len(rows)} answers to {ANSWERS_CSV.name}")
    print("Next, fill in accuracy_score and compliance_score (1-10), total_score and explanation for each row")


# Run the main function if this script is executed directly.
if __name__ == "__main__":
    main()
