"""Ask the movie RAG a question from the command line and print a cited answer.

Reads:
    data/movies.duckdb      chunks and documents tables
    data/ivf.faiss          the IVF index, plus chunk_ids.json and bm25.pkl (loaded by movie_rag.Retriever)

and writes nothing.

For each question it prints the retrieved chunks, the movies the answer
cites, and the answer. The LLM settings (LLM_BASE_URL, LLM_API_KEY and
LLM_MODEL) come from .env. Without them, or if the LLM doesn't respond, it
prints the prompt instead, so you can still see what retrieval found.

Give it a question to answer that one and exit. Give it none to keep asking
until you enter a blank line. Loading the model and indexes takes about
15-20 seconds, so use the second way for the demo.

Run after build_index.py:
    python ask.py "In Jaws, how do they kill the shark?"
    python ask.py
"""

# Imports
from movie_rag import Retriever, answer
import time
import sys
import os


# Main function
def main():
    # Load the model and indexes, then run one practice search. The GPU's first search is
    # about a second slower than the rest, so the demo audience never waits for it.
    start = time.perf_counter()
    retriever = Retriever()
    retriever.retrieve("warm-up question", 1)
    print(f"Loaded the model and the indexes in {time.perf_counter() - start:.1f} s")

    # Say which LLM will answer, so a missing setting shows up before the first question.
    if os.environ.get("LLM_BASE_URL"):
        print(f"Answers from {os.environ.get('LLM_MODEL') or 'the default model'} at {os.environ['LLM_BASE_URL']}")
    else:
        print("No LLM_BASE_URL in .env or the shell: echo mode prints the prompt instead of an answer")

    # If a question was given on the command line, answer it and exit.
    if len(sys.argv) > 1:
        print(answer(" ".join(sys.argv[1:]), retriever))
        return

    # Otherwise keep asking until the user enters a blank line.
    while question := input("\nQuestion (blank line to quit): ").strip():
        start = time.perf_counter()
        print(answer(question, retriever))
        print(f"({time.perf_counter() - start:.2f} s)")


# Run the main function if this script is executed directly.
if __name__ == "__main__":
    main()
