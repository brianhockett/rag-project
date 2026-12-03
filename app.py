"""A web page for asking the movie RAG questions and seeing how each answer was made.

Reads:
    data/movies.duckdb          documents and chunks tables
    data/ivf.faiss              the IVF index (the default), plus chunk_ids.json and bm25.pkl
    data/flat.faiss             the exact index, loaded only when it's picked in the sidebar
    .streamlit/config.toml      the page's colors and fonts

and writes nothing.

It answers questions the way ask.py does, in a browser, and shows the work
behind each answer:
    the answer, and the movies it cites with links to their Wikipedia pages
    how long the search and the LLM took
    a table of the retrieved chunks: movie, place in the summary and score, and for
        hybrid search, where each chunk ranked in the vector and keyword searches
    each chunk's full text, with the words that matched the question in bold
    the exact prompt sent to the LLM, and its reply before it was split up
    the settings the answer was made with
The sidebar switches between hybrid, vector and keyword search, and between
the IVF (ANN) and Flat (Exact) indexes, so the comparisons in our report can be
shown live. It also has four example questions that aren't in the evaluation
set: two plot questions and two identification questions.

The model and the IVF index load once, when the page first opens (about 10 s),
and stay loaded for every question after that. If no LLM is set up in .env, or
a request fails, the page shows the prompt instead of an answer.

Run after build_index.py, from the repository root so Streamlit finds
.streamlit/config.toml, then open the address it prints (http://localhost:8501):
    streamlit run app.py
"""

# Imports
from movie_rag import MAX_TOKENS, MODEL_ID, N_CANDIDATES, NPROBE, RRF_K, TEMPERATURE, TOP_K, Retriever, build_prompt, chat, parse_reply, tokenize
from build_index import OVERLAP_TOKENS, WINDOW_TOKENS
from urllib.parse import urlparse
import streamlit as st
import pandas as pd
import threading
import time
import os
import re

# Search methods: the name movie_rag uses, then the label and description the sidebar shows.
# Hybrid comes first because it's the default, as in ask.py.
MODES = {
    "hybrid": ("Hybrid", "Runs both searches below and merges their rankings. The system's default."),
    "vector": ("Vector", "Finds the chunks closest in meaning to the question, even when they use other words."),
    "keyword": ("Keyword (BM25)", "Finds the chunks that contain the question's words. Rare words count for more."),
}

# Vector indexes: the name movie_rag uses, then the label the page shows.
# IVF is approximate nearest-neighbor (ANN) search, and Flat is exact, brute-force search.
INDEXES = {"ivf": "IVF (ANN)", "flat": "Flat (Exact)"}

# What the score column means for each search method, and how many decimals to show
SCORE_NAMES = {"hybrid": "RRF score", "vector": "Similarity", "keyword": "BM25 score"}
SCORE_FORMATS = {"hybrid": "%.4f", "vector": "%.3f", "keyword": "%.2f"}
SCORE_HELP = {
    "hybrid": f"Hybrid search runs a vector search and a BM25 keyword search, and each returns its top "
              f"{N_CANDIDATES} chunks. A chunk scores 1 / ({RRF_K} + rank) in each search it appears in, and the "
              f"two scores are added, so a chunk found by both searches ranks above every chunk found by only one. "
              f"Vector rank and BM25 rank show where each chunk placed in each search on its own. A dash means it "
              f"wasn't in that search's top {N_CANDIDATES}.",
    "vector": "Similarity is the cosine similarity between the question's vector and the chunk's vector. "
              "Higher means closer in meaning, and 1 is the most it can be.",
    "keyword": "The BM25 score is higher when the chunk contains more of the question's words. "
               "Rare words count for more than common ones.",
}

# Example questions of the two kinds the report evaluates, two of each, with a line saying what the kind is.
# None of them is in the evaluation set. Each was checked to retrieve the right movie first and get a
# correct answer that cites it, with the default settings.
EXAMPLES = {
    "Plot questions": ("Name a movie and ask about its plot.", [
        "In The Lion King, how does Scar become king?",
        "In Forrest Gump, how does Forrest become rich?",
    ]),
    "Identification questions": ("Describe a plot and ask which movie it is.", [
        "What movie is about a boy who befriends a stranded alien and helps him phone home?",
        "What movie is about a man who discovers his whole life is secretly being filmed as a television show?",
    ]),
}

# The page's middle column can be up to 1,100 px wide. Streamlit's centered layout caps it at 736 px,
# too narrow for the table of retrieved chunks, and its wide layout pads each side by 80 px and makes
# lines of text too long on a big screen. Streamlit has no setting for this, so one CSS rule raises the cap.
PAGE_WIDTH = 1100
PAGE_CSS = f"<style>[data-testid='stMainBlockContainer'] {{ max-width: {PAGE_WIDTH}px; }}</style>"

# Start of every Wikipedia link. Adding a doc_id gives that movie's page, the same link as documents.source.
WIKIPEDIA = "https://en.wikipedia.org/?curid="

# Characters that mean something in Markdown. Escaping them makes text show exactly as written.
MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|$<>~])")


# Function to load the model and the IVF index once and share them across questions
@st.cache_resource(show_spinner = "Loading the embedding model and the IVF index (about 10 s)...")
def load_system():
    """Return the IVF Retriever, a lock for searches, and counts for the sidebar, in one dict.

    Streamlit reruns this whole script every time someone clicks something.
    st.cache_resource makes this function run only once per server, so the
    model and indexes stay loaded, like in ask.py's keep-asking mode. The lock
    makes searches take turns if the page is open in two tabs, because the
    model and the DuckDB connections can't run two searches at once.
    Example: {"ivf": <Retriever>, "lock": <Lock>, "n_movies": 42204, "n_chunks": 90207, "nlist": 1201}
    """
    # Run one throwaway search first, as ask.py does. The GPU's first search is slow,
    # and this way the first real question doesn't have to wait for it.
    retriever = Retriever("ivf")
    retriever.retrieve("warm-up question", 1)
    n_movies = retriever.con.execute("SELECT count(*) FROM documents").fetchone()[0]
    return {"ivf": retriever, "lock": threading.Lock(), "n_movies": n_movies,
            "n_chunks": retriever.index.ntotal, "nlist": retriever.index.nlist}


# Function to load the Flat (Exact) index the first time someone picks it
@st.cache_resource(show_spinner = "Loading the Flat (Exact) index (a few seconds)...")
def load_flat_retriever(_model):
    """Return a Retriever on the Flat index that shares the embedding model already loaded.

    The underscore in _model tells Streamlit not to hash the model when it
    checks whether this function has already run.
    """
    return Retriever("flat", model = _model)


# Function to find where each chunk ranked in the two searches that hybrid search merges
def rank_in_each_search(retriever, question):
    """Return two dicts of chunk_id -> rank: one for the vector search and one for the BM25 search.

    Hybrid search merges these two top-N_CANDIDATES lists, so the two ranks
    show why a chunk made the final top 5. A chunk missing from a dict wasn't
    in that search's top N_CANDIDATES.
    Example: ({"74830:v1:tok256:3": 1, ...}, {"74830:v1:tok256:3": 4, ...})
    """
    vector = {chunk_id: rank for rank, (chunk_id, _) in enumerate(retriever.vector_search(question, N_CANDIDATES), start = 1)}
    keyword = {chunk_id: rank for rank, (chunk_id, _) in enumerate(retriever.keyword_search(question, N_CANDIDATES), start = 1)}
    return vector, keyword


# Function to look up each retrieved chunk's length and how many chunks its movie has
def chunk_details(con, retrieved):
    """Return chunk_id -> {n_tokens, n_chunks} for each retrieved chunk.

    n_chunks is how many chunks the movie's whole summary was split into, so
    the page can say "part 4 of 5".
    Example: {"74830:v1:tok256:3": {"n_tokens": 256, "n_chunks": 5}}
    """
    rows = con.execute("""
        SELECT c.chunk_id, c.n_tokens,
               (SELECT count(*) FROM chunks AS other WHERE other.doc_id = c.doc_id) AS n_chunks
        FROM chunks AS c
        WHERE c.chunk_id IN (SELECT unnest(?))
    """, [[c["chunk_id"] for c in retrieved]]).fetchall()
    return {chunk_id: {"n_tokens": n_tokens, "n_chunks": n_chunks} for chunk_id, n_tokens, n_chunks in rows}


# Function to answer one question and keep every piece of the work for the page to show
def ask(system, question, mode, index):
    """Search, build the prompt and ask the LLM, like movie_rag.answer(), but return every piece.

    mode is "hybrid", "vector" or "keyword". index is "ivf", "flat", or None
    for keyword search, which doesn't use a vector index. The dict that comes
    back holds the retrieved chunks and their details, the prompt, the reply
    and its split into cited doc_ids and answer text, an error message when
    there's no reply, and how long the search and the LLM took.
    """
    retriever = load_flat_retriever(system["ivf"].model) if index == "flat" else system["ivf"]
    result = {"question": question, "mode": mode, "index": index, "ranks": None, "reply": None,
              "cited": [], "answer": None, "other_titles": {}, "error": None, "llm_seconds": None}

    # Search while holding the lock, so two tabs never search at the same time. The extra
    # searches for the rank columns run after the timer stops, so the search time stays honest.
    with system["lock"]:
        start = time.perf_counter()
        result["retrieved"] = retriever.retrieve(question, TOP_K, mode)
        result["search_seconds"] = time.perf_counter() - start
        result["details"] = chunk_details(retriever.con, result["retrieved"])
        if mode == "hybrid":
            result["ranks"] = rank_in_each_search(retriever, question)
    result["prompt"] = build_prompt(question, result["retrieved"])

    # With no LLM set up, stop here. The page shows the prompt instead, like ask.py's echo mode.
    if not os.environ.get("LLM_BASE_URL"):
        result["error"] = "No LLM is set up (LLM_BASE_URL isn't in .env), so here is the prompt an LLM would get."
        return result

    # Ask the LLM. If the request fails, keep the reason, so the page can show it and the demo keeps going.
    start = time.perf_counter()
    try:
        result["reply"] = chat(result["prompt"])
    except RuntimeError as e:
        result["error"] = f"The LLM request failed, so here is the prompt instead. {e}"
    result["llm_seconds"] = time.perf_counter() - start
    if result["reply"] is None:
        return result

    # Split the reply into the cited doc_ids and the answer. A cited movie that wasn't
    # retrieved didn't come from the sources, so look up its title to show a warning.
    result["cited"], result["answer"] = parse_reply(result["reply"])
    retrieved_ids = {c["doc_id"] for c in result["retrieved"]}
    others = [doc_id for doc_id in result["cited"] if doc_id not in retrieved_ids]
    if others:
        with system["lock"]:
            result["other_titles"] = dict(retriever.con.execute(
                "SELECT doc_id, title FROM documents WHERE doc_id IN (SELECT unnest(?))", [others]).fetchall())
    return result


# Function to make text show exactly as written when Streamlit renders it as Markdown
def escape_markdown(text):
    """Return text with a backslash before every character Markdown would treat as formatting.

    Without this, a "$" in a summary starts a math formula and "*" starts italics.
    Example: "Costs $5 *each*" -> "Costs \\$5 \\*each\\*"
    """
    return MARKDOWN_SPECIAL.sub(r"\\\1", text)


# Function to bold the words in a chunk that match the question's keywords
def highlight(text, question_terms):
    """Return the chunk text as Markdown, with every word that matches a question term in bold.

    question_terms are the question's words after movie_rag.tokenize(), the
    same terms BM25 searches for. A word matches when tokenize() turns it into
    one of them, so "kills" matches "kill", and words like "the" never match.
    Example: "Brody kills the shark", {"kill", "shark"} -> "Brody **kills** the **shark**"
    """
    # Splitting on a captured group keeps the words at odd positions and the text between them at even ones.
    parts = re.split(r"(\w+)", text)
    for i, part in enumerate(parts):
        stems = tokenize(part) if i % 2 else []
        parts[i] = f"**{escape_markdown(part)}**" if stems and stems[0] in question_terms else escape_markdown(part)
    return "".join(parts)


# Function to describe the LLM the page is using, in one line
def describe_llm():
    """Return the LLM's model name and host, or None when no LLM is set up in .env.

    Example: "nvidia/nemotron-3.5-lightning-30b-a3b at integrate.api.nvidia.com"
    """
    base = os.environ.get("LLM_BASE_URL")
    if not base:
        return None
    return f"{os.environ.get('LLM_MODEL') or 'the default model'} at {urlparse(base).netloc or base}"


# Function to draw the sidebar and return the choices made in it
def draw_sidebar(system):
    """Draw the search settings, the example questions and facts about the system; return (mode, index, example).

    index is None for keyword search, which doesn't use a vector index.
    example is the question of the example button clicked on this run, or None.
    """
    index_captions = [
        f"Approximate nearest-neighbor search. The chunks are grouped into {system['nlist']:,} clusters, and it "
        f"searches only the {NPROBE} closest to the question, so it's fast but can miss a close chunk. The system's default.",
        f"Exact search. It compares the question with all {system['n_chunks']:,} chunks, so it always finds the "
        f"closest ones, but more slowly.",
    ]
    with st.sidebar:
        st.header("Search settings")
        mode = st.radio("Search method", list(MODES), format_func = lambda name: MODES[name][0],
                        captions = [description for _, description in MODES.values()])
        index = st.radio("Vector index", list(INDEXES), format_func = lambda name: INDEXES[name],
                         captions = index_captions, disabled = mode == "keyword",
                         help = "Keyword search doesn't use a vector index, so this only matters for the other two methods.")

        # One button per example, under a heading for its kind. Clicking one asks its question straight away.
        st.header("Example questions")
        example = None
        for kind, (description, questions) in EXAMPLES.items():
            st.markdown(f"**{kind}**")
            st.caption(description)
            for question in questions:
                if st.button(question, key = question, width = "stretch"):
                    example = question

        st.header("About the system")
        llm = describe_llm()
        st.markdown(f"- **Corpus:** {system['n_movies']:,} Wikipedia plot summaries from the CMU Movie Summary Corpus\n"
                    f"- **Chunks:** {system['n_chunks']:,}, each up to {WINDOW_TOKENS} tokens long, overlapping by {OVERLAP_TOKENS}\n"
                    f"- **Embedding model:** {MODEL_ID}\n"
                    f"- **Chunks per answer:** {TOP_K}\n"
                    + (f"- **LLM:** {llm}, temperature {TEMPERATURE}, replies up to {MAX_TOKENS:,} tokens" if llm
                       else "- **LLM:** none set up in .env, so the page shows the prompt instead of an answer"))
    return mode, None if mode == "keyword" else index, example


# Function to draw the title, a line about the system, and badges for the current settings
def show_header(system, mode, index):
    """Draw the page title and description, then one badge each for the search method, the index and the corpus.

    The badges show the sidebar's settings above the answer, so the audience
    of a demo can see which configuration is running.
    """
    st.title("Movie Plot Questions", icon = "🎬")
    st.markdown(f"Ask about the plot of a movie, or describe a plot to find the movie. The system searches "
                f"{system['n_movies']:,} Wikipedia plot summaries, gives the {TOP_K} most relevant passages to an "
                f"LLM, and shows the answer with the movies it used.")
    with st.container(horizontal = True):
        st.badge(f"{MODES[mode][0]} search", icon = ":material/manage_search:", color = "primary")
        st.badge(INDEXES[index] if index else "No vector index", icon = ":material/hub:", color = "primary")
        st.badge(f"{system['n_chunks']:,} chunks", icon = ":material/movie:", color = "gray")
        st.badge(f"Top {TOP_K} to the LLM", icon = ":material/format_list_numbered:", color = "gray")


# Function to draw the answer box and the four numbers under it
def show_answer(result):
    """Draw the question and the answer (or the prompt and the reason there's no answer), then timing and counts."""
    st.subheader("Answer", icon = ":material/chat:")
    with st.container(border = True):
        st.caption(f"**Question:** {escape_markdown(result['question'])}")
        if result["answer"] is not None:
            # Keep the LLM's own Markdown, such as lists, but stop "$" from starting a math formula.
            st.markdown(result["answer"].replace("$", "\\$"))
        else:
            st.warning(result["error"])
            st.code(result["prompt"], language = None, wrap_lines = True)

    n_movies = len({c["doc_id"] for c in result["retrieved"]})
    llm_time = "–" if result["llm_seconds"] is None else f"{result['llm_seconds']:.2f} s"
    columns = st.columns(4)
    columns[0].metric("Search time", f"{result['search_seconds']:.2f} s", border = True,
                      help = "Time to embed the question and find the top chunks")
    columns[1].metric("LLM time", llm_time, border = True, help = "Time waiting for the LLM's reply")
    columns[2].metric("Movies retrieved", n_movies, border = True, help = f"Different movies among the top {TOP_K} chunks")
    columns[3].metric("Movies cited", len(result["cited"]), border = True, help = "Movies the answer says it used")


# Function to list the movies the answer cites
def show_cited(result):
    """Draw a card for each cited movie, with a link to its Wikipedia page, its year, its doc_id and how many chunks it gave.

    A cited doc_id that wasn't among the retrieved chunks gets a warning under
    the cards instead, because the answer can't have read it.
    """
    st.subheader("Movies the answer cites", icon = ":material/menu_book:")
    if result["reply"] is None:
        st.caption("There's no answer, so nothing is cited.")
        return
    if not result["cited"]:
        st.info("The answer doesn't cite any movie.")
        return

    # Each movie's best-ranked chunk supplies its title and year.
    best_chunk = {}
    for c in result["retrieved"]:
        best_chunk.setdefault(c["doc_id"], c)

    # One card per retrieved movie the answer cites, side by side.
    with st.container(horizontal = True):
        for doc_id in [doc_id for doc_id in result["cited"] if doc_id in best_chunk]:
            c = best_chunk[doc_id]
            n_used = sum(other["doc_id"] == doc_id for other in result["retrieved"])
            with st.container(border = True, width = 255):
                st.markdown(f"**[{escape_markdown(c['title'])}]({WIKIPEDIA}{doc_id})**")
                st.caption(f"{c['year'] or 'Year unknown'} · Document ID {doc_id}  \n"
                           f"{n_used} of the {TOP_K} retrieved chunks")

    # A cited movie that wasn't retrieved can only have come from the model's own memory.
    for doc_id in [doc_id for doc_id in result["cited"] if doc_id not in best_chunk]:
        title = result["other_titles"].get(doc_id, "no movie has this doc_id")
        st.warning(f"The answer cites [{doc_id}] ({escape_markdown(title)}), which wasn't among the retrieved chunks, "
                   f"so the model may have made it up.")


# Function to show the retrieved chunks as a table
def show_chunk_table(result):
    """Draw one row per retrieved chunk: rank, movie, place in the summary, length, score, cited or not, and links.

    For hybrid search it adds where each chunk ranked in the vector search and
    in the BM25 search on their own, which shows why it made the top 5.
    """
    mode = result["mode"]
    st.caption(SCORE_HELP[mode])

    rows = []
    for rank, c in enumerate(result["retrieved"], start = 1):
        details = result["details"][c["chunk_id"]]
        row = {"Rank": rank, "Movie": f"{c['title']} ({c['year'] or 'no date'})",
               "Part": f"{c['ordinal'] + 1} of {details['n_chunks']}", "Tokens": details["n_tokens"], SCORE_NAMES[mode]: c["score"]}
        # A chunk that wasn't in a search's top N_CANDIDATES has no rank there, so it shows a dash.
        # The ranks are text because a number column shows a missing value as "None".
        if result["ranks"]:
            vector, keyword = result["ranks"]
            row["Vector rank"] = str(vector.get(c["chunk_id"], "–"))
            row["BM25 rank"] = str(keyword.get(c["chunk_id"], "–"))
        row.update({"Cited": c["doc_id"] in result["cited"], "Wikipedia": f"{WIKIPEDIA}{c['doc_id']}", "chunk_id": c["chunk_id"]})
        rows.append(row)
    chunks_df = pd.DataFrame(rows)

    st.dataframe(chunks_df, hide_index = True, column_config = {
        "Rank": st.column_config.NumberColumn(help = "Position in this search's results", width = "small"),
        "Part": st.column_config.TextColumn(help = "Where the chunk sits in the movie's summary. The chunk_id counts from 0, so part 4 has ordinal 3."),
        "Tokens": st.column_config.NumberColumn(help = f"Length in the embedding model's tokens, at most {WINDOW_TOKENS}"),
        SCORE_NAMES[mode]: st.column_config.NumberColumn(format = SCORE_FORMATS[mode]),
        "Vector rank": st.column_config.TextColumn(alignment = "right",
                                                   help = f"Rank in the vector search on its own. A dash: not in its top {N_CANDIDATES}."),
        "BM25 rank": st.column_config.TextColumn(alignment = "right",
                                                 help = f"Rank in the BM25 keyword search on its own. A dash: not in its top {N_CANDIDATES}."),
        "Cited": st.column_config.CheckboxColumn(help = "Whether the answer cites this chunk's movie"),
        "Wikipedia": st.column_config.LinkColumn(display_text = "Open page"),
        "chunk_id": st.column_config.TextColumn(help = "doc_id:version:chunking:ordinal"),
    })


# Function to show the full text of every retrieved chunk
def show_chunk_text(result):
    """Draw each retrieved chunk's text in its own expander, best first, with the question's keywords in bold."""
    st.caption("Each chunk as the LLM read it. Words that match the question's keywords are in bold.")
    question_terms = set(tokenize(result["question"]))
    for rank, c in enumerate(result["retrieved"], start = 1):
        details = result["details"][c["chunk_id"]]
        label = f"{rank}. {escape_markdown(c['title'])} ({c['year'] or 'no date'}) · part {c['ordinal'] + 1} of {details['n_chunks']}"
        with st.expander(label, expanded = rank == 1):
            st.markdown(highlight(c["text"], question_terms))
            st.caption(f"chunk_id {c['chunk_id']} · {details['n_tokens']} tokens")


# Function to show the exact prompt and the LLM's reply before it was split up
def show_prompt(result):
    """Draw the prompt sent to the LLM, and the reply exactly as it came back."""
    st.caption("The exact text sent to the LLM. Chunks from the same movie are joined into one source.")
    st.code(result["prompt"], language = None, wrap_lines = True)
    if result["reply"] is not None:
        st.caption("The LLM's reply exactly as it came back. The page splits it into the cited movies and the answer.")
        st.code(result["reply"], language = None, wrap_lines = True)


# Function to list the settings this answer was made with
def show_settings(result, system):
    """Draw the search and LLM settings used for this answer, so it can be reproduced or compared."""
    index = {"ivf": f"{INDEXES['ivf']}, searching {NPROBE} of {system['nlist']:,} clusters",
             "flat": f"{INDEXES['flat']}, comparing all {system['n_chunks']:,} chunks",
             None: "none, because keyword search doesn't use one"}[result["index"]]
    lines = [f"- **Search method:** {MODES[result['mode']][0]}",
             f"- **Vector index:** {index}",
             f"- **Chunks given to the LLM:** {TOP_K}"]
    if result["mode"] == "hybrid":
        lines.append(f"- **Merging:** reciprocal rank fusion of each search's top {N_CANDIDATES} chunks, with k = {RRF_K}")
    lines += [f"- **Embedding model:** {MODEL_ID}",
              f"- **LLM:** {describe_llm() or 'none set up in .env'}",
              f"- **Temperature:** {TEMPERATURE}, the least randomness the LLM allows. A hosted model can still word "
              f"an answer differently from one run to the next.",
              f"- **Longest reply:** {MAX_TOKENS:,} tokens"]
    st.markdown("\n".join(lines))


# Function to draw everything about one answer
def show_result(result, system):
    """Draw the answer and the movies it cites, then tabs for the chunks, their text, the prompt and the settings."""
    show_answer(result)
    if not result["retrieved"]:
        st.warning("The search found no chunks. Try different words.")
        return
    show_cited(result)

    tabs = st.tabs([":material/table_rows: Retrieved chunks", ":material/article: Chunk text",
                    ":material/terminal: Prompt and reply", ":material/tune: Settings used"])
    with tabs[0]:
        show_chunk_table(result)
    with tabs[1]:
        show_chunk_text(result)
    with tabs[2]:
        show_prompt(result)
    with tabs[3]:
        show_settings(result, system)


# Main function
def main():
    st.set_page_config(page_title = "Movie RAG", page_icon = "🎬", layout = "centered")
    st.html(PAGE_CSS)
    system = load_system()
    mode, index, example = draw_sidebar(system)
    show_header(system, mode, index)

    # An example button puts its question in the box and asks it straight away.
    # The question box is in a form, so typing doesn't rerun the page on every keystroke.
    if example:
        st.session_state["question"] = example
    with st.form("question_form"):
        left, right = st.columns([6, 1], vertical_alignment = "bottom")
        question = left.text_input("Your question", key = "question", icon = ":material/search:",
                                   placeholder = "In Jaws, how do they kill the shark?")
        submitted = right.form_submit_button("Ask", type = "primary", icon = ":material/send:", width = "stretch")
    if (submitted or example) and question.strip():
        with st.spinner("Searching and asking the LLM..."):
            st.session_state["result"] = ask(system, question.strip(), mode, index)

    # Keep the last answer on the page until the next question replaces it.
    if "result" not in st.session_state:
        st.info("Type a question above, or pick an example in the sidebar.", icon = ":material/lightbulb:")
        return
    result = st.session_state["result"]
    if (result["mode"], result["index"]) != (mode, index):
        st.info("The search settings have changed since this answer. Press Ask to run the question again with them.",
                icon = ":material/sync_problem:")
    show_result(result, system)


# Run the main function if this script is executed directly.
if __name__ == "__main__":
    main()
