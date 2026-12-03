"""The shared code behind the movie RAG: the embedding model, keyword matching, search and answers.

This file plays the role of Lab 10's micro_rag.py. The other scripts import
from it, so chunks and questions are always handled the same way:
    build_index.py      load_model(), embed_documents() and tokenize()
    ask.py              Retriever and answer()
    measure_*.py        Retriever, plus build_prompt(), chat() and parse_reply() for answers

Reads the files build_index.py wrote:
    data/movies.duckdb      chunks and documents tables
    data/flat.faiss         exact index (IndexFlatIP), the baseline we compare against
    data/ivf.faiss          IVF index (IndexIVFFlat), the faster index the system uses
    data/chunk_ids.json     which chunk each FAISS id and BM25 row stands for, in order
    data/bm25.pkl           BM25 keyword index over the same chunks

and writes nothing. Answers come from the LLM named by LLM_BASE_URL,
LLM_API_KEY and LLM_MODEL. Importing this file loads them from .env in the
repo root (copy .env.example to make it). A value already set in the shell
wins over .env.

Import it rather than running it:
    from movie_rag import Retriever, answer
"""

# Imports
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from pathlib import Path
import snowballstemmer
import urllib.request
import urllib.error
import numpy as np
import unicodedata
import functools
import duckdb
import pickle
import faiss
import torch
import json
import os
import re

# Data paths. build_index.py writes the index files and Retriever reads them.
DATA = Path(__file__).parent / "data"
DB_PATH = DATA / "movies.duckdb"
INDEX_PATHS = {"flat": DATA / "flat.faiss", "ivf": DATA / "ivf.faiss"}
CHUNK_IDS_PATH = DATA / "chunk_ids.json"
BM25_PATH = DATA / "bm25.pkl"

# LLM settings. The gitignored .env file holds LLM_BASE_URL, LLM_API_KEY and LLM_MODEL.
# load_dotenv() copies them into the environment, but a value already set in the shell wins.
ENV_PATH = Path(__file__).parent / ".env"
load_dotenv(ENV_PATH)

# Embedding model. EmbeddingGemma 2, text only, loaded the same way as in Lab 9's embedding_demo.py.
# It turns text into 768-number vectors (DIM) and reads at most CONTEXT_TOKENS tokens of input.
MODEL_ID = "google/embeddinggemma-2"
DIM = 768
CONTEXT_TOKENS = 8192
QUERY_PROMPT = "SearchQuery"                    # adds the model's "task: search result | query: " prefix to questions

# Retrieval settings. The IVF index splits the chunk vectors into about 1,200 clusters and
# searches only the NPROBE clusters closest to the question, which is much faster than checking
# every vector. Hybrid search merges the vector and BM25 rankings with reciprocal rank fusion
# (RRF), so the chunks ranked high in both lists end up at the top.
TOP_K = 5                                       # chunks the LLM gets per question, and the k in recall@k
NPROBE = 64                                     # more clusters is slower but closer to exact. 64 finds 89% of the exact top 5 (data/nprobe_sweep.csv)
N_CANDIDATES = 50                               # results each search passes on to the fusion step
RRF_K = 60                                      # each list adds 1 / (RRF_K + rank) to a chunk's score. 60 is the usual value

# Generation settings
TEMPERATURE = 0                                 # as little randomness as the hosted model allows; answers can still differ between runs
ENABLE_THINKING = False                         # skip the model's step-by-step reasoning, which is slow and not needed here
LLM_TIMEOUT = 60                                # seconds to wait for a reply before giving up
MAX_TOKENS = 1024                               # longest reply allowed (about 5 s), so a model stuck repeating itself stops

# BM25 keyword search. BM25 scores a chunk by how many of the question's words it contains,
# giving rare words more weight. Words that nearly every text shares are dropped first.
# STOPWORDS is Lab 10's list, and QUESTION_WORDS adds words most of our questions use, like "movie".
STOPWORDS = set("""a an and are as at be because by can each for from has have
how in is it its like more most no not of on one only or so than that the
their them then there these they this to was what when where which while who
why will with you your""".split())
QUESTION_WORDS = {"about", "did", "do", "does", "film", "films", "movie", "movies", "plot", "some", "story"}
STEMMER = snowballstemmer.stemmer("english")


# Function to load the embedding model
def load_model(device = None):
    """Load EmbeddingGemma 2 for text, on the GPU if there is one.

    This follows Lab 9's embedding_demo.py. The model's image and audio parts
    are skipped, and inputs longer than CONTEXT_TOKENS are cut off at the end.
    It picks an NVIDIA GPU (cuda) first, then an Apple GPU (mps), then the CPU.

    On an NVIDIA GPU the model runs in bfloat16, a smaller number format that
    embeds 2-3 times faster than float32 and gives practically the same
    vectors. Everywhere else it runs in float32, as in the lab.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = SentenceTransformer(MODEL_ID, device = device,
                                config_kwargs = {"vision_config": None, "audio_config": None},
                                model_kwargs = {"torch_dtype": dtype})
    model.max_seq_length = CONTEXT_TOKENS
    model.tokenizer.truncation_side = "right"
    return model


# Function to format a chunk the way EmbeddingGemma 2 expects documents
def document_text(title, text):
    """Return a chunk in the model's document format, with the movie's title filled in.

    The model's own document prompt is "title: none | text: ". We put in the
    real title, because plot summaries rarely name their own movie.
    Example: ("Jaws", "Brody shoots the tank.") -> "title: Jaws | text: Brody shoots the tank."
    """
    return f"title: {title} | text: {text}"


# Function to embed chunks
def embed_documents(model, titles, texts, batch_size = 16):
    """Embed chunks as unit-length float32 vectors, one row per chunk, in the order given.

    batch_size is how many chunks go through the GPU at once. Long chunks need
    a smaller batch to fit in GPU memory.
    """
    inputs = [document_text(title, text) for title, text in zip(titles, texts)]
    vectors = model.encode(inputs, batch_size = batch_size, convert_to_numpy = True, show_progress_bar = False)
    return unit_rows(vectors)


# Function to embed a question
def embed_query(model, question):
    """Embed one question with the model's search-query prompt, as a (1, 768) float32 array."""
    vector = model.encode([question], prompt_name = QUERY_PROMPT, convert_to_numpy = True)
    return unit_rows(vector)


# Function to scale vectors to unit length
def unit_rows(vectors):
    """Return each row scaled to length 1, as float32, so the inner product of two rows is their cosine.

    We scale them ourselves, in float32, because vectors from the bfloat16
    model come out slightly longer or shorter than 1.
    """
    vectors = vectors.astype(np.float32)
    return vectors / np.linalg.norm(vectors, axis = 1, keepdims = True)


# Function to stem one word
@functools.lru_cache(maxsize = None)
def stem(word):
    """Return the Snowball stem of a lowercase word.

    The cache remembers every word already stemmed. The corpus uses the same
    words over and over, so this makes tokenizing it many times faster.
    Example: "killing" -> "kill"
    """
    return STEMMER.stemWord(word)


# Function to split text into BM25 terms
def tokenize(text):
    """Turn text into BM25 terms: lowercase, remove accents, split into words, drop common words and stem.

    build_index.py uses it on chunks and Retriever uses it on questions, so
    both sides always produce matching terms.
    Example: "In Jaws, how do they kill the shark?" -> ["jaw", "kill", "shark"]
    """
    # Remove accents so "Amélie" matches "Amelie". NFKD splits é into e plus an accent mark
    # (é -> e + ´), and the accent mark is dropped. Plain ASCII text has no accents, so it skips this.
    text = text.lower()
    if not text.isascii():
        text = unicodedata.normalize("NFKD", text)
        text = "".join(ch for ch in text if not unicodedata.combining(ch))

    # Split into words (runs of letters and digits), drop the common words and stem the rest.
    words = re.findall(r"[a-z0-9]+", text)
    return [stem(w) for w in words if w not in STOPWORDS and w not in QUESTION_WORDS]


# Class to search the indexes build_index.py saved
class Retriever:
    """Load the indexes once, then find the best chunks for a question by vector search, keyword search or both."""

    def __init__(self, index = "ivf", model = None):
        """Load the FAISS index, the chunk_id list, the BM25 index and the embedding model.

        index is "ivf" (the faster index the system uses) or "flat" (the exact
        baseline). Pass model to share one loaded model between several Retrievers.
        """
        self.index_type = index

        # Stop with a clear message if build_index.py hasn't made the index files yet.
        missing = [path.name for path in [INDEX_PATHS[index], CHUNK_IDS_PATH, BM25_PATH] if not path.exists()]
        if missing:
            raise SystemExit(f"No {', '.join(missing)} in data/; run build_index.py first")

        # FAISS and BM25 both identify chunks by position. chunk_ids[i] is the chunk at position i in both.
        self.index = faiss.read_index(str(INDEX_PATHS[index]))
        if index == "ivf":
            self.index.nprobe = NPROBE
        with open(CHUNK_IDS_PATH, encoding = "utf-8") as f:
            self.chunk_ids = json.load(f)
        with open(BM25_PATH, "rb") as f:
            self.bm25 = pickle.load(f)
        self.model = model or load_model()
        self.con = duckdb.connect(DB_PATH, read_only = True)

        # Check that the index files and the database describe the same chunks.
        n_known = self.con.execute("SELECT count(*) FROM chunks WHERE chunk_id IN (SELECT unnest(?))",
                                   [self.chunk_ids]).fetchone()[0]
        if not (self.index.ntotal == len(self.chunk_ids) == n_known):
            raise SystemExit(f"The index files don't match {DB_PATH.name}; run build_index.py again")


    def vector_search(self, question, n):
        """Return the n chunks closest in meaning to the question as [(chunk_id, cosine)], best first."""
        scores, ids = self.index.search(embed_query(self.model, question), n)
        # FAISS fills in id -1 when the searched IVF clusters hold fewer than n chunks, so skip those.
        return [(self.chunk_ids[i], float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]


    def keyword_search(self, question, n):
        """Return the n best BM25 matches as [(chunk_id, BM25 score)], best first.

        Chunks that share no word with the question (score 0) are left out.
        """
        scores = self.bm25.get_scores(tokenize(question))
        top = np.argsort(-scores, kind = "stable")[:n]
        return [(self.chunk_ids[i], float(scores[i])) for i in top if scores[i] > 0]


    def hybrid_search(self, question, n):
        """Merge the vector and BM25 rankings with reciprocal rank fusion, and return [(chunk_id, RRF score)].

        Each search hands over its top N_CANDIDATES chunks. A chunk gets
        1 / (RRF_K + rank) for each list it appears in, so chunks near the top
        of both lists score highest.
        """
        fused = {}
        for ranking in (self.vector_search(question, N_CANDIDATES), self.keyword_search(question, N_CANDIDATES)):
            for rank, (chunk_id, _) in enumerate(ranking, start = 1):
                fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
        return sorted(fused.items(), key = lambda item: (-item[1], item[0]))[:n]


    def retrieve(self, question, k = TOP_K, mode = "hybrid"):
        """Return the k best chunks for the question as dicts, best first.

        mode is "vector", "keyword" or "hybrid". Each dict has chunk_id, doc_id,
        title, year, ordinal, text and score. score is a cosine, a BM25 score
        or an RRF score, depending on mode.
        """
        search = {"vector": self.vector_search, "keyword": self.keyword_search, "hybrid": self.hybrid_search}[mode]
        ranked = search(question, k)

        # Join each chunk to its movie, so every chunk comes with a title and year to cite.
        rows = self.con.execute("""
            SELECT c.chunk_id, c.doc_id, d.title, left(d.release_date, 4) AS year, c.ordinal, c.text
            FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE c.chunk_id IN (SELECT unnest(?))
        """, [[chunk_id for chunk_id, _ in ranked]]).fetchall()
        by_id = {row[0]: row for row in rows}
        return [{"chunk_id": chunk_id, "doc_id": by_id[chunk_id][1], "title": by_id[chunk_id][2],
                 "year": by_id[chunk_id][3], "ordinal": by_id[chunk_id][4], "text": by_id[chunk_id][5],
                 "score": score}
                for chunk_id, score in ranked]


# Function to assemble the prompt
def build_prompt(question, retrieved):
    """Return the prompt: the instructions, one source per movie, the question and the reply format.

    The prompt follows Lab 10's shape. Each source is "[doc_id] Title (year): text",
    where text is that movie's retrieved chunks in plot order, joined by " ... ".
    The year tells remakes apart, such as the four Titanics.

    Chunks are grouped into one source per movie, because when the same doc_id
    starts several source lines, the model can get stuck repeating it. The
    reply format asks for a "Cited:" line of [doc_id]s before the answer,
    because without it the model rarely cites anything. parse_reply() splits
    the two apart again.
    """
    # Group the chunks by movie. Movies keep the order of their best chunk, and each movie's chunks go in plot order.
    movies = {}
    for c in retrieved:
        movies.setdefault(c["doc_id"], []).append(c)
    sources = "\n\n".join(f"[{doc_id}] {chunks[0]['title']} ({chunks[0]['year'] or 'no date'}): "
                          + " ... ".join(c["text"] for c in sorted(chunks, key = lambda c: c["ordinal"]))
                          for doc_id, chunks in movies.items())
    return (f"Answer using ONLY the sources below. Do not answer based on information not included in the sources. If the sources do not include the information needed to answer the question, explain what information is missing.\n\n"
            f"{sources}\n\n"
            f"Question: {question}\n\n"
            f"Reply in exactly this format:\n"
            f"Cited: [doc_id], [doc_id] (every source your answer uses)\n"
            f"Answer: your answer")


# Function to send one prompt to the LLM
def chat(prompt):
    """Send the prompt to the LLM as one user message, and return the reply text.

    The endpoint comes from LLM_BASE_URL, LLM_API_KEY and LLM_MODEL, as in Lab 10.
    Any failure raises RuntimeError with a one-line reason, such as no endpoint
    set, no connection, a timeout, an HTTP error (401 means a bad key, 404 a
    wrong URL) or a reply with no answer in it. answer() then shows the prompt
    instead, while measure_answers.py stops. A reply longer than MAX_TOKENS is
    cut off and ends with a note saying so.
    Example: chat("Reply with one word: hi") -> "Hi"
    """
    base = os.environ.get("LLM_BASE_URL")
    if not base:
        raise RuntimeError("LLM_BASE_URL is not set")
    url = base.rstrip("/") + "/chat/completions"

    # Build Lab 10's request, with three additions: temperature 0, a cap on reply length, and the
    # model's reasoning step turned off. NVIDIA's Nemotron models take that switch in chat_template_kwargs.
    request = urllib.request.Request(
        url,
        headers = {"Authorization": f"Bearer {os.environ.get('LLM_API_KEY', '')}",
                   "Content-Type": "application/json"},
        data = json.dumps({"model": os.environ.get("LLM_MODEL", ""),
                           "messages": [{"role": "user", "content": prompt}],
                           "temperature": TEMPERATURE,
                           "max_tokens": MAX_TOKENS,
                           "chat_template_kwargs": {"enable_thinking": ENABLE_THINKING}}).encode())

    # Send it. An HTTP error's body holds the server's own explanation, so include the start of it.
    try:
        with urllib.request.urlopen(request, timeout = LLM_TIMEOUT) as response:
            reply = json.load(response)
    except urllib.error.HTTPError as e:
        detail = " ".join(e.read().decode("utf-8", errors = "replace").split())[:200]
        raise RuntimeError(f"{url} returned HTTP {e.code}: {detail}") from e
    except (OSError, ValueError) as e:      # connection refused, no network, timeout, or a reply that isn't JSON
        raise RuntimeError(f"no usable reply from {url}: {getattr(e, 'reason', e)}") from e

    # The answer is in the first choice's message. A reply without one usually means a wrong URL or model name.
    try:
        text = reply["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError, AttributeError) as e:
        raise RuntimeError(f"{url} replied without an answer: {str(reply)[:200]}") from e

    # finish_reason "length" means MAX_TOKENS cut the reply short. Say so, so half an answer doesn't pass for a whole one.
    if reply["choices"][0].get("finish_reason") == "length":
        text += f"\n[reply cut off at {MAX_TOKENS:,} tokens]"
    return text


# Function to split the LLM's reply into its citations and its answer
def parse_reply(reply):
    """Split a "Cited: ...\\nAnswer: ..." reply into (cited doc_ids, answer text).

    The doc_ids come in the order they're first mentioned: the numbers on the
    "Cited:" line, then any [doc_id] inside the answer. If the model ignores
    the format, the whole reply comes back as the answer, along with any
    [doc_id]s in it.
    Example: "Cited: [74830], [3556701]\\nAnswer: Brody shoots the tank." -> ([74830, 3556701], "Brody shoots the tank.")
    """
    # Find the "Cited:" line wherever it is. Markdown bold (**Cited:**) works too.
    cited_line = re.search(r"^[\s*]*Cited[\s*]*:(.*)$", reply, flags = re.MULTILINE | re.IGNORECASE)
    cited = re.findall(r"\d+", cited_line.group(1)) if cited_line else []
    text = reply[:cited_line.start()] + reply[cited_line.end():] if cited_line else reply

    # The rest is the answer, minus its "Answer:" label. [doc_id]s inside it count as citations
    # too, including lists like [74830, 52549].
    text = re.sub(r"^[\s*]*Answer[\s*]*:[\s*]*", "", text.strip(), flags = re.IGNORECASE)
    cited += [d for group in re.findall(r"\[([\d,\s]+)\]", text) for d in re.findall(r"\d+", group)]
    return list(dict.fromkeys(int(d) for d in cited)), text.strip()


# Function to list the retrieved chunks
def format_chunks(retrieved):
    """Return the "k Chunks Retrieved:" section, one line per chunk with its ID, movie title and chunk number.

    The chunks stay in rank order, best first.
    Example: "5 Chunks Retrieved:\\n1173339:v1:tok256:2: Jaws 3-D - Chunk 2\\n74830:v1:tok256:3:   Jaws - Chunk 3\\n..."
    """
    width = max((len(c["chunk_id"]) for c in retrieved), default = 0) + 1
    lines = [f"{c['chunk_id'] + ':':<{width}} {c['title']} - Chunk {c['ordinal']}" for c in retrieved]
    return f"{len(retrieved)} Chunks Retrieved:\n" + "\n".join(lines)


# Function to list the movies an answer cites
def format_cited(cited, retrieved):
    """Return the "Document(s) Cited for Answer:" section, one line per cited doc_id with its movie title.

    A cited doc_id that isn't among the retrieved chunks is flagged, because
    the model either made it up or took it from outside the sources.
    Example: "Document(s) Cited for Answer:\\n74830:   Jaws\\n3556701: Grizzly"
    """
    if not cited:
        return "Document(s) Cited for Answer:\n(none: the reply cited no [doc_id])"
    titles = {c["doc_id"]: c["title"] for c in retrieved}
    width = max(len(str(doc_id)) for doc_id in cited) + 1
    lines = [f"{f'{doc_id}:':<{width}} {titles.get(doc_id, '(not among the retrieved chunks)')}" for doc_id in cited]
    return "Document(s) Cited for Answer:\n" + "\n".join(lines)


# Function to answer a question
def answer(question, retriever, k = TOP_K, mode = "hybrid"):
    """Retrieve chunks, ask the LLM, and return the text for ask.py to print, as in Lab 10.

    The text has three sections: the retrieved chunks, the movies the answer
    cites, and the answer itself. Without LLM_BASE_URL (echo mode), it returns
    the chunks and the prompt instead, so you can see what retrieval found. If
    the LLM request fails, it does the same and adds the reason, so a live demo
    keeps going.
    """
    retrieved = retriever.retrieve(question, k, mode)
    prompt = build_prompt(question, retrieved)
    chunks = format_chunks(retrieved)
    if not os.environ.get("LLM_BASE_URL"):
        return f"{chunks}\n\n{prompt}\n\n[echo mode: no LLM configured, so this is the prompt a real model would get]"

    # Real mode. If the request fails, show the prompt instead of stopping ask.py.
    try:
        reply = chat(prompt)
    except RuntimeError as e:
        return f"{chunks}\n\n{prompt}\n\n[LLM request failed, so this is the prompt instead. {e}]"
    cited, answer_text = parse_reply(reply)
    return f"{chunks}\n\n{format_cited(cited, retrieved)}\n\nAnswer:\n{answer_text}"
