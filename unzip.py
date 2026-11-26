"""Extract the movie summaries and metadata from the CMU Movie Summary Corpus archive.

Reads:
    data/MovieSummaries.tar.gz              the corpus archive (committed to the repo)

and writes:
    data/MovieSummaries/plot_summaries.txt  one plot summary per movie
    data/MovieSummaries/movie.metadata.tsv  each movie's title, release date, genres, languages and more
    data/MovieSummaries/README.txt          the corpus's own notes on the file formats and the license

The archive also holds character metadata and TV Tropes / name cluster files.
We skip them, because the system only uses plot summaries and movie metadata.
If the archive is missing, download it into data/ from
    http://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz

Safe to re-run. It extracts the three files again, replacing the old copies.

Run:
    python unzip.py
"""

# Imports
from pathlib import Path
import tarfile

# Data paths
DATA = Path(__file__).parent / "data"
TARBALL = DATA / "MovieSummaries.tar.gz"
OUT = DATA / "MovieSummaries"

# The files to extract, each with the line count the corpus README gives for it (None means don't check).
# README.txt is kept because it explains the file formats and the license.
KEEP = {
    "plot_summaries.txt": 42_306,
    "movie.metadata.tsv": 81_741,
    "README.txt": None,
}

# Main function
def main():
    # Stop early if the archive isn't there.
    if not TARBALL.exists():
        raise SystemExit(f"{TARBALL} not found. Download it first (see the top of unzip.py).")

    # Go through the archive once and extract only the files in KEEP.
    # filter = "data" is a safety setting. It refuses any file that would land outside data/.
    wanted = {f"MovieSummaries/{name}" for name in KEEP}
    found = set()
    with tarfile.open(TARBALL, "r:gz") as tar:
        for member in tar:
            if member.name in wanted:
                tar.extract(member, DATA, filter = "data")
                found.add(member.name)

    # Stop if the archive didn't have every file we need.
    missing = wanted - found
    if missing:
        raise SystemExit(f"Not in {TARBALL.name}: {sorted(missing)}")

    # Print each file's size and line count, and check the line counts against the README.
    print(f"Extracted to {OUT}/")
    for name, expected in KEEP.items():
        path = OUT / name
        with open(path, "rb") as f:
            n_lines = sum(1 for _ in f)
        check = "" if expected is None else ("ok" if n_lines == expected else f"EXPECTED {expected:,}")
        print(f"  {name:<20} {path.stat().st_size / 1e6:6.1f} MB  {n_lines:>7,} lines  {check}")

# Run the main function if this script is executed directly.
if __name__ == "__main__":
    main()
