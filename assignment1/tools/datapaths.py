"""Locations of the cleaned corpus and of the files derived from it.

The split files are not in Git. They are read from $URDU_CLEAN_DIR, or
data/clean. Derived files (the 1 MB sample, .bin files, audit reports) go to
$URDU_WORK_DIR, or a bpe_work folder next to the corpus, so the corpus itself
is never written to.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
END_OF_TEXT = "<|endoftext|>"


def clean_dir():
    env = os.environ.get("URDU_CLEAN_DIR")
    return Path(env) if env else ROOT / "data" / "clean"


def work_dir(create=False):
    env = os.environ.get("URDU_WORK_DIR")
    path = Path(env) if env else clean_dir().parent / "bpe_work"
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def split_path(split):
    """Path of train.txt, val.txt or test.txt."""
    return clean_dir() / f"{split}.txt"


def sample_path():
    """The 1 MB sample of train.txt used to compare the two trainers."""
    return work_dir() / "sample_1mb.txt"


def index_path():
    """doc_index.tsv next to the corpus, else the copy kept in the repository."""
    local = clean_dir() / "doc_index.tsv"
    return local if local.exists() else ROOT / "data" / "doc_index.tsv"
