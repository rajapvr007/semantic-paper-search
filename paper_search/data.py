"""Download and load the SciFact papers, test questions and correct matches."""

import csv
import io
import json
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

DATA_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
DATA_DIR = Path("data/scifact")


@dataclass(frozen=True)
class Paper:
    id: str
    title: str
    abstract: str

    @property
    def text(self) -> str:
        """The words we search: title and abstract together."""
        return f"{self.title} {self.abstract}"


@dataclass(frozen=True)
class Hit:
    """One search result."""

    paper: Paper
    score: float


def load_papers(folder: Path) -> list[Paper]:
    rows = _read_jsonl(folder / "corpus.jsonl")
    return [Paper(row["_id"], row["title"], row["text"]) for row in rows]


def load_test_queries(folder: Path) -> dict[str, str]:
    """Return only the questions that have marked answers in the test set."""
    test_ids = load_matches(folder)
    rows = _read_jsonl(folder / "queries.jsonl")
    return {row["_id"]: row["text"] for row in rows if row["_id"] in test_ids}


def load_matches(folder: Path) -> dict[str, set[str]]:
    """Return the ids of the correct papers for each test question."""
    path = folder / "qrels" / "test.tsv"
    _check_exists(path)
    matches: dict[str, set[str]] = {}
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            if int(row["score"]) > 0:
                matches.setdefault(row["query-id"], set()).add(row["corpus-id"])
    return matches


def download(folder: Path) -> None:
    """Download the dataset. The zip already contains a folder named scifact."""
    with urllib.request.urlopen(DATA_URL, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    archive.extractall(folder.parent)


def _read_jsonl(path: Path) -> list[dict]:
    """Read a file that has one JSON object on each line."""
    _check_exists(path)
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def _check_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m paper_search.data")


if __name__ == "__main__":
    download(DATA_DIR)
    print(f"Papers: {len(load_papers(DATA_DIR))}")
    print(f"Test questions: {len(load_test_queries(DATA_DIR))}")
