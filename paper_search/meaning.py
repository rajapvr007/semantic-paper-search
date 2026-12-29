"""Meaning search: find papers whose meaning is close to the question."""

import hashlib
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer

from paper_search.data import Hit, Paper

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_DIR = Path("data/index")


def load_encoder() -> SentenceTransformer:
    """Load the AI model that turns text into numbers."""
    return SentenceTransformer(MODEL_NAME)


class MeaningSearch:
    def __init__(self, papers: list[Paper], encoder, index_dir: Path | None = None):
        self.papers = papers
        self.encoder = encoder
        self.index = self._load_or_build(index_dir)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        """Return up to k papers, closest meaning first."""
        if not query.strip():
            return []
        query_vector = self._encode([query])
        scores, positions = self.index.search(query_vector, min(k, len(self.papers)))
        return [Hit(self.papers[i], float(score)) for score, i in zip(scores[0], positions[0])]

    def _encode(self, texts: list[str]):
        # Normalized vectors all have length 1, so inner product = cosine similarity.
        return self.encoder.encode(texts, normalize_embeddings=True)

    def _load_or_build(self, index_dir: Path | None):
        """Reuse the saved index, unless the papers or the model have changed."""
        if index_dir is None:
            return self._build()

        index_file = index_dir / "papers.faiss"
        fingerprint_file = index_dir / "fingerprint.txt"
        fingerprint = _fingerprint(self.papers)
        if index_file.exists() and fingerprint_file.exists():
            if fingerprint_file.read_text() == fingerprint:
                return faiss.read_index(str(index_file))

        index = self._build()
        index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(index_file))
        fingerprint_file.write_text(fingerprint)
        return index

    def _build(self):
        vectors = self._encode([paper.text for paper in self.papers])
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return index


def _fingerprint(papers: list[Paper]) -> str:
    """A short code that changes if the model, papers or their order change."""
    digest = hashlib.sha256(MODEL_NAME.encode())
    for paper in papers:
        digest.update(repr((paper.id, paper.text)).encode())
    return digest.hexdigest()
