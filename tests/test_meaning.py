import numpy as np

from paper_search.meaning import MeaningSearch


class FakeEncoder:
    """Stands in for the AI model: health-supplement words point one way, the rest another."""

    def __init__(self):
        self.calls = 0

    def encode(self, texts, normalize_embeddings):
        self.calls += 1
        vectors = [
            [1, 0] if "vitamin" in text.lower() or "supplement" in text.lower() else [0, 1]
            for text in texts
        ]
        return np.array(vectors, dtype="float32")


def test_finds_same_meaning_with_different_words(papers):
    assert MeaningSearch(papers, FakeEncoder()).search("supplement")[0].paper.id == "p1"


def test_blank_query_returns_nothing(papers):
    assert MeaningSearch(papers, FakeEncoder()).search("  ") == []


def test_k_larger_than_collection(papers):
    assert len(MeaningSearch(papers, FakeEncoder()).search("vitamin", k=10)) == 3


def test_reuses_saved_index(papers, tmp_path):
    MeaningSearch(papers, FakeEncoder(), tmp_path)
    second = FakeEncoder()
    MeaningSearch(papers, second, tmp_path)
    assert second.calls == 0


def test_rebuilds_when_papers_change(papers, tmp_path):
    MeaningSearch(papers, FakeEncoder(), tmp_path)
    changed = list(reversed(papers))
    assert MeaningSearch(changed, FakeEncoder(), tmp_path).search("vitamin")[0].paper.id == "p1"
