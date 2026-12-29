"""Keyword search: find papers that share important words with the question."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from paper_search.data import Hit, Paper


class KeywordSearch:
    def __init__(self, papers: list[Paper]):
        self.papers = papers
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.paper_vectors = self.vectorizer.fit_transform(paper.text for paper in papers)

    def search(self, query: str, k: int = 5) -> list[Hit]:
        """Return up to k papers, best match first."""
        query_vector = self.vectorizer.transform([query])
        # TF-IDF vectors already have length 1, so this dot product is cosine similarity.
        scores = linear_kernel(query_vector, self.paper_vectors)[0]
        best = scores.argsort()[::-1][:k]
        # A score of 0 means the paper shares no words with the question.
        return [Hit(self.papers[i], float(scores[i])) for i in best if scores[i] > 0]
