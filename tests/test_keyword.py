import pytest

from paper_search.keyword import KeywordSearch


def test_best_match_first(papers):
    assert KeywordSearch(papers).search("vitamin infection")[0].paper.id == "p1"


@pytest.mark.parametrize("query", ["", "   ", "zebra"])
def test_no_match_returns_nothing(papers, query):
    assert KeywordSearch(papers).search(query) == []


def test_returns_at_most_k_results(papers):
    assert len(KeywordSearch(papers).search("vitamin heart sleep", k=2)) == 2
