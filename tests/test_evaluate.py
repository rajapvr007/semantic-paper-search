import pytest

from paper_search.evaluate import evaluate, precision_at_k, recall_at_k
from paper_search.keyword import KeywordSearch


def test_precision():
    assert precision_at_k(["a", "b", "c", "d", "e"], {"a", "z"}, 5) == 0.2


def test_recall():
    assert recall_at_k(["a", "b", "c", "d", "e"], {"a", "z"}, 5) == 0.5


def test_only_first_k_results_count():
    assert recall_at_k(["a", "b", "c"], {"c"}, 2) == 0


def test_evaluate_averages_queries(papers):
    result = evaluate(
        KeywordSearch(papers),
        {"q1": "vitamin", "q2": "zebra"},
        {"q1": {"p1"}, "q2": {"p2"}},
    )
    assert result["recall"] == 0.5
    assert result["precision"] == pytest.approx(0.1)
    assert result["median_ms"] > 0
