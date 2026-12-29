import json

import pytest

from paper_search.data import Paper, load_matches, load_papers, load_test_queries


@pytest.fixture
def folder(tmp_path):
    """A tiny copy of the dataset: one paper and two questions."""
    paper = {"_id": "p1", "title": "Vitamin D", "text": "Reduces infection."}
    queries = [
        {"_id": "q1", "text": "vitamin d infection"},
        {"_id": "q2", "text": "not a test question"},
    ]
    (tmp_path / "corpus.jsonl").write_text(json.dumps(paper) + "\n", encoding="utf-8")
    (tmp_path / "queries.jsonl").write_text(
        "\n".join(json.dumps(query) for query in queries) + "\n", encoding="utf-8"
    )
    (tmp_path / "qrels").mkdir()
    (tmp_path / "qrels" / "test.tsv").write_text(
        "query-id\tcorpus-id\tscore\nq1\tp1\t1\n", encoding="utf-8"
    )
    return tmp_path


def test_loads_papers(folder):
    assert load_papers(folder)[0] == Paper("p1", "Vitamin D", "Reduces infection.")


def test_keeps_only_test_queries(folder):
    assert load_test_queries(folder) == {"q1": "vitamin d infection"}


def test_loads_matches(folder):
    assert load_matches(folder) == {"q1": {"p1"}}


def test_missing_data_explains_fix(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m paper_search.data"):
        load_papers(tmp_path)
