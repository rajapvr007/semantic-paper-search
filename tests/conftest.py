import pytest

from paper_search.data import Paper


@pytest.fixture
def papers():
    return [
        Paper("p1", "Vitamin D", "Vitamin D reduces infection."),
        Paper("p2", "Heart disease", "Exercise protects the heart."),
        Paper("p3", "Sleep", "Sleep improves memory."),
    ]
