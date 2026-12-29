import pytest

from paper_search.answer import Evidence, build_prompt, pick_evidence, write_answer
from paper_search.data import Hit, Paper
from tests.test_meaning import FakeEncoder


@pytest.fixture
def hits():
    return [
        Hit(Paper("p2", "Heart", "Exercise protects the heart. It is free."), 0.6),
        Hit(Paper("p1", "Vitamin D", "We ran a trial. Vitamin D reduces infection."), 0.5),
    ]


def test_picks_closest_sentence_and_its_paper_number(hits):
    evidence, match = pick_evidence("vitamin", hits, FakeEncoder(), count=1)
    assert evidence == [Evidence(2, "Vitamin D reduces infection.")]
    assert match == 1.0


def test_prompt_has_question_and_evidence():
    prompt = build_prompt("Does it help?", [Evidence(2, "Vitamin D reduces infection.")])
    assert "Does it help?" in prompt and "Vitamin D reduces infection." in prompt


def test_answer_comes_with_its_evidence(hits):
    result = write_answer("vitamin", hits, FakeEncoder(), lambda prompt: "Yes.")
    assert result.text == "Yes."
    assert Evidence(2, "Vitamin D reduces infection.") in result.evidence


def fail_if_called(prompt):
    raise AssertionError("model was called")


def test_no_hits_skips_model():
    result = write_answer("vitamin", [], FakeEncoder(), fail_if_called)
    assert result.text == "The papers found do not answer this question."


def test_unrelated_papers_skip_model(hits):
    result = write_answer("vitamin", hits[:1], FakeEncoder(), fail_if_called)
    assert result.text == "The papers found do not answer this question."
    assert result.evidence == []
