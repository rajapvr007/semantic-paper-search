import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from tests.test_meaning import FakeEncoder


@pytest.fixture
def page(papers, tmp_path, monkeypatch):
    """The real page, with tiny papers and fake AI models."""
    st.cache_resource.clear()
    monkeypatch.setattr("paper_search.data.load_papers", lambda folder: papers)
    monkeypatch.setattr("paper_search.meaning.load_encoder", FakeEncoder)
    monkeypatch.setattr("paper_search.meaning.INDEX_DIR", tmp_path)
    monkeypatch.setattr("paper_search.answer.load_generator", lambda: lambda prompt: "Yes.")
    yield AppTest.from_file("../app.py", default_timeout=30)
    st.cache_resource.clear()


def search(page, question):
    page.run()
    page.text_input[0].set_value(question)
    page.button[0].click().run()
    assert not page.exception
    return page


def test_search_shows_matching_paper(page):
    assert "Vitamin D" in search(page, "vitamin").expander[0].label


def test_blank_question_shows_no_results(page):
    assert len(search(page, "  ").expander) == 0


def test_answer_keeps_results_visible(page):
    search(page, "vitamin")
    page.button[1].click().run()
    assert not page.exception
    shown = " ".join(block.value for block in page.markdown)
    assert "Yes" in shown
    assert "Vitamin D reduces infection" in shown
    assert "Vitamin D" in page.expander[0].label


def test_new_search_clears_old_answer(page):
    search(page, "vitamin")
    page.button[1].click().run()
    search(page, "heart")
    assert not any("Yes" in block.value for block in page.markdown)


def test_missing_data_shows_how_to_fix(page, monkeypatch):
    def missing(folder):
        raise FileNotFoundError("Run: python -m paper_search.data")

    monkeypatch.setattr("paper_search.data.load_papers", missing)
    page.run()
    assert "python -m paper_search.data" in page.error[0].value


def test_answer_failure_keeps_results_visible(page, monkeypatch):
    def broken():
        raise OSError("download failed")

    monkeypatch.setattr("paper_search.answer.load_generator", broken)
    search(page, "vitamin")
    page.button[1].click().run()
    assert not page.exception
    assert "download failed" in page.error[0].value
    assert "Vitamin D" in page.expander[0].label


def test_results_say_which_question_and_method(page):
    search(page, "vitamin")
    page.text_input[0].set_value("heart")
    page.button[1].click().run()
    captions = " ".join(caption.value for caption in page.caption)
    assert "Results for: vitamin (Meaning)" in captions
