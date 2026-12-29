"""The search page. Run with: streamlit run app.py"""

import re
import time

import streamlit as st

from paper_search import answer, data, meaning
from paper_search.keyword import KeywordSearch


@st.cache_resource(show_spinner="Loading papers...")
def get_papers():
    return data.load_papers(data.DATA_DIR)


@st.cache_resource(show_spinner="Loading the search model...")
def get_encoder():
    return meaning.load_encoder()


@st.cache_resource(show_spinner="Preparing search...")
def get_engine(method: str):
    if method == "Keyword":
        return KeywordSearch(get_papers())
    return meaning.MeaningSearch(get_papers(), get_encoder(), meaning.INDEX_DIR)


@st.cache_resource(show_spinner="Loading the answer model...")
def get_generator():
    return answer.load_generator()


def plain(text: str) -> str:
    """Stop symbols in paper text from being treated as formatting."""
    return re.sub(r"([\\`*_\[\]$<>~:#])", r"\\\1", text)


st.set_page_config(page_title="Paper Search")
st.title("Paper Search")
st.write("Search about 5,000 scientific papers by keyword or by meaning.")

try:
    get_papers()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

with st.form("search"):
    question = st.text_input("Question", placeholder="Is vitamin D deficiency common around the world?")
    method = st.radio("Search by", ["Meaning", "Keyword"], horizontal=True)
    searched = st.form_submit_button("Search", type="primary")

if searched:
    # Streamlit reruns this file after every click, so remember the results.
    engine = get_engine(method)
    start = time.perf_counter()
    hits = engine.search(question)
    milliseconds = (time.perf_counter() - start) * 1000
    st.session_state.result = {
        "question": question, "method": method, "hits": hits, "ms": milliseconds
    }
    st.session_state.answer = None

if result := st.session_state.get("result"):
    if not result["question"].strip():
        st.info("Type a question first.")
    elif not result["hits"]:
        st.info("No matching papers found. Try other words, or search by meaning.")
    else:
        st.caption(f"Results for: {plain(result['question'])} ({result['method']})")
        if st.button("Write answer"):
            try:
                encoder, generate = get_encoder(), get_generator()
                with st.spinner("Reading the papers..."):
                    st.session_state.answer = answer.write_answer(
                        result["question"], result["hits"], encoder, generate
                    )
            except Exception as error:  # Whatever went wrong, still show the papers.
                st.error(f"Could not write an answer: {error}")
        if written := st.session_state.answer:
            st.subheader("Answer")
            st.markdown(plain(written.text))
            if written.evidence:
                st.caption("AI-written: check it against these sentences from the papers")
            for item in written.evidence:
                st.markdown(f"> **{plain(f'[{item.source}]')}** {plain(item.sentence)}")

        st.subheader("Top papers")
        st.caption(f"Search time: {result['ms']:.0f} ms")
        for number, hit in enumerate(result["hits"], start=1):
            with st.expander(f"{plain(f'[{number}]')} {plain(hit.paper.title)} (score {hit.score:.2f})"):
                st.markdown(plain(hit.paper.abstract))
