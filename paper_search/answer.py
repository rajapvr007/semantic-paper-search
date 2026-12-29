"""Write a short answer from the papers we found, and show the sentences behind it."""

import re
from dataclasses import dataclass
from typing import Callable

from transformers import AutoModelForCausalLM, AutoTokenizer

from paper_search.data import Hit

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
NO_ANSWER = "The papers found do not answer this question."
# Below this similarity, the papers are treated as off-topic. Chosen by hand from
# a few trial questions, so it is a rough filter: it can be wrong both ways.
MIN_MATCH = 0.5

INSTRUCTIONS = (
    "Answer the question using only the excerpts below. "
    "Use one or two short sentences. "
    "If the excerpts do not answer the question, say so."
)


@dataclass(frozen=True)
class Evidence:
    """A sentence copied from a paper, with that paper's number in the results."""

    source: int
    sentence: str


@dataclass(frozen=True)
class Answer:
    text: str
    evidence: list[Evidence]


def pick_evidence(
    question: str, hits: list[Hit], encoder, count: int = 5
) -> tuple[list[Evidence], float]:
    """Return the sentences closest in meaning to the question, and the best similarity."""
    sentences = [
        Evidence(number, sentence)
        for number, hit in enumerate(hits, start=1)
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", hit.paper.abstract)
    ]
    vectors = encoder.encode([item.sentence for item in sentences], normalize_embeddings=True)
    question_vector = encoder.encode([question], normalize_embeddings=True)[0]
    scores = vectors @ question_vector
    best = scores.argsort()[::-1][:count]
    return [sentences[i] for i in best], float(scores[best[0]])


def build_prompt(question: str, evidence: list[Evidence]) -> str:
    excerpts = "\n".join(f"- {item.sentence}" for item in evidence)
    return f"{INSTRUCTIONS}\n\nExcerpts:\n{excerpts}\n\nQuestion: {question}"


def write_answer(
    question: str, hits: list[Hit], encoder, generate: Callable[[str], str]
) -> Answer:
    if not hits:
        return Answer(NO_ANSWER, [])
    evidence, match = pick_evidence(question, hits, encoder)
    if match < MIN_MATCH:
        return Answer(NO_ANSWER, [])
    return Answer(generate(build_prompt(question, evidence)), evidence)


def load_generator() -> Callable[[str], str]:
    """Load the language model and return a function that replies to a prompt."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype="float32")

    def generate(prompt: str) -> str:
        inputs = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        # do_sample=False: the same question always gets the same answer.
        output = model.generate(**inputs, max_new_tokens=100, do_sample=False)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    return generate
