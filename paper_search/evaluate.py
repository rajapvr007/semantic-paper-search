"""Compare keyword and meaning search on the 300 test questions."""

import csv
import sys
import time
from pathlib import Path
from statistics import mean, median

import matplotlib

matplotlib.use("Agg")  # Draw to a file, without opening a window.
import matplotlib.pyplot as plt

from paper_search.data import DATA_DIR, load_matches, load_papers, load_test_queries
from paper_search.keyword import KeywordSearch
from paper_search.meaning import INDEX_DIR, MeaningSearch, load_encoder

RESULTS_DIR = Path("results")


def precision_at_k(found: list[str], correct: set[str], k: int) -> float:
    """Of the k results shown, what share is correct?"""
    return len(set(found[:k]) & correct) / k


def recall_at_k(found: list[str], correct: set[str], k: int) -> float:
    """Of all the correct papers, what share did we find?"""
    return len(set(found[:k]) & correct) / len(correct)


def evaluate(
    engine, queries: dict[str, str], matches: dict[str, set[str]], k: int = 5
) -> dict[str, float]:
    """Run every question and return the average scores and typical search time."""
    engine.search("warm up", k)  # The first search is slower, so don't time it.
    precisions, recalls, times = [], [], []
    for query_id, question in queries.items():
        start = time.perf_counter()
        hits = engine.search(question, k)
        times.append((time.perf_counter() - start) * 1000)
        found = [hit.paper.id for hit in hits]
        precisions.append(precision_at_k(found, matches[query_id], k))
        recalls.append(recall_at_k(found, matches[query_id], k))
    return {"precision": mean(precisions), "recall": mean(recalls), "median_ms": median(times)}


def save_table(results: dict[str, dict[str, float]], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "precision_at_5", "recall_at_5", "median_ms"])
        for name, r in results.items():
            writer.writerow(
                [name, f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['median_ms']:.1f}"]
            )


def save_chart(results: dict[str, dict[str, float]], path: Path) -> None:
    names = list(results)
    recalls = [results[name]["recall"] * 100 for name in names]
    figure, axes = plt.subplots(figsize=(6, 2.4), layout="constrained")
    bars = axes.barh(names, recalls, height=0.45, color="#2a78d6")
    axes.bar_label(bars, fmt="%.1f%%", padding=5, color="#222222")
    axes.invert_yaxis()
    axes.set_xlim(0, 100)
    axes.set_xlabel("Recall@5 (%)", color="#555555")
    axes.set_title("Correct papers found in the top 5 results", loc="left")
    axes.spines[["top", "right", "bottom"]].set_visible(False)
    axes.tick_params(length=0)
    axes.grid(axis="x", color="#e5e5e5")
    axes.set_axisbelow(True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def print_differences(keyword, meaning, papers, queries, matches, count: int = 3) -> None:
    """Show questions where only one method found a correct paper in its top 5."""
    titles = {paper.id: paper.title for paper in papers}
    only_keyword, only_meaning = [], []
    for query_id, question in queries.items():
        correct = matches[query_id]
        by_keyword = correct & {hit.paper.id for hit in keyword.search(question)}
        by_meaning = correct & {hit.paper.id for hit in meaning.search(question)}
        if by_keyword and not by_meaning:
            only_keyword.append((question, titles[min(by_keyword)]))
        elif by_meaning and not by_keyword:
            only_meaning.append((question, titles[min(by_meaning)]))
    for name, examples in [("keyword", only_keyword), ("meaning", only_meaning)]:
        print(f"\nOnly {name} search found a correct paper: {len(examples)} questions")
        for question, title in examples[:count]:
            print(f"  Question: {question}\n  Paper:    {title}\n")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Titles contain characters such as α.
    papers = load_papers(DATA_DIR)
    queries = load_test_queries(DATA_DIR)
    matches = load_matches(DATA_DIR)
    keyword = KeywordSearch(papers)
    meaning = MeaningSearch(papers, load_encoder(), INDEX_DIR)

    results = {
        "Keyword": evaluate(keyword, queries, matches),
        "Meaning": evaluate(meaning, queries, matches),
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    save_table(results, RESULTS_DIR / "results.csv")
    save_chart(results, RESULTS_DIR / "comparison.png")
    print((RESULTS_DIR / "results.csv").read_text(encoding="utf-8"))
    print_differences(keyword, meaning, papers, queries, matches)


if __name__ == "__main__":
    main()
