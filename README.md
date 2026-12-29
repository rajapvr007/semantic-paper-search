# Semantic Search for Scientific Papers

Search 5,183 scientific abstracts by **keyword** or by **meaning**, and get a short AI-written answer next to the sentences it came from.

The main question: **does searching by meaning really find better papers than matching words?** I measured it on 300 test questions with known correct papers.

![The search page showing an answer, its evidence and the top papers](docs/screenshot.jpg)

## Results

| Method | Recall@5 | Precision@5 | Median search time |
|---|---|---|---|
| Keyword (TF-IDF) | 63.7% | 13.9% | 6.4 ms |
| **Meaning (embeddings + FAISS)** | **73.8%** | **16.4%** | 7.3 ms |

![Bar chart of Recall@5 for both methods](results/comparison.png)

- **Recall@5** is the share of the correct papers that appear in the top 5, averaged over all questions.
- **Precision@5** looks low because 277 of the 300 questions have only one correct paper. A perfect search would score 22.6%.
- Both methods are about equally fast here. Times are from one desktop computer (Intel i9-12900K, no graphics card).

### Neither method always wins

Meaning search alone found a correct paper for 48 questions. Keyword search alone did so for 20.

| Question | Found only by | Why it probably won |
|---|---|---|
| 0-dimensional biomaterials show inductive properties. | Meaning | The correct paper shares no searchable words with the question |
| A deficiency of vitamin B12 increases blood levels of homocysteine. | Meaning | The paper is about folic acid, a related vitamin |
| Activation of PPM1D suppresses p53 function. | Keyword | The exact gene name is in the title |

## How it works

1. **Keyword search** gives each word a TF-IDF weight, so rare words count more, then compares the question with every paper using cosine similarity.
2. **Meaning search** uses `all-MiniLM-L6-v2` to turn each paper into 384 numbers. FAISS finds the papers closest to the question.
3. **The answer** uses the 5 sentences closest to the question from the top 5 papers. `Qwen2.5-1.5B-Instruct` writes a short answer from them. The code, not the AI model, supplies the quoted sentences and paper numbers. If no sentence is similar enough, it refuses to answer.

Everything runs on your own computer. No graphics card or paid service is needed.

## Run it

You need Python 3.12 (the version this was tested with). These commands are for Windows PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m paper_search.data
.venv\Scripts\python -m streamlit run app.py
```

The first search takes a few minutes, because it downloads the search model and processes every paper. The first answer downloads a 3.1 GB model.

Repeat the comparison:

```powershell
.venv\Scripts\python -m paper_search.evaluate
```

Run the tests:

```powershell
.venv\Scripts\python -m pytest
```

## Limits

- **The written answers can be wrong.** I tried 10 questions. All 3 off-topic ones were refused, but 3 of the 7 real ones got flawed answers. Always check the sentences shown below the answer.
- **Long papers are cut off.** The search model reads only the first 256 tokens, which cuts off 71% of the papers.
- **The test questions are scientific claims**, not everyday questions, so results on everyday questions may differ.
- **The off-topic limit (0.5) was chosen by hand** from a few trial questions.

## What I would try next

- Combine both search methods, since each finds papers the other misses.
- Split long papers into parts, so the search model can read all of them.

## Project files

| File | Job |
|---|---|
| `paper_search/data.py` | Downloads and loads the papers, questions and correct matches |
| `paper_search/keyword.py` | Keyword search |
| `paper_search/meaning.py` | Meaning search |
| `paper_search/evaluate.py` | Measures and compares both methods |
| `paper_search/answer.py` | Picks evidence and writes the answer |
| `app.py` | The web page |

## Credits

Data: [SciFact](https://github.com/allenai/scifact) (Wadden et al., 2020), in the format from [BEIR](https://github.com/beir-cellar/beir).
