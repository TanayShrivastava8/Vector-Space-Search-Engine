# Vector Space Search Engine

A text search engine built from scratch in pure Python (no NumPy, Scikit-learn, or NLTK). This is my first full end-to-end Python project from 1st semester (B.Tech Mathematics and Computing).

---

## What each function in `vsm_ir_engine.py` does

1. **`normalize_text(str_in)`** — Rejects non-strings (`TypeError`), removes punctuation, lowercases text, and splits it into words.
2. **`build_vocabulary(docs)`** — Collects unique words, sorts them alphabetically, and maps each word to `0 .. n-1`.
3. **`vectorize(tokens, vocab)`** — Turns one word list into a normalized term-frequency (TF) list of length `len(vocab)`, ignoring unknown words.
4. **`dot_product(a, b)`** — Checks both lists have the same length, multiplies matching positions, and sums them.
5. **`euclidean_norm(a)`** — Computes the vector length using square root.
6. **`cosine_similarity(a, b)`** — Divides dot product by both lengths, returns `0.0` if either length is `0`, and clamps the score to `[0.0, 1.0]`.
7. **`search(query, corpus, min_score)`** — Runs all 6 functions, keeps results above `min_score`, and returns 1-indexed `(doc_id, score)` tuples sorted highest score first.

> **Note:** The 10 AI safety and math sentences at the bottom of `vsm_ir_engine.py` are sample test data used for the interactive demo loop.

---

## How to run

```bash
# Run the interactive search loop (type 'exit' to quit)
python3 vsm_ir_engine.py

# Run regression tests for bugs I hit while building this
python3 test_my_vsm.py
```
### Example Output

```text
What do you want to search about ?
reward model
#1 | Score: 0.4743 | Reward hacking happens when a model exploits loopholes in its reward function instead of achieving the intended goal.
#2 | Score: 0.1768 | Red teaming systematically tests a model with adversarial prompts to uncover unsafe behavior or failure modes.
#3 | Score: 0.1667 | Mechanistic interpretability aims to reverse engineer neural network weights to understand how a model computes answers.
#4 | Score: 0.1581 | Distribution shift causes a model to fail when test data differs from the training data distribution.
#5 | Score: 0.1361 | Sycophancy is the failure mode where a language model agrees with a user even when the user is wrong.
What do you want to search about ?
banana
No Matching Documents Found
What do you want to search about ?
exit
```

---

## Note on AI Usage

I built the core project on my own—all 7 functions in `vsm_ir_engine.py` were written by me. I used AI as a mentor and debugging reviewer to spot logical errors and edge cases (which I fixed myself), and to help format `test_my_vsm.py` and this `README.md`. The checks in `test_my_vsm.py` are based on real bugs I ran into while building it.

---

## What I plan to add next

* Sparse vectors and an inverted index so it avoids checking every document.
* TF-IDF weighting so common words like `"the"` have less weight.
