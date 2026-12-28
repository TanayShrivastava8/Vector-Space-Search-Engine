# Vector Space Search Engine

I built this text search engine from scratch in basic Python without NumPy, Scikit-learn, or NLTK. This is my first full end-to-end Python project from my 1st semester (B.Tech Mathematics and Computing).

## What each function in `vsm_ir_engine.py` does
1. `normalize_text(str_in)` - rejects non-strings with `TypeError`, removes punctuation, lowercases text, and splits it into words.
2. `build_vocabulary(docs)` - collects unique words, sorts them alphabetically, and maps each word to `0 .. n-1`.
3. `vectorize(tokens, vocab)` - turns one word list into a normalized term-frequency (TF) list of length `len(vocab)`, ignoring unknown words.
4. `dot_product(a, b)` - checks both lists have the same length, multiplies matching positions, and sums them.
5. `euclidean_norm(a)` - computes the vector length using square root.
6. `cosine_similarity(a, b)` - divides dot product by both lengths, returns `0.0` if either length is `0`, and keeps the score between `0.0` and `1.0`.
7. `search(query, corpus, min_score)` - runs all 6 functions, keeps results above `min_score`, and returns 1-indexed `(doc_id, score)` tuples sorted highest score first.

Note: the 10 AI safety and math sentences at the bottom of `vsm_ir_engine.py` are sample test data used for the interactive demo loop.

## How to run
```bash
# interactive search loop (type 'exit' to quit)
python3 vsm_ir_engine.py

# regression tests for bugs I hit while building this
python3 test_my_vsm.py
```

## What I plan to add next
- Sparse vectors and an inverted index so it avoids checking every document.
- TF-IDF weighting so common words like "the" have less weight.
