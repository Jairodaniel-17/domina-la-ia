# -*- coding: utf-8 -*-
"""practice/ch15_minimal_rag.py — Chapter 15: minimal RAG with no dependencies.

Run:  python ch15_minimal_rag.py
Requirements: standard library only.

What you practice:
  1. Indexing documents as vectors (bag of words, the poor cousin of embeddings).
  2. Retrieving by cosine similarity, like a semantic search engine.
  3. Seeing why a reranker (Chapter 15) matters: result order changes the answer.

Break something: add a distractor document that shares words with the query
but NOT its meaning, and see whether the system gets it wrong.
"""

import math
import re

DOCUMENTS = {
    "d1": "The KV cache stores the keys and values of tokens already processed so they aren't recomputed.",
    "d2": "Quantization to 4 bits cuts the memory needed to run a model.",
    "d3": "RAG searches a knowledge base for relevant documents and hands them to the model as context.",
    "d4": "Chunking splits long documents into pieces so you can index them in a vector database.",
    "d5": "A cross-encoder reranker reorders the retrieved candidates and improves final precision.",
}

QUERY = "How do I avoid badly cutting long documents for my search engine?"

def tokenize(text):
    return re.findall(r"[a-z0-9']+", text.lower())

def vectorize(text, vocabulary):
    """Bag of words: counts occurrences. No embeddings, no magic."""
    vec = {t: 0 for t in vocabulary}
    for t in tokenize(text):
        if t in vec:
            vec[t] += 1
    return vec

def cosine(a, b):
    num = sum(a[t] * b[t] for t in a)
    da = math.sqrt(sum(v * v for v in a.values()))
    db = math.sqrt(sum(v * v for v in b.values()))
    return num / (da * db) if da and db else 0.0

def main():
    vocabulary = set()
    for doc in DOCUMENTS.values():
        vocabulary.update(tokenize(doc))
    vocabulary.update(tokenize(QUERY))

    index = {k: vectorize(v, vocabulary) for k, v in DOCUMENTS.items()}
    q = vectorize(QUERY, vocabulary)

    scores = sorted(
        ((cosine(q, v), k) for k, v in index.items()), reverse=True
    )

    print("=" * 62)
    print(f"Query: {QUERY}")
    print("=" * 62)
    print("\n[1] Cosine similarity of the query against each document:")
    for s, k in scores:
        print(f"    {k}  {s:.3f}  | {DOCUMENTS[k][:58]}...")

    print("\n[2] Simple retrieval: the top result goes to the model as context")
    best = scores[0][1]
    print(f"    Chosen context -> {DOCUMENTS[best]}")

    print("\n[3] Reranking: here d4 wins because it shares the words 'long' and")
    print("    'documents' with the query, not because the question was understood.")
    print("    Look at d3 (RAG): it almost ties d4 just by sharing 'documents' and")
    print("    'for'. The chapter's cross-encoder is there to judge by meaning.")

    print("\nBreak something: add the document")
    print("  'Long documents for my search engine badly need a new filing cabinet.'")
    print("and see whether the system can tell it apart from the right meaning.")
    print("What you just felt is the difference between counting words and")
    print("understanding meaning: that's why real embeddings exist.")

if __name__ == "__main__":
    main()
