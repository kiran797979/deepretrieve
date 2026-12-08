# Contribution boundary

- Original: offset-preserving chunker, dual-index retrieval pipeline, rank fusion, coverage reranking, citation verification, evaluation harness, CLI and tests.
- Inherited dependency: scikit-learn TF-IDF vectorizer and sparse matrix operations; NumPy/SciPy are transitive numerical dependencies.
- Architectural references only: RAGFlow and DSPy. No code from these repositories is included.
- Not implemented: dense embeddings, learned reranker, answer generation, claim-level entailment verification or service deployment.
