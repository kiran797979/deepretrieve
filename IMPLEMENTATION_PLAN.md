# Implementation plan

1. Build deterministic chunking with source offsets and multilingual-safe character retrieval.
2. Fuse word and character TF-IDF ranks, then rerank by exact query coverage.
3. Verify citation spans against original source text and reject tampered evidence.
4. Evaluate lexical, character and hybrid rankings on a disjoint multilingual query set with recall and reciprocal rank.
5. Add CLI, tests, docs, CI and an independent Git repository.
