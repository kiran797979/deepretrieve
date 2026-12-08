# Architecture inspection

RAGFlow provides document ingestion, indexing, hybrid retrieval and agent workflows across several services. DSPy provides modules and optimizers for LM programs, including retrieval-augmented pipelines. DeepRetrieve focuses on a small, testable subset: document chunking, dual lexical/character indexes, rank fusion, reranking, exact citation verification and retrieval metrics. There is no existing DeepRetrieve codebase to preserve. Baseline test: **NOT RUN** before implementation.

The local pipeline runs in one Python process over a JSON document corpus. It stores document IDs and offsets alongside each passage so any returned citation can be checked against the source text. It does not call an LLM or require a paid API.
