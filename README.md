# DeepRetrieve

DeepRetrieve is a small, reproducible multilingual search system. It addresses a common retrieval problem: exact word matching can miss spelling variants, while retrieved text needs traceable citations. It builds word and character TF-IDF indexes, combines their ranks, reranks by exact query coverage, and returns offsets into original documents.

## Architecture

```mermaid
flowchart LR
    D[JSON documents] --> C[Offset-preserving chunks]
    C --> W[Word TF-IDF]
    C --> H[Character TF-IDF]
    W --> F[Reciprocal-rank fusion]
    H --> F
    F --> R[Coverage reranker]
    R --> V[Source-offset citation check]
    V --> O[Ranked results and evaluation]
```

**Stack:** Python 3.12, scikit-learn 1.8.0, NumPy 2.4.2, SciPy 1.16.3. This local application has no server, database, model API, or secrets.

## Install and run

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m deepretrieve.cli search "photovolatic" -k 3
.\.venv\Scripts\python -m deepretrieve.cli evaluate --output results/evaluation.json
.\.venv\Scripts\python -m unittest discover -s tests -v
```

`DEEPRETRIEVE_CORPUS` or `--corpus path.json` selects a different JSON corpus. Each document needs `id`, `language`, and `text`. The search command accepts `--mode word|char|hybrid` and `-k`. Output fields are `document_id`, `language`, `start`, `end`, `quote`, `score`, and `citation_valid`. Offsets use Python Unicode string positions, not byte offsets.

## Measured local result

On six synthetic documents and nine hand-written English, Spanish and Hindi queries, including three misspellings, word search achieved recall@3 and MRR of **0.667**; character and hybrid search each achieved **1.000**. All returned citations matched the original document spans. These numbers describe this tiny demo set only. They do not establish general multilingual or semantic search quality. The evaluation data and script are included, so the result is reproducible. See [VALIDATION.md](VALIDATION.md).

## Decisions and limitations

Word TF-IDF captures exact token relevance. Character 2–4 grams recover some typo variants and work across the included scripts. Reciprocal-rank fusion combines nonzero candidate lists; a small token-coverage bonus reranks them. The citation verifier checks exact provenance of a returned span. It does **not** prove a generated answer or claim is supported by that span, because this project does not generate answers. Character n-grams are not semantic embeddings; cross-language translation and paraphrase may fail. The corpus is tiny, manually authored, and not an independent benchmark. In-memory indexes require a rebuild on each run.

Original implementation and inheritance are detailed in [CONTRIBUTIONS.md](CONTRIBUTIONS.md). RAGFlow and DSPy were inspected as references; their code is not vendored. See [UPSTREAM.md](UPSTREAM.md) for commits and licenses.
