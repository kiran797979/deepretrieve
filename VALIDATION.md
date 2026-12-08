# Validation — 2026-12-08

Environment: Windows, Python 3.12, scikit-learn 1.8.0, NumPy 2.4.2, SciPy 1.16.3.

- Unit/integration tests: `py -3.12 -m unittest discover -s tests -v` → **PASS, 4 tests**. Covered English/Spanish/Hindi search, source offsets and tamper rejection, ranking modes, evaluation, and validation.
- CLI experiment: `py -3.12 -m deepretrieve.cli evaluate --output results/evaluation.json` → **PASS**, nine hand-written queries over six synthetic documents. Metrics: word recall@3 0.6667, MRR 0.6667; character and hybrid recall@3 1.0000, MRR 1.0000. Citation span validity 1.0000 for all modes.
- A Windows cp1252 stdout failure was detected and fixed by emitting ASCII-safe JSON escape sequences. The evaluation output file is machine-readable JSON.

The evaluation data is small and partially overlaps document wording. Three typo queries distinguish the methods, but no claim of broad retrieval quality is warranted. No RAGFlow or DSPy runtime was executed.
