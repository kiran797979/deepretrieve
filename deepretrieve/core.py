"""Local hybrid retrieval with source-offset citations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from sklearn.feature_extraction.text import TfidfVectorizer


@dataclass(frozen=True)
class Document:
    id: str
    language: str
    text: str


@dataclass(frozen=True)
class Passage:
    document_id: str
    language: str
    start: int
    end: int
    text: str


def chunk_documents(documents: list[Document], max_chars: int = 500, overlap: int = 50) -> list[Passage]:
    if max_chars < 30 or not 0 <= overlap < max_chars:
        raise ValueError("invalid chunk size or overlap")
    if len({d.id for d in documents}) != len(documents):
        raise ValueError("document IDs must be unique")
    passages = []
    for document in documents:
        if not document.id or not document.language or not document.text.strip():
            raise ValueError("documents require ID, language, and text")
        for match in re.finditer(r"\S(?:[^\n]*\S)?", document.text):
            block_start, block_end = match.span()
            start = block_start
            while start < block_end:
                end = min(start + max_chars, block_end)
                passages.append(Passage(document.id, document.language, start, end,
                                        document.text[start:end]))
                if end == block_end:
                    break
                start = end - overlap
    return passages


def verify_citation(documents: dict[str, Document], passage: Passage) -> bool:
    source = documents.get(passage.document_id)
    return bool(source and source.language == passage.language and
                0 <= passage.start < passage.end <= len(source.text) and
                source.text[passage.start:passage.end] == passage.text)


class Retriever:
    def __init__(self, documents: list[Document], max_chars: int = 500):
        self.documents = {doc.id: doc for doc in documents}
        self.passages = chunk_documents(documents, max_chars=max_chars)
        if not self.passages:
            raise ValueError("at least one passage is required")
        corpus = [p.text for p in self.passages]
        self.word = TfidfVectorizer(analyzer="word", token_pattern=r"(?u)\b\w+\b", sublinear_tf=True)
        self.char = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), sublinear_tf=True)
        self.word_matrix = self.word.fit_transform(corpus)
        self.char_matrix = self.char.fit_transform(corpus)

    def search(self, query: str, k: int = 5,
               mode: Literal["word", "char", "hybrid"] = "hybrid") -> list[dict]:
        if not isinstance(query, str) or not query.strip() or len(query) > 2000:
            raise ValueError("query must contain 1-2000 characters")
        if not 1 <= k <= 100 or mode not in {"word", "char", "hybrid"}:
            raise ValueError("invalid k or retrieval mode")
        word_scores = (self.word_matrix @ self.word.transform([query]).T).toarray().ravel()
        char_scores = (self.char_matrix @ self.char.transform([query]).T).toarray().ravel()
        word_rank = sorted(range(len(self.passages)), key=lambda i: (-word_scores[i], i))
        char_rank = sorted(range(len(self.passages)), key=lambda i: (-char_scores[i], i))
        if mode == "word":
            score = {i: float(word_scores[i]) for i in word_rank if word_scores[i] > 0}
        elif mode == "char":
            score = {i: float(char_scores[i]) for i in char_rank if char_scores[i] > 0}
        else:
            # Reciprocal-rank fusion, followed by a small exact-term coverage bonus.
            score = {}
            for rank, index in enumerate(word_rank):
                if word_scores[index] > 0:
                    score[index] = score.get(index, 0.0) + 1 / (60 + rank + 1)
            for rank, index in enumerate(char_rank):
                if char_scores[index] > 0:
                    score[index] = score.get(index, 0.0) + 1 / (60 + rank + 1)
            terms = set(re.findall(r"\w+", query.casefold()))
            for index in score:
                found = set(re.findall(r"\w+", self.passages[index].text.casefold()))
                score[index] += 0.01 * len(terms & found) / max(1, len(terms))
        ranking = sorted(score, key=lambda i: (-score[i], i))[:k]
        return [{"document_id": self.passages[i].document_id,
                 "language": self.passages[i].language,
                 "start": self.passages[i].start,
                 "end": self.passages[i].end,
                 "quote": self.passages[i].text,
                 "score": round(score[i], 6),
                 "citation_valid": verify_citation(self.documents, self.passages[i])}
                for i in ranking]


def evaluate(retriever: Retriever, cases: list[dict], k: int = 3) -> dict:
    if not cases:
        raise ValueError("evaluation cases required")
    report = {}
    for mode in ("word", "char", "hybrid"):
        hits = reciprocal = valid = 0.0
        rows = []
        for case in cases:
            results = retriever.search(case["query"], k=k, mode=mode)
            rank = next((n for n, row in enumerate(results, 1)
                         if row["document_id"] == case["document_id"]), None)
            hits += rank is not None
            reciprocal += 1 / rank if rank else 0
            valid += all(row["citation_valid"] for row in results)
            rows.append({"query": case["query"], "gold_document": case["document_id"],
                         "rank": rank, "retrieved": [row["document_id"] for row in results]})
        report[mode] = {f"recall@{k}": hits / len(cases), "mrr": reciprocal / len(cases),
                        "citation_valid_rate": valid / len(cases), "cases": rows}
    return report
