"""Search and evaluate the local document corpus."""

import argparse
import json
import os
from pathlib import Path

from .core import Document, Retriever, evaluate


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path,
                        default=Path(os.environ.get("DEEPRETRIEVE_CORPUS", str(root / "data/documents.json"))))
    sub = parser.add_subparsers(dest="command", required=True)
    search = sub.add_parser("search")
    search.add_argument("query")
    search.add_argument("--mode", choices=["word", "char", "hybrid"], default="hybrid")
    search.add_argument("-k", type=int, default=3)
    comparison = sub.add_parser("evaluate")
    comparison.add_argument("--cases", type=Path, default=root / "data/evaluation.json")
    comparison.add_argument("--output", type=Path)
    args = parser.parse_args()
    documents = [Document(**row) for row in json.loads(args.corpus.read_text(encoding="utf-8"))]
    retriever = Retriever(documents)
    if args.command == "search":
        result = retriever.search(args.query, args.k, args.mode)
    else:
        cases = json.loads(args.cases.read_text(encoding="utf-8"))
        result = evaluate(retriever, cases)
    output = json.dumps(result, ensure_ascii=True, indent=2)
    if args.command == "evaluate" and args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
