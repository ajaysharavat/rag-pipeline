from __future__ import annotations

import argparse
import os
from pathlib import Path

from dotenv import load_dotenv

from rag.engine import RAGEngine, create_engine


ROOT = Path(__file__).resolve().parent


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description="Retrieval-Augmented Generation CLI")
    parser.add_argument("--ask", metavar="QUESTION", help="Ask a question")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--show-sources", action="store_true")
    parser.add_argument("--reindex", action="store_true")
    args = parser.parse_args()

    engine = create_engine(
        docs_dir=str(ROOT / "data" / "docs"),
        index_dir=str(ROOT / "data" / "index"),
        include_pdf=os.getenv("ENABLE_PDF", "false").lower() == "true",
        api_key=os.getenv("GEMINI_API_KEY"),
    )

    if args.reindex:
        print(engine.reindex())

    if not args.ask:
        print("RAG CLI ready. Use --ask \"your question\" or --reindex.")
        return

    engine.reindex()
    result = engine.ask(args.ask, args.top_k)
    print(result["answer"])
    if args.show_sources:
        for index, source in enumerate(result["sources"], start=1):
            print(f"[{index}] {source['record']} ({source['source']})")


if __name__ == "__main__":
    main()
