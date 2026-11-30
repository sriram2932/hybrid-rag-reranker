"""Command line interface: ask a question, or just search the docs."""

import argparse
import sys

from .pipeline import RagPipeline


def build_parser():
    parser = argparse.ArgumentParser(
        prog="rag",
        description="Hybrid RAG over the sample construction docs.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ask_parser = subparsers.add_parser("ask", help="Answer a question with citations.")
    ask_parser.add_argument("question", help="The question to answer.")
    ask_parser.add_argument("--top", type=int, default=3, help="How many sources to use.")

    search_parser = subparsers.add_parser("search", help="Show ranked results with scores.")
    search_parser.add_argument("query", help="The search query.")
    search_parser.add_argument("--top", type=int, default=5, help="How many results to show.")
    return parser


def cmd_search(pipeline, query, top_k):
    results = pipeline.search(query, top_k=top_k)
    if not results:
        print("No matching docs found.")
        return 0
    for result in results:
        print(f"[{result['rank']}] {result['title']} ({result['id']})")
        print(f"    score={result['score']} bm25={result['bm25']} vector={result['vector']} fusion={result['fusion']} overlap={result['overlap']}")
        print(f"    {result['snippet']}")
    return 0


def cmd_ask(pipeline, question, top_k):
    answer = pipeline.ask(question, top_k=top_k)
    print(answer["answer"])
    print()
    print(f"Answered with the {answer['client']} client.")
    print("Sources:")
    for result in answer["sources"]:
        print(f"  [{result['rank']}] {result['title']} ({result['id']}) score={result['score']}")
    if not answer["sources"]:
        print("  (none)")
    return 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    pipeline = RagPipeline()
    if args.command == "search":
        return cmd_search(pipeline, args.query, args.top)
    return cmd_ask(pipeline, args.question, args.top)


if __name__ == "__main__":
    sys.exit(main())
