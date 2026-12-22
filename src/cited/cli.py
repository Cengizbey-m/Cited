"""Command line: cited ingest | search | ask | eval | serve | mcp"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from typing import Any

from .agent import Agent
from .evaluate import answers, load_cases, retrieval, sample
from .index import Index
from .llm import ModelError, OpenAICompatible, Settings
from .store import build, data_dir, open_index


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cited", description="Answers about Canadian privacy and AML law, with proof.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("ingest", help="download the acts and rebuild the index")
    search = commands.add_parser("search", help="find sections, no language model involved")
    search.add_argument("question")
    search.add_argument("--act", choices=["PIPEDA", "PCMLTFA", "PCMLTFR"])
    search.add_argument("--mode", choices=["vector", "bm25", "hybrid"], default="vector")
    search.add_argument("-k", type=int, default=5)
    ask = commands.add_parser("ask", help="ask the agent")
    ask.add_argument("question")
    evaluate = commands.add_parser("eval", help="measure retrieval, and with --answers the whole agent")
    evaluate.add_argument("--answers", action="store_true", help="also run every question through the language model")
    evaluate.add_argument("--sample", type=int, default=0, help="with --answers: only this many questions, spread over all kinds")
    evaluate.add_argument("--min-recall", type=float, default=0.0, help="exit 1 when vector recall@5 falls below this")
    serve = commands.add_parser("serve", help="start the REST API")
    serve.add_argument("--port", type=int, default=8000)
    commands.add_parser("mcp", help="start the MCP server on stdio")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]  # section ids contain typographic quotes
    try:
        return _run(args)
    except ModelError as error:
        print(f"model error: {error}", file=sys.stderr)
        return 2


def _run(args: argparse.Namespace) -> int:
    if args.command == "ingest":
        print(f"{build()} sections indexed in {data_dir()}")
        return 0
    index = open_index()
    if args.command == "search":
        for hit in index.search(args.question, k=args.k, mode=args.mode, act=args.act):
            print(f"{hit.score:6.3f}  {hit.section.id}  {hit.section.title}\n        {hit.section.text[:160]}")
        return 0
    if args.command == "mcp":
        from .mcp_server import create_server

        create_server(index).run("stdio")
        return 0
    if args.command == "eval":
        return _evaluate(index, args)
    agent = Agent(index, OpenAICompatible())
    if args.command == "serve":
        import uvicorn

        from .api import create_app

        uvicorn.run(create_app(agent), host="0.0.0.0", port=args.port)  # noqa: S104  # runs inside a container
        return 0
    print(json.dumps(agent.ask(args.question), ensure_ascii=False, indent=2))
    return 0


def _evaluate(index: Index, args: argparse.Namespace) -> int:
    cases = load_cases(data_dir() / "questions.jsonl")
    report: dict[str, Any] = {"questions": len(cases), "sections": len(index.sections), "retrieval": retrieval(index, cases)}
    if args.answers:
        report["model"] = Settings.from_env().chat_model
        asked = sample(cases, args.sample)
        report["asked"] = len(asked)
        report["answers"] = answers(Agent(index, OpenAICompatible()), asked, log=lambda line: print(line, file=sys.stderr))
    text = json.dumps(report, ensure_ascii=False, indent=2)
    (data_dir() / "results.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    recall = report["retrieval"]["vector"]["recall@5"]
    if recall < args.min_recall:
        print(f"recall@5 is {recall}, below the {args.min_recall} gate", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
