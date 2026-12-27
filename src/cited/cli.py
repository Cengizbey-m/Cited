"""Command line: cited ingest | search | ask | eval | serve | mcp"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

from .index import Index
from .llm import ModelError, OpenAICompatible, Settings
from .store import build, data_dir, open_index

if TYPE_CHECKING:  # taking a second to import, so only the commands that need it do
    from .agent import Agent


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
    evaluate.add_argument("--url", help="with --answers: measure a running server instead of starting an agent here")
    evaluate.add_argument("--model", help="with --url: one of the models that server offers")
    evaluate.add_argument("--min-recall", type=float, default=0.0, help="exit 1 when vector recall@5 falls below this")
    serve = commands.add_parser("serve", help="start the page and the REST API")
    serve.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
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
    if args.command == "serve":
        return _serve(args.port)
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
    print(json.dumps(_agent(index).ask(args.question), ensure_ascii=False, indent=2))
    return 0


def _agent(index: Index) -> Agent:
    from .agent import Agent

    return Agent(index, OpenAICompatible())


def _serve(port: int) -> int:
    import uvicorn

    from .access import Access
    from .api import create_app

    def load() -> Agent:
        index = open_index()
        index.search("warm up")  # loads the embedding model
        return _agent(index)

    access = Access.from_env()
    agent = ThreadPoolExecutor(1).submit(load)  # the page is there at once, questions wait until this is done
    app = create_app(agent.result, access, Settings.from_env().models)
    uvicorn.run(app, host="0.0.0.0", port=port, access_log=not access.demo)  # noqa: S104  # runs inside a container
    return 0


def _evaluate(index: Index, args: argparse.Namespace) -> int:
    from . import evaluate
    from .evaluate import answers, load_cases, retrieval, sample

    cases = load_cases(data_dir() / "questions.jsonl")
    report: dict[str, Any] = {"questions": len(cases), "sections": len(index.sections), "retrieval": retrieval(index, cases)}
    if args.answers:
        report["model"] = args.model or Settings.from_env().chat_model
        asked = sample(cases, args.sample)
        report["asked"] = len(asked)
        ask = evaluate.over_http(args.url, args.model) if args.url else _agent(index).ask
        report["answers"] = answers(ask, index, asked, log=lambda line: print(line, file=sys.stderr))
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
