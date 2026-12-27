"""Model Context Protocol server: lets any MCP client (Claude Code, an IDE, another agent) search and read the acts."""

from __future__ import annotations

from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

from .check import problems
from .index import Index


def create_server(index: Index) -> MCPServer:
    server = MCPServer(
        "cited",
        instructions="Canadian privacy (PIPEDA) and anti-money-laundering law (PCMLTFA, PCMLTFR). Cite sections by their id.",
    )

    @server.tool()
    def search_law(
        question: str, act: Literal["PIPEDA", "PCMLTFA", "PCMLTFR"] | None = None, limit: int = 5
    ) -> list[dict[str, Any]]:
        """Find the sections that answer a plain-language question. Returns ids, titles and the start of each text."""
        hits = index.search(question, k=max(1, min(limit, 10)), act=act)
        return [{"section": h.section.id, "title": h.section.title, "text": h.section.text[:400]} for h in hits]

    @server.tool()
    def read_section(section: str) -> dict[str, Any]:
        """Read one section in full by its id, for example "PIPEDA s. 10.1(1)"."""
        found = index.by_id.get(section.strip())
        if found is None:
            near = [i for i in index.by_id if i.startswith(section.strip())][:10]
            return {"error": "unknown section", "did_you_mean": near}
        return {"section": found.id, "title": found.title, "part": found.part, "text": found.text}

    @server.tool()
    def check_answer(answer: str, citations: list[dict[str, str]]) -> dict[str, Any]:
        """Check your own answer before you give it. Each citation needs "section" (an id) and "quote" (word for word).
        Finds unknown sections, quotes that are not in their section, and numbers that are nowhere in the cited text."""
        found = problems({"answer": answer, "citations": citations}, index.by_id)
        return {"proved": not found, "problems": found}

    return server
