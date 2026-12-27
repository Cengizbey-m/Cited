import asyncio
import json
from typing import Any

from mcp import Client

from cited.index import Index
from cited.mcp_server import create_server


def call(index: Index, tool: str, **arguments: Any) -> Any:
    async def run() -> Any:
        async with Client(create_server(index)) as client:
            return await client.call_tool(tool, arguments)

    result = asyncio.run(run())
    return [json.loads(block.text) for block in result.content]


def test_a_client_can_discover_the_tools(index: Index) -> None:
    async def run() -> list[str]:
        async with Client(create_server(index)) as client:
            return [tool.name for tool in (await client.list_tools()).tools]

    assert asyncio.run(run()) == ["search_law", "read_section", "check_answer"]


def test_search_returns_citable_ids(index: Index) -> None:
    found = call(index, "search_law", question="how many days", limit=1)
    assert json.dumps(found).count("PIPEDA s. 8(3)") == 1


def test_read_section_returns_the_full_text_or_suggestions(index: Index) -> None:
    assert "thirty days" in json.dumps(call(index, "read_section", section="PIPEDA s. 8(3)"))
    assert "PIPEDA s. 10.1(1)" in json.dumps(call(index, "read_section", section="PIPEDA s. 10.1"))


def test_an_agent_can_have_its_own_answer_checked(index: Index) -> None:
    quote = {"section": "PIPEDA s. 8(3)", "quote": "not later than thirty days after receipt of the request"}
    [right] = call(index, "check_answer", answer="Within 30 days.", citations=[quote])
    [wrong] = call(index, "check_answer", answer="Within 45 days.", citations=[quote])
    assert right == {"proved": True, "problems": []}
    assert (wrong["proved"], "45" in wrong["problems"][0]) == (False, True)
