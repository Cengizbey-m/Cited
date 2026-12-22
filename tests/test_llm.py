import json

import httpx
import pytest

from cited.llm import ModelError, OpenAICompatible, Settings

SETTINGS = Settings("http://model.test/v1", "key", "a-model", 5, "low")


def chat(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def model(*responses: httpx.Response) -> tuple[OpenAICompatible, list[httpx.Request], list[float]]:
    queue, requests, pauses = list(responses), [], []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return queue.pop(0)

    client = httpx.Client(transport=httpx.MockTransport(handle))
    return OpenAICompatible(SETTINGS, client, pauses.append), requests, pauses


def test_asks_for_json_that_follows_the_schema() -> None:
    llm, requests, _ = model(chat('{"in_scope": true}'))
    assert llm.json("system", "user", {"type": "object"}) == {"in_scope": True}
    body = json.loads(requests[0].content)
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["reasoning_effort"] == "low"
    assert requests[0].headers["authorization"] == "Bearer key"


def test_waits_as_long_as_the_server_asks() -> None:
    llm, requests, pauses = model(httpx.Response(429, headers={"retry-after": "7"}), httpx.Response(503), chat("{}"))
    assert llm.json("s", "u", {}) == {}
    assert (len(requests), pauses) == (3, [7.0, 4.0])


def test_gives_up_after_five_tries() -> None:
    llm, requests, pauses = model(*[httpx.Response(429)] * 5)
    with pytest.raises(ModelError):
        llm.json("s", "u", {})
    assert (len(requests), pauses) == (5, [15.0, 30.0, 45.0, 60.0])


@pytest.mark.parametrize("response", [chat("not json"), chat("[1]"), httpx.Response(200, json={}), httpx.Response(401)])
def test_anything_but_the_requested_json_is_an_error(response: httpx.Response) -> None:
    with pytest.raises(ModelError):
        model(response)[0].json("s", "u", {})
