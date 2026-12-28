import json
from dataclasses import replace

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


def test_a_variant_uses_another_key_and_model_and_leaves_the_original_alone() -> None:
    llm, requests, _ = model(chat("{}"), chat("{}"), chat("{}"))
    llm.variant(api_key="for this request", chat_model="another-model").json("s", "u", {})
    llm.variant().json("s", "u", {})
    llm.json("s", "u", {})
    assert [r.headers["authorization"] for r in requests] == ["Bearer for this request", "Bearer key", "Bearer key"]
    assert [json.loads(r.content)["model"] for r in requests] == ["another-model", "a-model", "a-model"]


def test_the_settings_come_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CITED_MODEL", "first, second")
    monkeypatch.setenv("CITED_TRIES", "2")
    settings = Settings.from_env()
    assert (settings.chat_model, settings.models, settings.tries) == ("first", ("first", "second"), 2)


def test_the_number_of_tries_can_be_lowered() -> None:
    llm, requests, _ = model(httpx.Response(429), httpx.Response(429))
    with pytest.raises(ModelError):
        OpenAICompatible(replace(SETTINGS, tries=2), llm._client, lambda _: None).json("s", "u", {})
    assert len(requests) == 2


def test_the_error_says_what_the_server_said_but_never_the_key() -> None:
    refused = httpx.Response(403, json={"error": {"message": "Add a card first. You sent key."}})
    with pytest.raises(ModelError) as caught:
        model(refused)[0].json("s", "u", {})
    assert str(caught.value) == 'chat/completions: 403 {"error":{"message":"Add a card first. You sent [key]."}}'


def test_a_server_that_does_not_answer_is_named_by_its_failure() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    llm = OpenAICompatible(SETTINGS, httpx.Client(transport=httpx.MockTransport(handle)), lambda _: None)
    with pytest.raises(ModelError, match="chat/completions: ConnectError"):
        llm.json("s", "u", {})
