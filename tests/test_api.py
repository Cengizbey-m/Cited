import json
from typing import Any

import pytest
from fastapi.testclient import TestClient

from cited.access import Access
from cited.agent import Agent
from cited.api import create_app
from cited.index import Index
from cited.llm import ModelError
from conftest import GOOD, ScriptedModel, draft, plan

INVENTED = draft("You have 45 days.", ("PIPEDA s. 8(3)", "not later than forty-five days after receipt"))
QUESTION = {"question": "How many days do we have?"}
DEMO = Access(demo=True, per_hour=2, per_day=100, key_header="x-token")


def client(index: Index, *replies: dict | Exception, access: Access | None = None) -> TestClient:
    agent = Agent(index, ScriptedModel(*replies))
    api = TestClient(create_app(lambda: agent, access or Access(), models=("small", "large")))
    api.scripted = agent.model  # type: ignore[attr-defined]
    return api


def stream(api: TestClient, **headers: str) -> list[dict[str, Any]]:
    response = api.post("/ask/stream", json=QUESTION, headers=headers)
    assert response.status_code == 200
    return [json.loads(line) for line in response.text.splitlines()]


def test_health_and_search_need_no_model(index: Index) -> None:
    api = client(index)
    assert api.get("/health").json() == {"status": "ok", "sections": 4}
    [found] = api.get("/search", params={"q": "how many days", "k": 1}).json()
    assert found["section"] == "PIPEDA s. 8(3)"
    assert found["url"] == "https://laws-lois.justice.gc.ca/eng/acts/P-8.6/section-8.html"


def test_ask_returns_the_answer_with_its_proof(index: Index) -> None:
    body = client(index, plan("time limit"), GOOD).post("/ask", json=QUESTION).json()
    assert body["status"] == "answered"
    assert body["citations"][0]["quote"] == "not later than thirty days after receipt of the request"


def test_an_unverified_draft_goes_to_the_reviewer_and_not_to_the_user(index: Index) -> None:
    api = client(index, plan("time limit"), INVENTED, INVENTED)
    body = api.post("/ask", json=QUESTION).json()
    assert set(body) == {"status", "review_id"}
    assert api.get("/reviews").json()[0]["draft"]["answer"] == "You have 45 days."
    decided = api.post(f"/reviews/{body['review_id']}", json={"decision": "approve", "answer": "You have thirty days."})
    assert decided.json()["answer"] == "You have thirty days."
    assert api.get("/reviews").json() == []


def test_the_stream_tells_every_step_and_ends_with_the_proof(index: Index) -> None:
    steps = stream(client(index, plan("time limit"), GOOD))
    assert [s["step"] for s in steps] == ["plan", "retrieve", "answer", "verify", "finish"]
    assert steps[1]["sections"][0] == {"section": "PIPEDA s. 8(3)", "title": "Time limit"}
    checked = steps[3]
    law = checked["law"]["PIPEDA s. 8(3)"]
    assert law["act"] == "Personal Information Protection and Electronic Documents Act"
    start, end = checked["proof"]["citations"][0]["place"]
    assert law["text"][start:end] == "not later than thirty days after receipt of the request"
    assert steps[-1]["result"]["status"] == "answered"


def test_the_stream_does_not_show_a_rejected_draft_outside_the_demo(index: Index) -> None:
    replies = plan("time limit"), INVENTED, INVENTED
    real, demo = client(index, *replies), client(index, *replies, access=DEMO)
    assert "You have 45 days" not in json.dumps(stream(real))
    shown = stream(demo)
    assert [s["draft"]["answer"] for s in shown if s["step"] == "verify"] == ["You have 45 days."] * 2
    assert shown[-1]["result"] == {"status": "needs_review", "review_id": shown[-1]["result"]["review_id"]}


def test_both_ways_of_asking_reach_the_reviewer(index: Index) -> None:
    api = client(index, plan("time limit"), INVENTED, INVENTED)
    review_id = stream(api)[-1]["result"]["review_id"]
    assert [r["review_id"] for r in api.get("/reviews").json()] == [review_id]


def test_visitors_of_the_demo_only_reach_their_own_review(index: Index) -> None:
    api = client(index, plan("time limit"), INVENTED, INVENTED, access=DEMO)
    review_id = stream(api)[-1]["result"]["review_id"]
    assert api.get("/reviews").status_code == 403
    assert api.post(f"/reviews/{review_id}", json={"decision": "reject"}).json()["status"] == "refused"


def test_a_demo_stops_after_its_allowance_and_search_goes_on(index: Index) -> None:
    api = client(index, *[plan(in_scope=False)] * 3, access=DEMO)
    codes = [api.post("/ask", json=QUESTION, headers={"x-forwarded-for": "1.1.1.1, 9.9.9.9"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    assert api.post("/ask/stream", json=QUESTION, headers={"x-forwarded-for": "1.1.1.1"}).status_code == 429
    assert api.post("/ask", json=QUESTION, headers={"x-forwarded-for": "2.2.2.2"}).status_code == 200
    assert api.get("/search", params={"q": "how many days"}, headers={"x-forwarded-for": "1.1.1.1"}).status_code == 200


def test_the_key_of_a_request_is_used_for_that_request(index: Index) -> None:
    api = client(index, plan(in_scope=False), plan(in_scope=False), access=DEMO)
    stream(api, **{"x-token": "secret"})
    api.post("/ask", json={**QUESTION, "model": "large"})
    assert api.scripted.variants == [("secret", None), (None, "large")]  # type: ignore[attr-defined]


def test_only_the_offered_models_can_be_chosen(index: Index) -> None:
    api = client(index)
    assert api.post("/ask", json={**QUESTION, "model": "the most expensive one"}).status_code == 422
    assert api.get("/about").json() == {"sections": 4, "models": ["small", "large"], "demo": False}


def test_a_changed_draft_can_be_checked_without_a_model(index: Index) -> None:
    api = client(index)
    changed = {"question": "", "answer": "Within 45 days.", "citations": GOOD["citations"]}
    report = api.post("/check", json=changed).json()
    assert report["problems"] == ["these numbers are in the answer but not in the cited text: 45"]
    assert report["citations"][0]["place"]
    assert api.post("/check", json={**changed, "answer": "x" * 5000}).status_code == 422


def test_a_changed_draft_may_still_only_cite_what_the_search_found(index: Index) -> None:
    draft = {"answer": GOOD["answer"], "citations": GOOD["citations"], "sections": ["PIPEDA s. 8(3)", "Bogus s. 1"]}
    api = client(index)
    assert api.post("/check", json=draft).json()["problems"] == []
    problem, *_ = api.post("/check", json={**draft, "sections": []}).json()["problems"]
    assert "'PIPEDA s. 8(3)' is not one of the sections" in problem


def test_bad_requests_are_refused(index: Index) -> None:
    api = client(index)
    assert api.post("/ask", json={"question": "Hi"}).status_code == 422
    assert api.post("/reviews/unknown", json={"decision": "approve"}).status_code == 404
    assert api.post("/reviews/unknown", json={"decision": "maybe"}).status_code == 422


def test_a_dead_model_is_reported_without_details(index: Index) -> None:
    down = ModelError("http://internal:1234 refused")
    response = client(index, down).post("/ask", json=QUESTION)
    assert response.status_code == 502
    assert "internal" not in response.text
    [last] = stream(client(index, down))
    assert last["step"] == "error"
    assert "internal" not in json.dumps(last)


def test_without_a_model_the_search_still_helps(index: Index) -> None:
    api = client(index, ModelError("down"), ModelError("down"), access=Access(per_hour=2))
    [last] = stream(api)
    failed, refused = api.post("/ask", json=QUESTION), api.post("/ask", json=QUESTION)
    assert (failed.status_code, refused.status_code) == (502, 429)
    for told in (last, failed.json()["detail"], refused.json()["detail"]):
        assert told["message"]
        assert told["found"][0]["section"] == "PIPEDA s. 8(3)"


def test_the_page_runs_nothing_that_is_not_its_own(index: Index) -> None:
    api = client(index)
    page = api.get("/")
    assert page.headers["content-type"].startswith("text/html")
    policy = page.headers["content-security-policy"]
    assert "default-src 'none'" in policy
    assert "unsafe" not in policy
    assert page.headers["x-content-type-options"] == "nosniff"
    assert api.get("/app.js").status_code == 200


@pytest.mark.parametrize("path", ["/../pyproject.toml", "/%2e%2e/api.py", "/api.py"])
def test_the_page_serves_only_its_own_folder(index: Index, path: str) -> None:
    assert client(index).get(path).status_code == 404


def test_why_the_model_failed_goes_to_the_log_and_not_to_the_visitor(index: Index, caplog: pytest.LogCaptureFixture) -> None:
    api = client(index, ModelError("chat/completions: 403 add a card"), ModelError("chat/completions: 429 slow down"))
    told = api.post("/ask", json=QUESTION).text + json.dumps(stream(api))
    assert "add a card" not in told and "slow down" not in told
    assert [r.getMessage() for r in caplog.records if r.name == "cited"] == [
        "No answer: chat/completions: 403 add a card",
        "No answer: chat/completions: 429 slow down",
    ]
