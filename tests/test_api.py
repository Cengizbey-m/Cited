from fastapi.testclient import TestClient

from cited.agent import Agent
from cited.api import create_app
from cited.index import Index
from cited.llm import ModelError
from conftest import GOOD, ScriptedModel, draft, plan

INVENTED = draft("You have 45 days.", ("PIPEDA s. 8(3)", "not later than forty-five days after receipt"))


def client(index: Index, *replies: dict | Exception) -> TestClient:
    return TestClient(create_app(Agent(index, ScriptedModel(*replies))))


def test_health_and_search_need_no_model(index: Index) -> None:
    api = client(index)
    assert api.get("/health").json() == {"status": "ok", "sections": 4}
    found = api.get("/search", params={"q": "how many days", "k": 1}).json()
    assert [f["section"] for f in found] == ["PIPEDA s. 8(3)"]


def test_ask_returns_the_answer_with_its_proof(index: Index) -> None:
    body = client(index, plan("time limit"), GOOD).post("/ask", json={"question": "How many days do we have?"}).json()
    assert body["status"] == "answered"
    assert body["citations"][0]["quote"] == "not later than thirty days after receipt of the request"


def test_an_unverified_draft_goes_to_the_reviewer_and_not_to_the_user(index: Index) -> None:
    api = client(index, plan("time limit"), INVENTED, INVENTED)
    body = api.post("/ask", json={"question": "How many days do we have?"}).json()
    assert set(body) == {"status", "review_id"}
    assert api.get("/reviews").json()[0]["draft"]["answer"] == "You have 45 days."
    decided = api.post(f"/reviews/{body['review_id']}", json={"decision": "approve", "answer": "You have thirty days."})
    assert decided.json()["answer"] == "You have thirty days."
    assert api.get("/reviews").json() == []


def test_bad_requests_are_refused(index: Index) -> None:
    api = client(index)
    assert api.post("/ask", json={"question": "Hi"}).status_code == 422
    assert api.post("/reviews/unknown", json={"decision": "approve"}).status_code == 404
    assert api.post("/reviews/unknown", json={"decision": "maybe"}).status_code == 422


def test_a_dead_model_is_a_502_without_details(index: Index) -> None:
    response = client(index, ModelError("http://internal:1234 refused")).post("/ask", json={"question": "How many days?"})
    assert response.status_code == 502
    assert "internal" not in response.text
