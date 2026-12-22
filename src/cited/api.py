"""REST API: ask a question, search the sections, and work through the answers that wait for a person."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from . import __version__
from .agent import Agent
from .llm import ModelError


class Question(BaseModel):
    question: str = Field(min_length=5, max_length=600)


class Review(BaseModel):
    decision: Literal["approve", "reject"]
    answer: str | None = Field(default=None, max_length=3000)


def create_app(agent: Agent) -> FastAPI:
    app = FastAPI(title="Cited", version=__version__, description="Answers with proof from Canadian privacy and AML law.")
    waiting: dict[str, dict[str, Any]] = {}

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "sections": len(agent.index.sections)}

    @app.get("/search")
    def search(
        q: str = Query(min_length=2, max_length=300), act: str | None = None, k: int = Query(6, ge=1, le=20)
    ) -> list[dict]:
        return [
            {"section": h.section.id, "title": h.section.title, "text": h.section.text, "score": round(h.score, 4)}
            for h in agent.index.search(q, k=k, act=act)
        ]

    @app.post("/ask")
    def ask(body: Question) -> dict[str, Any]:
        try:
            result = agent.ask(body.question)
        except ModelError as error:
            raise HTTPException(502, "The language model is not available. Try again.") from error
        if result["status"] != "needs_review":
            return result
        waiting[result["review_id"]] = result
        # The person who asked learns that a human is looking at it, never the unverified draft.
        return {"status": "needs_review", "review_id": result["review_id"]}

    @app.get("/reviews")
    def reviews() -> list[dict[str, Any]]:
        return list(waiting.values())

    @app.post("/reviews/{review_id}")
    def decide(review_id: str, body: Review) -> dict[str, Any]:
        if review_id not in waiting:
            raise HTTPException(404, "No answer is waiting under this id.")
        result = agent.review(review_id, body.decision, body.answer)
        del waiting[review_id]
        return result

    return app
