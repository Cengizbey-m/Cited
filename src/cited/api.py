"""REST API and the page in front of it: ask, watch the checks, search the sections, work through waiting answers."""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .access import Access, Allowance
from .check import examine
from .laws import NAME, Section
from .llm import ChatModel, ModelError

if TYPE_CHECKING:  # the agent takes a second to import; the page should not wait for it
    from .agent import Agent

log = logging.getLogger("cited")
WEB = Path(__file__).parent / "web"
OWN_FILES_ONLY = (
    "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data:; connect-src 'self'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
NO_MODEL = "The language model is not available right now."
ENOUGH = "That was your last question for this hour. The demo runs on a small free budget."


class Question(BaseModel):
    question: str = Field(min_length=5, max_length=600)
    model: str | None = None


class Citation(BaseModel):
    section: str = Field(max_length=100)
    quote: str = Field(max_length=2000)


class Draft(BaseModel):
    question: str = Field(default="", max_length=600)
    answer: str = Field(max_length=3000)
    citations: list[Citation] = Field(max_length=8)
    sections: list[str] | None = Field(default=None, max_length=50)  # what it may cite, everything if left out


class Review(BaseModel):
    decision: Literal["approve", "reject"]
    answer: str | None = Field(default=None, max_length=3000)


def create_app(ready: Callable[[], Agent], access: Access | None = None, models: Sequence[str] = ()) -> FastAPI:
    """`ready` hands over the agent, and may keep a request waiting while the index is still loading."""
    access = access or Access()
    allowance = Allowance(access.per_hour, access.per_day)
    waiting: dict[str, dict[str, Any]] = {}
    app = FastAPI(
        title="Cited", version=__version__, description="Answers with proof from Canadian privacy and AML law.", redoc_url=None
    )

    @app.middleware("http")
    async def headers(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        response = await call_next(request)
        path = request.url.path
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if path != "/docs":  # the API reference of FastAPI loads its viewer from a CDN
            response.headers["Content-Security-Policy"] = OWN_FILES_ONLY
        response.headers.setdefault("Cache-Control", "max-age=31536000, immutable" if path.startswith("/fonts/") else "no-cache")
        return response

    def admit(body: Question, request: Request) -> ChatModel | None:
        """Lets a question in, and picks the model that answers it. None is the model the server was started with."""
        if body.model and body.model not in models:
            raise HTTPException(422, f"Choose one of these models: {', '.join(models)}.")
        address = request.client.host if request.client else ""
        if not allowance.take(request.headers.get("x-forwarded-for", address).split(",")[0].strip()):
            raise HTTPException(429, instead(ENOUGH, body))
        key = request.headers.get(access.key_header) if access.key_header else None
        return ready().model.variant(key, body.model) if key or body.model else None

    def instead(message: str, body: Question) -> dict[str, Any]:
        """Without an answer there are still the sections to read."""
        hits = ready().index.search(body.question, k=3)
        return {"message": message, "found": [{"section": h.section.id, **_law(h.section)} for h in hits]}

    def shown(result: dict[str, Any]) -> dict[str, Any]:
        """What the person who asked may see: that a human is looking at the answer, never the unverified draft."""
        if result["status"] != "needs_review":
            return result
        waiting[result["review_id"]] = result
        return {"status": "needs_review", "review_id": result["review_id"]}

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "sections": len(ready().index.sections)}

    @app.get("/about")
    def about() -> dict[str, Any]:
        return {"sections": len(ready().index.sections), "models": list(models), "demo": access.demo}

    @app.get("/search")
    def search(
        q: str = Query(min_length=2, max_length=300), act: str | None = None, k: int = Query(6, ge=1, le=20)
    ) -> list[dict]:
        return [
            {"section": h.section.id, **_law(h.section), "score": round(h.score, 4)}
            for h in ready().index.search(q, k=k, act=act)
        ]

    @app.post("/ask")
    def ask(body: Question, request: Request) -> dict[str, Any]:
        model = admit(body, request)
        try:
            return shown(ready().ask(body.question, model))
        except ModelError as error:
            log.warning("No answer: %s", error)
            raise HTTPException(502, instead(NO_MODEL, body)) from error

    @app.post("/ask/stream")
    def ask_step_by_step(body: Question, request: Request) -> StreamingResponse:
        """The same question with one line of JSON per step, as it happens. The last line has the result."""
        model = admit(body, request)

        def lines() -> Iterator[str]:
            try:
                for step in _told(ready(), body.question, model, everything=access.demo):
                    if "result" in step:
                        step["result"] = shown(step["result"])
                    yield json.dumps(step, ensure_ascii=False) + "\n"
            except ModelError as error:
                log.warning("No answer: %s", error)
                yield json.dumps({"step": "error", **instead(NO_MODEL, body)}, ensure_ascii=False) + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})

    @app.post("/check")
    def check(body: Draft) -> dict[str, Any]:
        """Is every claim of this answer in the law? Needs no model, so anybody's answer can be checked."""
        everything = ready().index.by_id
        allowed = everything if body.sections is None else {i: everything[i] for i in body.sections if i in everything}
        return examine(body.model_dump(), allowed, body.question)

    @app.get("/reviews")
    def reviews() -> list[dict[str, Any]]:
        if access.demo:
            raise HTTPException(403, "Visitors of the demo only see their own questions.")
        return list(waiting.values())

    @app.post("/reviews/{review_id}")
    def decide(review_id: str, body: Review) -> dict[str, Any]:
        if waiting.pop(review_id, None) is None:
            raise HTTPException(404, "No answer is waiting under this id.")
        return ready().review(review_id, body.decision, body.answer)

    app.mount("/", StaticFiles(directory=WEB, html=True))
    return app


def _law(section: Section) -> dict[str, str]:
    return {"act": NAME[section.act], "part": section.part, "title": section.title, "text": section.text, "url": section.url}


def _told(agent: Agent, question: str, model: ChatModel | None, everything: bool) -> Iterator[dict[str, Any]]:
    """The steps of a run as the page needs them. A rejected draft is only told where everything is shown."""
    draft: dict[str, Any] = {}
    sections = agent.index.by_id
    for step in agent.steps(question, model):
        match step["step"]:
            case "retrieve":
                yield {"step": "retrieve", "sections": [{"section": i, "title": sections[i].title} for i in step["retrieved"]]}
            case "answer":
                draft = step["draft"]
                yield {"step": "answer", "tries": step["tries"]}
            case "verify":
                told = {"step": "verify", "problems": step["problems"]}
                if everything or not step["problems"]:
                    cited = {c.get("section") for c in draft["citations"]} & sections.keys()
                    told |= {"draft": draft, "proof": step["proof"], "law": {i: _law(sections[i]) for i in cited}}
                yield told
            case _:
                yield step
