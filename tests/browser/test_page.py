"""The page in a real browser. Needs `uv sync --extra browser` and `playwright install chromium`, and is skipped without them."""

import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from typing import Any

import pytest
import uvicorn

pytest.importorskip("playwright")

from axe_playwright_python.sync_playwright import Axe
from playwright.sync_api import Browser, Page, expect, sync_playwright

from cited.access import Access
from cited.agent import Agent
from cited.api import create_app
from cited.index import Index
from cited.llm import ModelError
from conftest import GOOD, ScriptedModel, draft, plan

SIZES = {"computer": {"width": 1440, "height": 900}, "phone": {"width": 390, "height": 844}}
INVENTED = draft("You have 45 days.", ("PIPEDA s. 8(3)", "not later than forty-five days after receipt"))
QUESTION = "How many days do we have?"

Open = Callable[..., Page]


@pytest.fixture(scope="module")
def browser() -> Iterator[Browser]:
    with sync_playwright() as playwright:
        # BROWSER_CHANNEL=chrome uses the installed Chrome instead of Playwright's own browser
        yield playwright.chromium.launch(channel=os.environ.get("BROWSER_CHANNEL"))


@pytest.fixture
def visit(browser: Browser, index: Index) -> Iterator[Open]:
    """Opens the page of a demo server whose model gives the prepared replies. Any error in the console fails the test."""
    errors: list[str] = []
    with ExitStack() as closing:

        def opened(*replies: dict[str, Any] | Exception, size: str = "computer") -> Page:
            agent = Agent(index, ScriptedModel(*replies))
            app = create_app(lambda: agent, Access(demo=True), ("small", "large"))
            server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="warning"))
            thread = threading.Thread(target=server.run)
            thread.start()
            closing.callback(thread.join)
            closing.callback(setattr, server, "should_exit", True)
            while not server.started:
                time.sleep(0.01)
            context = browser.new_context(viewport=SIZES[size], reduced_motion="reduce")
            closing.callback(context.close)
            page = context.new_page()
            page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/")
            return page

        yield opened
    assert errors == []


def ask(page: Page, question: str = QUESTION) -> None:
    page.get_by_label("Your question").fill(question)
    page.get_by_label("Your question").press("Enter")


def accessible(page: Page) -> None:
    report = Axe().run(page)
    assert report.violations_count == 0, report.generate_report()


@pytest.mark.parametrize("size", SIZES)
def test_the_first_view_already_shows_a_checked_answer(visit: Open, size: str) -> None:
    page = visit(size=size)
    expect(page.locator("#stamp")).to_have_text("Checked")
    expect(page.locator("#checks .ok")).to_have_count(3)
    expect(page.locator("mark").first).to_be_attached()
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    accessible(page)


def test_a_changed_number_is_caught_while_typing(visit: Open) -> None:
    page = visit(plan("time limit"), GOOD)
    ask(page)
    expect(page.locator("#stamp")).to_have_text("Checked")
    expect(page.locator("mark")).to_have_text(GOOD["citations"][0]["quote"])
    answer = page.locator("#answer")
    answer.fill(GOOD["answer"].replace("30", "45"))
    expect(page.locator("#stamp")).to_have_text("Sent back")
    expect(page.get_by_text("45 is nowhere in the cited text")).to_be_visible()
    assert page.evaluate("[...CSS.highlights.get('number-wrong')].map(String)") == ["45"]
    accessible(page)
    answer.fill(GOOD["answer"])
    expect(page.locator("#stamp")).to_have_text("Checked")


def test_a_changed_quote_is_caught_too(visit: Open) -> None:
    page = visit(plan("time limit"), GOOD)
    ask(page)
    page.locator("#quotes q").fill("not later than whenever we feel like it")
    expect(page.get_by_text("That is not what the act says")).to_be_visible()
    expect(page.locator("mark")).to_have_count(0)


@pytest.mark.parametrize("size", SIZES)
def test_every_step_of_a_corrected_answer_is_told(visit: Open, size: str) -> None:
    page = visit(plan("time limit"), INVENTED, GOOD, size=size)
    ask(page)
    expect(page.locator("#status")).to_have_text("The answer passed the check")
    expect(page.locator("#steps b")).to_have_text(["Plan", "Search", "First draft", "Second draft", "Shown"])
    expect(page.locator("#answer")).to_have_text(GOOD["answer"])
    expect(page.locator("#answer")).to_be_in_viewport()
    accessible(page)


def test_the_visitor_decides_about_an_answer_that_failed_twice(visit: Open) -> None:
    page = visit(plan("time limit"), INVENTED, INVENTED)
    ask(page)
    expect(page.get_by_text("In this demo that person is you")).to_be_visible()
    accessible(page)
    page.locator("#answer").fill("Within 30 days.")
    page.get_by_role("button", name="Approve").click()
    expect(page.locator("#status")).to_have_text("Approved by a person: you")


def test_a_question_outside_the_acts_gets_a_polite_no(visit: Open) -> None:
    page = visit(plan(in_scope=False))
    ask(page, "What is the speed limit on Highway 401?")
    expect(page.locator("#status")).to_have_text("The acts do not cover this question")
    expect(page.locator("#verdict")).to_be_hidden()


def test_without_a_model_the_closest_sections_are_shown(visit: Open) -> None:
    page = visit(ModelError("down"))
    ask(page)
    expect(page.locator("#answer")).to_have_text("The language model is not available right now.")
    expect(page.locator("article h3").first).to_have_text("PIPEDA s. 8(3)")
    accessible(page)


def test_nothing_from_a_model_is_run_as_html(visit: Open) -> None:
    attack = "<img src=x onerror=alert(1)> Within 30 days."
    page = visit(plan("<b>time</b> limit"), draft(attack, ("PIPEDA s. 8(3)", GOOD["citations"][0]["quote"])))
    ask(page)
    expect(page.locator("#answer")).to_have_text(attack)
    expect(page.locator("#answer img, #steps i b")).to_have_count(0)
