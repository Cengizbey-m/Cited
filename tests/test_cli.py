import json
from pathlib import Path

import pytest
import uvicorn
from fastapi.testclient import TestClient

from cited import cli, evaluate
from cited.index import Index
from cited.llm import ModelError
from conftest import GOOD, ScriptedModel, plan


@pytest.fixture(autouse=True)
def small_index(monkeypatch: pytest.MonkeyPatch, index: Index, tmp_path: Path) -> Path:
    monkeypatch.setattr(cli, "open_index", lambda: index)
    monkeypatch.setattr(cli, "data_dir", lambda: tmp_path)
    case = {"question": "How many days do we have?", "kind": "answerable", "sections": ["PIPEDA s. 8"]}
    (tmp_path / "questions.jsonl").write_text(json.dumps(case) + "\n", encoding="utf-8")
    return tmp_path


def test_search_prints_citable_sections(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["search", "how many days", "-k", "1"]) == 0
    assert "PIPEDA s. 8(3)" in capsys.readouterr().out


def test_ask_prints_the_result_as_json(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(cli, "OpenAICompatible", lambda: ScriptedModel(plan("time limit"), GOOD))
    assert cli.main(["ask", "How many days do we have?"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "answered"


def test_a_model_failure_is_exit_code_2(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(cli, "OpenAICompatible", lambda: ScriptedModel(ModelError("down")))
    assert cli.main(["ask", "How many days do we have?"]) == 2
    assert "down" in capsys.readouterr().err


def test_the_recall_gate_fails_the_build(small_index: Path) -> None:
    assert cli.main(["eval", "--min-recall", "0.9"]) == 0
    assert json.loads((small_index / "results.json").read_text())["retrieval"]["vector"]["recall@1"] == 1.0
    (small_index / "questions.jsonl").write_text(
        json.dumps({"question": "How many days?", "kind": "answerable", "sections": ["PCMLTFR s. 1"]}), encoding="utf-8"
    )
    assert cli.main(["eval", "--min-recall", "0.9"]) == 1


def test_eval_can_run_the_whole_agent(monkeypatch: pytest.MonkeyPatch, small_index: Path) -> None:
    monkeypatch.setattr(cli, "OpenAICompatible", lambda: ScriptedModel(plan("time limit"), GOOD))
    assert cli.main(["eval", "--answers"]) == 0
    assert json.loads((small_index / "results.json").read_text())["answers"]["answered_from_right_section"] == 1.0


def test_eval_can_measure_a_running_server(monkeypatch: pytest.MonkeyPatch, small_index: Path) -> None:
    def over_http(url: str, model: str | None) -> object:
        return lambda question: {"status": "answered", "answer": f"{url} {model}", "citations": GOOD["citations"], "tries": 1}

    monkeypatch.setattr(evaluate, "over_http", over_http)
    assert cli.main(["eval", "--answers", "--url", "https://cited.test", "--model", "a-model"]) == 0
    report = json.loads((small_index / "results.json").read_text())
    assert (report["model"], report["answers"]["answered_from_right_section"]) == ("a-model", 1.0)


def test_serve_opens_the_page_and_loads_the_index_behind_it(monkeypatch: pytest.MonkeyPatch) -> None:
    started = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: started.update(app=app, **options))
    monkeypatch.setattr(cli, "OpenAICompatible", lambda: ScriptedModel(plan("time limit"), GOOD))
    monkeypatch.setenv("PORT", "8123")
    assert cli.main(["serve"]) == 0
    assert started["port"] == 8123
    api = TestClient(started["app"])
    assert api.get("/health").json()["sections"] == 4
    assert api.post("/ask", json={"question": "How many days do we have?"}).json()["status"] == "answered"


def test_a_demo_writes_no_access_log(monkeypatch: pytest.MonkeyPatch) -> None:
    logs = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: logs.append(options["access_log"]))
    monkeypatch.setattr(cli, "OpenAICompatible", ScriptedModel)
    cli.main(["serve"])
    monkeypatch.setenv("CITED_DEMO", "1")
    cli.main(["serve"])
    assert logs == [True, False]
