"""The endpoint smoke test, against a fake serving client. No endpoint and no LLM is called."""

import pytest

from etf_narratives import deploy
from etf_narratives.examples import example_input

NEW, OLD = "cat.sch.etf_narrative_model/2", "cat.sch.etf_narrative_model/1"


class FakeResponse:
    def __init__(self, predictions):
        self.predictions = predictions


class FakeWorkspace:
    """`serving_endpoints.query` answers from a script: a version string, or an exception to raise."""

    def __init__(self, script, source="llm"):
        self.script, self.source, self.calls = list(script), source, 0
        self.serving_endpoints = self

    def query(self, name, dataframe_records):
        self.calls += 1
        step = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        if isinstance(step, Exception):
            raise step
        return FakeResponse([
            {"event_id": record["event_id"], "narrative": "A narrative.", "narrative_source": self.source,
             "llm_endpoint": "llm", "prompt_tokens": 1, "completion_tokens": 1, "generation_ms": 1.0,
             "error": None if self.source == "llm" else "llm_timeout", "narrative_version": step}
            for record in dataframe_records
        ])


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(deploy.time, "sleep", lambda seconds: None)


def test_smoke_test_passes_when_the_new_version_answers_from_the_llm():
    workspace = FakeWorkspace([NEW])
    deploy.smoke_test(workspace, "etf-narratives", expected_version=NEW)
    assert workspace.calls == 1


def test_smoke_test_waits_while_the_previous_version_still_answers():
    """Just after a rollout reports ready, the old version can still answer for a few seconds."""
    workspace = FakeWorkspace([OLD, OLD, NEW])
    deploy.smoke_test(workspace, "etf-narratives", expected_version=NEW)
    assert workspace.calls == 3


def test_smoke_test_rides_out_refused_and_hanging_queries():
    workspace = FakeWorkspace([RuntimeError("ENDPOINT_NOT_FOUND"), TimeoutError("timed out"), NEW])
    deploy.smoke_test(workspace, "etf-narratives", expected_version=NEW)
    assert workspace.calls == 3


def test_smoke_test_fails_if_the_new_version_never_answers():
    workspace = FakeWorkspace([OLD])
    with pytest.raises(RuntimeError, match="expected cat.sch.etf_narrative_model/2"):
        deploy.smoke_test(workspace, "etf-narratives", expected_version=NEW, attempts=4)
    assert workspace.calls == 4


def test_smoke_test_fails_if_the_served_model_cannot_reach_the_llm():
    workspace = FakeWorkspace([NEW], source="template")
    with pytest.raises(RuntimeError, match="no example narrative came from the LLM"):
        deploy.smoke_test(workspace, "etf-narratives", expected_version=NEW)


def test_the_example_request_has_one_row_per_example_alert():
    assert list(example_input().columns) == ["event_id", "payload"] and len(example_input()) == 2
