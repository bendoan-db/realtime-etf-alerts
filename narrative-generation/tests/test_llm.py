"""The chat request, with the HTTP session and the workspace connection replaced."""

import pytest
import requests

from etf_narratives import llm
from helpers import FakeResponse, chat_body

MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


@pytest.fixture
def session(monkeypatch):
    class Session:
        def __init__(self):
            self.calls, self.outcome = [], FakeResponse(body=chat_body("A narrative."))

        def post(self, url, json, headers, timeout):
            self.calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
            if isinstance(self.outcome, Exception):
                raise self.outcome
            return self.outcome

    fake = Session()
    monkeypatch.setattr(llm, "_session", fake)
    monkeypatch.setattr(
        llm, "_connection", ("https://example.cloud.databricks.com", lambda: {"Authorization": "Bearer t"})
    )
    return fake


def test_chat_posts_the_messages_with_the_request_parameters(session):
    reply = llm.chat("databricks-claude-sonnet-5-5", MESSAGES, {"max_tokens": 4000, "output_config": {"effort": "low"}}, 20)
    (call,) = session.calls
    assert call["url"] == "https://example.cloud.databricks.com/serving-endpoints/databricks-claude-sonnet-5-5/invocations"
    assert call["json"] == {"max_tokens": 4000, "output_config": {"effort": "low"}, "messages": MESSAGES}
    assert call["headers"]["Authorization"] == "Bearer t" and call["timeout"] == 20
    assert reply == llm.Reply("A narrative.", "stop", 460, 165)


def test_content_returned_as_parts_is_reduced_to_its_text(session):
    parts = [{"type": "reasoning", "summary": [{"type": "summary_text", "text": "thinking"}]},
             {"type": "text", "text": "A narrative."}]
    session.outcome = FakeResponse(body=chat_body(parts))
    assert llm.chat("endpoint", MESSAGES, {}, 20).text == "A narrative."


@pytest.mark.parametrize("outcome, code", [
    (requests.exceptions.Timeout("read timed out"), "llm_timeout"),
    (requests.exceptions.ConnectionError("refused"), "llm_unreachable: ConnectionError"),
    (FakeResponse(status_code=429, body={"error_code": "REQUEST_LIMIT_EXCEEDED"}), "llm_http_429"),
    (FakeResponse(status_code=400, body={"message": "does not support the temperature parameter"}), "llm_http_400"),
    (FakeResponse(body={"choices": []}), "llm_malformed_response"),
    (FakeResponse(body=None), "llm_malformed_response"),
])
def test_failures_are_reported_with_a_short_code(session, outcome, code):
    session.outcome = outcome
    with pytest.raises(llm.LlmError, match=code):
        llm.chat("endpoint", MESSAGES, {}, 20)


def test_credentials_that_cannot_be_resolved_are_an_llm_failure(monkeypatch):
    import databricks.sdk

    def no_credentials():
        raise ValueError("cannot configure default credentials")

    monkeypatch.setattr(llm, "_connection", None)
    monkeypatch.setattr(databricks.sdk, "WorkspaceClient", no_credentials)
    with pytest.raises(llm.LlmError, match="llm_unreachable: ValueError: cannot configure default credentials"):
        llm.chat("endpoint", MESSAGES, {}, 20)
