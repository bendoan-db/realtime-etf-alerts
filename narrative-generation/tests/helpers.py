"""Shared test helpers. No test calls a real LLM."""
import json
from pathlib import Path

from etf_narratives import llm
from etf_narratives.generate import Settings

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config.yaml"
FIXTURES = Path(__file__).parent / "fixtures"

GLOSSARY = {
    "bid_z": "standard deviations of the bid from its rolling mean",
    "ask_z": "standard deviations of the ask from its rolling mean",
    "spread_ratio": "bid-ask spread relative to its rolling average",
}


def settings(**overrides) -> Settings:
    values = dict(
        llm_endpoint="databricks-claude-sonnet-5-5",
        llm_request={"max_tokens": 4000, "output_config": {"effort": "low"}},
        llm_timeout_seconds=20.0, max_parallel_calls=8, max_words=70, instructions="",
        require_grounded_numbers=True, feature_descriptions=GLOSSARY,
    )
    values.update(overrides)
    return Settings(**values)


def restate(messages: list[dict]) -> str:
    """A narrative that only repeats the first two facts, so every number in it is grounded."""
    facts = [line[2:] for line in messages[-1]["content"].splitlines() if line.startswith("- ")]
    return ". ".join(facts[:2]) + "."


class StubLlm:
    """Stands in for `llm.chat`. `reply` is text, a Reply, an exception, or a function of the messages."""

    def __init__(self, reply=None):
        self.reply = reply
        self.calls: list[dict] = []

    def __call__(self, endpoint_name, messages, request, timeout_seconds):
        self.calls.append({
            "endpoint_name": endpoint_name, "messages": messages, "request": request, "timeout_seconds": timeout_seconds,
        })
        outcome = self.reply(messages) if callable(self.reply) else self.reply
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, llm.Reply):
            return outcome
        text = restate(messages) if outcome is None else outcome
        return llm.Reply(text=text, finish_reason="stop", prompt_tokens=480, completion_tokens=150)


class FakeResponse:
    def __init__(self, status_code=200, body=None):
        self.status_code = status_code
        self._body = body
        self.text = json.dumps(body)

    def json(self):
        if self._body is None:
            raise ValueError("no JSON body")
        return self._body


def chat_body(text, finish_reason="stop") -> dict:
    """A chat-completions response as the serving endpoint returns it."""
    return {
        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 460, "completion_tokens": 165, "total_tokens": 625},
    }
