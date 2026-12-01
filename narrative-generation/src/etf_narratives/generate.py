"""Narrate alert events: facts -> LLM -> checks -> template fallback.

Every payload that can be turned into facts is sent to the LLM. The template
narrative is used for an alert only after the LLM call for that alert has
failed or its reply has failed a check, and the row says which and why.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from decimal import ROUND_DOWN, ROUND_HALF_UP, Decimal

import pandas as pd

from etf_narratives import llm
from etf_narratives.facts import PayloadError, build_facts
from etf_narratives.prompt import build_messages

OUTPUT_COLUMNS = [
    "event_id", "narrative", "narrative_source", "llm_endpoint",
    "prompt_tokens", "completion_tokens", "generation_ms", "error", "narrative_version",
]
SOURCE_LLM, SOURCE_TEMPLATE = "llm", "template"
WORD_TOLERANCE = 1.25           # a reply may run this far over max_words before it is rejected
MAX_ERROR_LENGTH = 300
# A number that is not part of an identifier such as ETF020.
_NUMBER = re.compile(r"(?<![A-Za-z_\d.,])\d[\d,]*(?:\.\d+)?(?![A-Za-z_\d])")


@dataclass(frozen=True)
class Settings:
    """The LLM and narrative settings baked into a model version."""

    llm_endpoint: str
    llm_request: dict = field(default_factory=dict)
    llm_timeout_seconds: float = 20.0
    max_parallel_calls: int = 8
    max_words: int = 70
    instructions: str = ""
    require_grounded_numbers: bool = True
    feature_descriptions: dict = field(default_factory=dict)

    @classmethod
    def from_model_config(cls, config: dict) -> "Settings":
        model, narrative = config["llm"], config.get("narrative") or {}
        return cls(
            llm_endpoint=model["endpoint_name"],
            llm_request=dict(model.get("request") or {}),
            llm_timeout_seconds=float(model.get("timeout_seconds", 20.0)),
            max_parallel_calls=int(model.get("max_parallel_calls", 8)),
            max_words=int(narrative.get("max_words", 70)),
            instructions=str(narrative.get("instructions") or ""),
            require_grounded_numbers=bool(narrative.get("require_grounded_numbers", True)),
            feature_descriptions=dict(narrative.get("feature_descriptions") or {}),
        )


def numbers_in(text: str) -> list[str]:
    """The numbers written in a text, without thousands separators."""
    return [match.group().replace(",", "").rstrip(".") for match in _NUMBER.finditer(text)]


def is_grounded(number: str, fact_numbers: set[str]) -> bool:
    """True if `number` is a number from the facts, as written or shortened to fewer decimals."""
    value, decimals = Decimal(number), len(number.partition(".")[2])
    quantum = Decimal(1).scaleb(-decimals)
    for fact in fact_numbers:
        fact_value = Decimal(fact)
        if value == fact_value:
            return True
        if decimals < len(fact.partition(".")[2]) and value in (
            fact_value.quantize(quantum, rounding=ROUND_HALF_UP),
            fact_value.quantize(quantum, rounding=ROUND_DOWN),
        ):
            return True
    return False


def check_reply(reply: llm.Reply, fact_lines: list[str], settings: Settings) -> str | None:
    """Why the LLM's reply cannot be used, or None if it can."""
    text = reply.text.strip()
    if not text:
        return "llm_empty"
    if reply.finish_reason not in (None, "stop"):
        return f"llm_incomplete: {reply.finish_reason}"          # cut off, or a refusal
    n_words = len(text.split())
    if n_words > settings.max_words * WORD_TOLERANCE:
        return f"too_long: {n_words} words"
    if settings.require_grounded_numbers:
        fact_numbers = set(numbers_in("\n".join(fact_lines)))
        for number in numbers_in(text):
            if not is_grounded(number, fact_numbers):
                return f"ungrounded_number: {number}"
    return None


def narrate_payload(event_id, payload, settings: Settings, chat) -> dict:
    """Narrate one alert event. Never raises: problems are reported in the row."""
    started = time.perf_counter()
    row = {
        "event_id": str(event_id), "narrative": None, "narrative_source": None, "llm_endpoint": None,
        "prompt_tokens": None, "completion_tokens": None, "generation_ms": None, "error": None,
    }

    def finish() -> dict:
        row["generation_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
        if row["error"]:
            row["error"] = row["error"][:MAX_ERROR_LENGTH]
        return row

    try:
        facts = build_facts(json.loads(payload) if isinstance(payload, str) else payload, settings.feature_descriptions)
    except (PayloadError, ValueError, TypeError) as error:
        row["error"] = f"invalid_payload: {error}"
        return finish()

    lines = facts.lines()
    row["llm_endpoint"] = settings.llm_endpoint
    try:
        reply = chat(
            settings.llm_endpoint,
            build_messages(lines, settings.max_words, settings.instructions),
            settings.llm_request,
            settings.llm_timeout_seconds,
        )
        row["prompt_tokens"], row["completion_tokens"] = reply.prompt_tokens, reply.completion_tokens
        problem = check_reply(reply, lines, settings)
    except llm.LlmError as error:
        problem = str(error)
    except Exception as error:          # an unexpected client failure is still an LLM failure
        problem = f"llm_error: {type(error).__name__}: {error}"

    if problem is None:
        row["narrative"], row["narrative_source"] = " ".join(reply.text.split()), SOURCE_LLM
    else:
        row["narrative"], row["narrative_source"], row["error"] = facts.template(), SOURCE_TEMPLATE, problem
    return finish()


def narrate_frame(frame: pd.DataFrame, settings: Settings, version: str, chat=None) -> pd.DataFrame:
    """Narrate each row of a frame with `event_id` and `payload` columns, several at a time."""
    chat = chat or llm.chat
    items = list(zip(frame["event_id"].tolist(), frame["payload"].tolist()))
    rows: list[dict] = []
    if items:
        with ThreadPoolExecutor(max_workers=max(1, min(settings.max_parallel_calls, len(items)))) as pool:
            rows = list(pool.map(lambda item: narrate_payload(item[0], item[1], settings, chat), items))
    # Object columns keep "no value" as null rather than NaN in the response.
    data = {name: pd.Series([row[name] for row in rows], dtype="object") for name in OUTPUT_COLUMNS[:-1]}
    data["narrative_version"] = pd.Series([version] * len(rows), dtype="object")
    return pd.DataFrame(data, columns=OUTPUT_COLUMNS)
