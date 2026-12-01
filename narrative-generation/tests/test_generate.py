"""Facts -> LLM -> checks -> template fallback, with a stub in place of the LLM."""

import json
import threading
import time

import pandas as pd
import pytest

from etf_narratives import llm
from etf_narratives.examples import EXAMPLE_EVENTS, MODEL_ANOMALY_EVENT, example_input, to_request_frame
from etf_narratives.facts import build_facts
from etf_narratives.generate import OUTPUT_COLUMNS, is_grounded, narrate_frame, narrate_payload, numbers_in
from helpers import GLOSSARY, StubLlm, settings

GOOD = (
    "A priority 2 model anomaly alert was raised for ETF020 on XNAS at 21:24:39 UTC, scoring 0.81 against a "
    "threshold of 0.62. The quote was 73.09 bid and 73.12 ask, and the price-band rule showed no breach. "
    "The main driver was a bid-ask spread 6.2 times its rolling average."
)


def narrate(reply=None, payload=MODEL_ANOMALY_EVENT, **overrides):
    stub = StubLlm(reply)
    row = narrate_payload("e-1", json.dumps(payload), settings(**overrides), stub)
    return row, stub


def test_a_good_reply_becomes_the_narrative():
    row, stub = narrate(GOOD)
    assert row["narrative"] == GOOD and row["narrative_source"] == "llm" and row["error"] is None
    assert row["llm_endpoint"] == "databricks-claude-sonnet-5-5"
    assert row["prompt_tokens"] == 480 and row["completion_tokens"] == 150 and row["generation_ms"] >= 0
    assert len(stub.calls) == 1


def test_the_llm_is_called_with_the_configured_endpoint_request_and_the_facts():
    row, stub = narrate(GOOD, instructions="Write in British English.", max_words=50)
    (call,) = stub.calls
    assert call["endpoint_name"] == "databricks-claude-sonnet-5-5" and call["timeout_seconds"] == 20.0
    assert call["request"] == {"max_tokens": 4000, "output_config": {"effort": "low"}}
    system, user = call["messages"]
    assert system["role"] == "system" and "50 words or fewer" in system["content"]
    assert system["content"].endswith("Write in British English.")
    facts = build_facts(MODEL_ANOMALY_EVENT, GLOSSARY).lines()
    assert user["role"] == "user" and user["content"] == (
        "Alert facts:\n" + "\n".join(f"- {line}" for line in facts) + "\n\nWrite the narrative."
    )


@pytest.mark.parametrize("reply, error", [
    (llm.LlmError("llm_timeout"), "llm_timeout"),
    (llm.LlmError("llm_http_429: rate limited"), "llm_http_429: rate limited"),
    (RuntimeError("socket closed"), "llm_error: RuntimeError: socket closed"),
    ("   ", "llm_empty"),
    (llm.Reply("The alert was", "length", 480, 4000), "llm_incomplete: length"),
    (llm.Reply("I can't help with that.", "content_filter", 480, 12), "llm_incomplete: content_filter"),
    (" ".join(["word"] * 100), "too_long: 100 words"),
    (GOOD.replace("6.2 times", "520 percent of"), "ungrounded_number: 520"),
])
def test_a_failed_call_or_a_rejected_reply_falls_back_to_the_template(reply, error):
    row, stub = narrate(reply)
    assert row["narrative_source"] == "template" and row["error"] == error
    assert row["narrative"] == build_facts(MODEL_ANOMALY_EVENT, GLOSSARY).template()
    assert row["llm_endpoint"] == "databricks-claude-sonnet-5-5"       # the payload did go to the LLM
    assert len(stub.calls) == 1


def test_a_reply_slightly_over_the_word_limit_is_kept():
    text = "ETF020 on XNAS " + " ".join(["quiet"] * 68)                # 71 words against a limit of 70
    row, _ = narrate(text)
    assert row["narrative_source"] == "llm"
    row, _ = narrate(text + " " + " ".join(["quiet"] * 20))            # 91 words
    assert row["error"] == "too_long: 91 words"


def test_numbers_may_be_shortened_but_not_invented():
    facts = set(numbers_in(
        "raised at 2026-11-30 21:24:39.795 UTC; bid 73.09 (size 1100); score 0.8149; "
        "bid 55.2650 is 4.6σ above; spread_ratio=6.2 (+4.09); bid_z=-1.2 for ETF020"
    ))
    assert "020" not in facts and "20" not in facts                    # digits inside an identifier are not numbers
    for written in ["73.09", "1,100", "1100", "0.81", "0.8149", "0.8", "21", "24", "39", "39.795", "39.8",
                    "2026", "11", "30", "55.265", "55.27", "4.6", "5", "6.2", "4.09", "4.1", "1.2", "73"]:
        assert is_grounded(numbers_in(written)[0], facts), written
    for written in ["73.10", "0.82", "520", "7", "1101", "40.5", "2027", "55.3650"]:
        assert not is_grounded(numbers_in(written)[0], facts), written


def test_the_number_check_reads_numbers_as_people_write_them():
    assert numbers_in("ETF020 traded at 73.09, then 1,100 lots (+4.09); z=-1.2σ at 21:24:39.795. Priority 2.") == [
        "73.09", "1100", "4.09", "1.2", "21", "24", "39.795", "2",
    ]


def test_the_number_check_can_be_turned_off():
    row, _ = narrate(GOOD.replace("6.2 times", "520 percent of"), require_grounded_numbers=False)
    assert row["narrative_source"] == "llm"


def test_whitespace_in_the_reply_is_normalized():
    row, _ = narrate("  ETF020 on XNAS:\n\nscore 0.81\tagainst 0.62.  ")
    assert row["narrative"] == "ETF020 on XNAS: score 0.81 against 0.62."


@pytest.mark.parametrize("payload, message", [
    ("{not json", "invalid_payload"),
    (json.dumps({"alert_id": "a"}), "invalid_payload: missing fields"),
    (json.dumps([1, 2]), "invalid_payload: payload is not a JSON object"),
    (None, "invalid_payload"),
])
def test_a_payload_that_cannot_be_used_is_reported_without_calling_the_llm(payload, message):
    stub = StubLlm(GOOD)
    row = narrate_payload("e-1", payload, settings(), stub)
    assert row["narrative"] is None and row["narrative_source"] is None and row["llm_endpoint"] is None
    assert row["error"].startswith(message)
    assert stub.calls == []


def test_every_usable_payload_is_sent_to_the_llm():
    stub = StubLlm()
    frame = to_request_frame(EXAMPLE_EVENTS * 3)
    result = narrate_frame(frame, settings(), "cat.sch.etf_narrative_model/4", chat=stub)
    assert len(stub.calls) == len(frame) == 6
    assert set(result["narrative_source"]) == {"llm"}


def test_frame_output_honors_the_contract():
    def reply(messages):
        return llm.LlmError("llm_timeout") if "ETF007" in messages[-1]["content"] else None

    frame = pd.concat([example_input(), pd.DataFrame({"event_id": ["bad"], "payload": ["{"]})], ignore_index=True)
    result = narrate_frame(frame, settings(), "cat.sch.etf_narrative_model/4", chat=StubLlm(reply))
    assert list(result.columns) == OUTPUT_COLUMNS
    assert list(result["event_id"]) == list(frame["event_id"])
    assert list(result["narrative_source"]) == ["llm", "template", None]
    assert set(result["narrative_version"]) == {"cat.sch.etf_narrative_model/4"}
    records = json.loads(result.to_json(orient="records"))             # what the serving endpoint returns
    assert records[1]["prompt_tokens"] is None and records[1]["error"] == "llm_timeout"
    assert records[2]["narrative"] is None and records[2]["llm_endpoint"] is None
    assert records[0]["prompt_tokens"] == 480 and records[0]["error"] is None


def test_an_empty_request_returns_an_empty_frame():
    result = narrate_frame(pd.DataFrame({"event_id": [], "payload": []}), settings(), "v", chat=StubLlm())
    assert list(result.columns) == OUTPUT_COLUMNS and result.empty


def test_alerts_are_narrated_in_parallel_within_the_limit_and_returned_in_order():
    lock, active, peak = threading.Lock(), [0], [0]

    def slow(messages):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.05)
        with lock:
            active[0] -= 1
        return None

    events = [dict(MODEL_ANOMALY_EVENT, event_id=f"e-{i}", etf_id=f"ETF{i:03d}") for i in range(12)]
    result = narrate_frame(to_request_frame(events), settings(max_parallel_calls=4), "v", chat=StubLlm(slow))
    assert list(result["event_id"]) == [f"e-{i}" for i in range(12)]
    assert all(f"ETF{i:03d}" in text for i, text in enumerate(result["narrative"]))
    assert 2 <= peak[0] <= 4
