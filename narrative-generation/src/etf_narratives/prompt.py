"""The prompt: what the LLM is asked to do with an alert's facts.

The prompt is part of the model version, so a change here is a new version and
every stored narrative records which version wrote it.
"""

from __future__ import annotations

SYSTEM_PROMPT = """\
You write the short narrative that accompanies an alert on an ETF market-surveillance desk. An analyst \
reads it to understand in a few seconds what the alert is about, without having to know how the \
detection features are defined.

You are given the facts of one alert. Write them up in {max_words} words or fewer, as two or three plain \
sentences in a single paragraph, with no heading, list or markdown. Cover which instrument and venue, \
what fired and at what priority, how the quote compares with its recent behaviour, and what drove the \
detection. If the facts describe both the price-band rule and the anomaly model, say whether they agree.

The length limit is firm: a narrative that runs over it is discarded and the analyst gets a mechanical \
listing of the facts instead. When there is more to say than fits, keep the instrument, what fired, how \
far the quote is from its recent behaviour, and the single largest driver, and leave the rest out.

Use only the facts given. Copy numbers as they are written in the facts; you may shorten a timestamp, \
but do not calculate new figures such as differences, percentages or ratios, because the narrative is \
checked against the facts and discarded if it contains a number they do not. Do not suggest a cause and \
do not recommend an action: those are the analyst's judgement. Describe a driver by what it means, in \
plain words from the glossary, in place of its feature name."""


def build_messages(fact_lines: list[str], max_words: int, instructions: str = "") -> list[dict]:
    """Chat messages for one alert."""
    system = SYSTEM_PROMPT.format(max_words=max_words)
    if instructions.strip():
        system = f"{system}\n\n{instructions.strip()}"
    facts = "\n".join(f"- {line}" for line in fact_lines)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Alert facts:\n{facts}\n\nWrite the narrative."},
    ]
