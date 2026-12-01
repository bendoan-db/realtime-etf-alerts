"""Alert event payload -> fact lines for the prompt, and the template narrative.

Every number a narrative may state is produced here, by code, from the payload.
The LLM is asked to write these facts up; it is not asked to find them.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

RULE_ALERT = "PRICE_BAND_BREACH"
MODEL_ALERT = "MODEL_ANOMALY"
REQUIRED_FIELDS = ("alert_id", "event_type", "alert_type", "priority", "etf_id", "venue", "event_time")

MAX_IDENTIFIER_LENGTH = 32
MAX_CODE_LENGTH = 160
MAX_REASON_CODES = 4
MAX_CONTRIBUTIONS = 3
_UNSAFE_IDENTIFIER = re.compile(r"[^A-Za-z0-9._:/\- ]")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]+")


class PayloadError(ValueError):
    """The payload cannot be turned into facts."""


@dataclass
class Facts:
    """What is known about one alert event, as (label, statement) pairs in reading order."""

    statements: list[tuple[str, str]]
    glossary: list[tuple[str, str]] = field(default_factory=list)

    def lines(self) -> list[str]:
        """The facts as they are shown to the LLM."""
        lines = [f"{label}: {text}" for label, text in self.statements]
        if self.glossary:
            lines.append("Feature glossary: " + "; ".join(f"{name} = {text}" for name, text in self.glossary))
        return lines

    def template(self) -> str:
        """The facts joined into sentences: the narrative used when the LLM's is not available."""
        return " ".join(f"{label}: {text.rstrip('.')}." for label, text in self.statements)


def _number(value) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _trim(value: float, decimals: int, keep: int = 2) -> str:
    """Fixed-point text with trailing zeros removed, keeping at least `keep` decimals."""
    whole, _, fraction = f"{value:.{decimals}f}".partition(".")
    fraction = fraction.rstrip("0").ljust(keep, "0")
    return f"{whole}.{fraction}" if fraction else whole


def _distinct(first: float, second: float) -> tuple[str, str]:
    """Two values with just enough decimals that they do not look equal unless they are."""
    shown = ("", "")
    for decimals in (2, 3, 4):
        shown = (f"{first:.{decimals}f}", f"{second:.{decimals}f}")
        if shown[0] != shown[1] or first == second:
            break
    return shown


def _identifier(value, name: str) -> str:
    """An identifier from the feed, reduced to characters that are safe inside a prompt."""
    text = _UNSAFE_IDENTIFIER.sub("", str(value))[:MAX_IDENTIFIER_LENGTH].strip()
    if not text:
        raise PayloadError(f"{name} is empty")
    return text


def _codes(values, limit: int) -> list[str]:
    """Reason codes as returned by the alerting endpoints, cleaned of control characters."""
    if not isinstance(values, (list, tuple)):
        return []
    cleaned = [_CONTROL.sub(" ", str(value)).strip()[:MAX_CODE_LENGTH] for value in values if value is not None]
    return [code for code in cleaned if code][:limit]


def _timestamp(value) -> str:
    try:
        moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError as error:
        raise PayloadError(f"event_time is not a timestamp: {value!r}") from error
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    moment = moment.astimezone(timezone.utc)
    return f"{moment:%Y-%m-%d %H:%M:%S}.{moment.microsecond // 1000:03d} UTC"


def _section(payload: dict, name: str) -> dict:
    value = payload.get(name)
    return value if isinstance(value, dict) else {}


def _deviation(side: str, z: float) -> str:
    return f"{side} is {abs(z):.1f} sigma {'above' if z >= 0 else 'below'} its rolling mean"


def build_facts(payload, feature_descriptions: dict[str, str] | None = None) -> Facts:
    """Turn one alert event payload into facts. Raises PayloadError if it cannot be used.

    Identity fields are required. The quote, the statistics, and each detector's
    outputs are used when present, so payloads written before those fields
    existed still produce facts, with less detail.
    """
    if not isinstance(payload, dict):
        raise PayloadError("payload is not a JSON object")
    missing = [name for name in REQUIRED_FIELDS if payload.get(name) in (None, "")]
    if missing:
        raise PayloadError(f"missing fields: {missing}")
    try:
        priority = int(payload["priority"])
    except (TypeError, ValueError) as error:
        raise PayloadError(f"priority is not a number: {payload['priority']!r}") from error

    alert_type = _identifier(payload["alert_type"], "alert_type")
    event_type = _identifier(payload["event_type"], "event_type")
    when = _timestamp(payload["event_time"])
    if event_type == "updated":
        alert = f"{alert_type}, escalated to priority {priority} (1 is most severe) at {when}"
    else:
        alert = f"{alert_type}, priority {priority} (1 is most severe), raised at {when}"
    statements = [
        ("Alert", alert),
        ("Instrument", f"{_identifier(payload['etf_id'], 'etf_id')} on venue {_identifier(payload['venue'], 'venue')}"),
    ]

    # The quote and what it was scored against.
    quote = _section(payload, "quote")
    bid, ask = _number(quote.get("bid")), _number(quote.get("ask"))
    if bid is not None and ask is not None:
        sizes = [_number(quote.get("bid_size")), _number(quote.get("ask_size"))]
        bid_size, ask_size = (f" (size {_trim(size, 2, keep=0)})" if size is not None else "" for size in sizes)
        statements.append(("Quote", f"bid {_trim(bid, 4)}{bid_size}, ask {_trim(ask, 4)}{ask_size}"))

    statistics = _section(payload, "statistics")
    means = [_number(statistics.get(name)) for name in ("bid_mean", "bid_std", "ask_mean", "ask_std")]
    if all(value is not None for value in means):
        n_obs = _number(statistics.get("n_obs"))
        label = f"Rolling statistics over {int(n_obs)} quotes" if n_obs is not None else "Rolling statistics"
        statements.append((label, (
            f"bid mean {_trim(means[0], 4)} (sigma {_trim(means[1], 4)}), "
            f"ask mean {_trim(means[2], 4)} (sigma {_trim(means[3], 4)})"
        )))

    scores = _section(payload, "scores")
    deviations = [
        _deviation(side, z) for side, z in (("bid", _number(scores.get("bid_z"))), ("ask", _number(scores.get("ask_z"))))
        if z is not None
    ]
    if deviations:
        statements.append(("Deviation", "; ".join(deviations)))

    # The price-band rule.
    reason_codes = _codes(payload.get("reason_codes"), MAX_REASON_CODES)
    if reason_codes:
        statements.append(("Price-band rule", "breached. " + "; ".join(reason_codes)))
    elif alert_type == RULE_ALERT:
        statements.append(("Price-band rule", "breached"))
    elif payload.get("scoring_mode") in ("unavailable", "none", "disabled"):
        statements.append(("Price-band rule", "not evaluated for this quote"))
    else:
        statements.append(("Price-band rule", "no breach"))

    # The anomaly model.
    shap = payload.get("shap_values")
    score, threshold = _number(scores.get("anomaly_score")), _number(scores.get("anomaly_threshold"))
    if payload.get("model_unavailable"):
        statements.append(("Anomaly model", "not available for this quote"))
    elif score is not None:
        if threshold is not None:
            flagged = score >= threshold or alert_type == MODEL_ALERT
            shown_score, shown_threshold = _distinct(score, threshold)
            detail = f"score {shown_score} against threshold {shown_threshold}"
        else:
            flagged = alert_type == MODEL_ALERT or bool(shap)
            detail = f"score {score:.2f}"
        statements.append(("Anomaly model", f"{'flagged' if flagged else 'not flagged'}, {detail}"))
    elif alert_type == MODEL_ALERT:
        statements.append(("Anomaly model", "flagged"))

    contributions = _codes(payload.get("shap_reason_codes"), MAX_CONTRIBUTIONS)
    if not contributions and isinstance(shap, dict):
        features = _section(payload, "features")
        ranked = sorted(
            ((str(name), _number(value)) for name, value in shap.items()), key=lambda item: -(item[1] or 0.0)
        )
        for name, contribution in ranked[:MAX_CONTRIBUTIONS]:
            if contribution is None or contribution <= 0:
                continue
            value = _number(features.get(name))
            shown = f"{name}={value:.3g}" if value is not None else name
            contributions.extend(_codes([f"{shown} ({contribution:+.2f})"], 1))
    if contributions:
        statements.append(
            ("Model contributions (SHAP; positive pushes toward anomalous)", ", ".join(contributions))
        )

    mentioned = " ".join(contributions)
    glossary = [
        (name, description) for name, description in (feature_descriptions or {}).items()
        if re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", mentioned)
    ]
    return Facts(statements, glossary)
