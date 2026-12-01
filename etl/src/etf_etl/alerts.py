"""Alert lifecycle: turn flagged quotes into alert events.

  * An alert is identified by (ETF, venue, alert type, time bucket). The first
    flagged quote raises it.
  * It stays open until `cooldown_seconds` after its last occurrence inside its
    own bucket. A flagged quote joins the open alert for its ETF, venue and type
    if there is one; otherwise it raises a new alert in its own bucket.
  * Joining is counted, and produces an `updated` event only when priority
    escalates. Everything else is collapsed into the open alert.

`decide` is a pure function of the scored quotes and the existing alert state,
so it can be tested without a database.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pandas as pd

from etf_etl.config import AlertingConfig
from etf_etl.features import FEATURE_COLUMNS, STAT_COLUMNS

RULE_ALERT = "PRICE_BAND_BREACH"
MODEL_ALERT = "MODEL_ANOMALY"
MAX_LINKED_EVENTS = 50


@dataclass
class AlertState:
    alert_id: str
    etf_id: str
    venue: str
    alert_type: str
    bucket_start: datetime
    first_fired: datetime
    last_fired: datetime
    occurrence_count: int
    max_priority: int               # 1 is most severe
    cooldown_until: datetime
    last_event_seq: int
    last_batch_id: int


@dataclass
class Decision:
    events: list[dict] = field(default_factory=list)          # rows for alert_events
    states: list[AlertState] = field(default_factory=list)    # alert_state rows to upsert
    n_suppressed: int = 0                                     # flagged occurrences that produced no event


@dataclass
class _Pending:
    """What one micro-batch contributes to one alert."""
    state: AlertState
    is_new: bool
    trigger: dict
    priority_before: int
    linked: list[str] = field(default_factory=list)
    occurrences: int = 0


def bucket_start(event_time: datetime, bucket_minutes: int) -> datetime:
    seconds = bucket_minutes * 60
    return datetime.fromtimestamp(event_time.timestamp() // seconds * seconds, tz=timezone.utc)


def alert_id_for(etf_id: str, venue: str, alert_type: str, bucket: datetime) -> str:
    key = f"{etf_id}|{venue}|{alert_type}|{bucket.isoformat()}"
    return hashlib.sha1(key.encode()).hexdigest()[:20]


def rule_priority(max_abs_z: float, ladder: dict[int, float]) -> int:
    """Most severe priority whose minimum |z| is met; least severe if none is."""
    for priority in sorted(ladder):
        if max_abs_z >= ladder[priority]:
            return priority
    return max(ladder)


def _clean(value):
    """JSON-safe scalar: NaN and missing become None, numpy scalars become Python ones."""
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _payload(pending: _Pending, event_type: str, event_seq: int, batch_id: int) -> dict:
    state, row = pending.state, pending.trigger
    names, values = row.get("shap_feature_names"), row.get("shap_values")
    shap = {n: float(v) for n, v in zip(names, values)} if names is not None and values is not None else None
    return {
        "event_id": f"{state.alert_id}:{event_seq}",
        "alert_id": state.alert_id,
        "event_type": event_type,
        "event_seq": event_seq,
        "trigger_event_id": row["event_id"],
        "etf_id": state.etf_id,
        "venue": state.venue,
        "alert_type": state.alert_type,
        "priority": state.max_priority,
        # The triggering quote and what it was scored against, so that the alert
        # can be explained from its payload alone.
        "quote": {name: _clean(row.get(name)) for name in ("bid", "ask", "bid_size", "ask_size")},
        "statistics": {name: _clean(row.get(name)) for name in STAT_COLUMNS},
        "scores": {
            "bid_z": _clean(row.get("bid_z")),
            "ask_z": _clean(row.get("ask_z")),
            "anomaly_score": _clean(row.get("anomaly_score")),
            "anomaly_threshold": _clean(row.get("anomaly_threshold")),
        },
        "features": {name: _clean(row.get(name)) for name in FEATURE_COLUMNS},
        "reason_codes": list(row.get("reason_codes") or []),
        "shap_reason_codes": list(row["shap_reason_codes"]) if row.get("shap_reason_codes") is not None else None,
        "shap_values": shap,
        "rules_version": row.get("rules_version"),
        "model_version": row.get("model_version"),
        "scoring_mode": row.get("scoring_mode"),
        "model_unavailable": bool(row.get("model_unavailable", False)),
        "linked_event_ids": pending.linked[:MAX_LINKED_EVENTS],
        "occurrences_in_batch": pending.occurrences,
        "bucket_start": _iso(state.bucket_start),
        "event_time": _iso(row["event_time"]),
        "trigger_source_ts": _iso(row["source_ts"]),
        "batch_id": batch_id,
    }


def decide(scored: pd.DataFrame, existing: list[AlertState], cfg: AlertingConfig, batch_id: int) -> Decision:
    """Apply the alert lifecycle to one micro-batch of scored quotes.

    `scored` is in processing order and has, per quote: identifiers,
    `event_time` and `source_ts` (timezone-aware), `rule_alert`, `max_abs_z`,
    `model_alert`, plus the rule and model outputs carried into payloads.
    `existing` holds recent alert_state rows for the ETFs in the batch.
    """
    decision = Decision()
    flagged = scored[scored["rule_alert"] | scored["model_alert"]]
    if flagged.empty:
        return decision

    by_id = {s.alert_id: s for s in existing}
    latest: dict[tuple[str, str, str], AlertState] = {}
    for s in existing:
        key = (s.etf_id, s.venue, s.alert_type)
        if key not in latest or s.bucket_start > latest[key].bucket_start:
            latest[key] = s

    cooldown = timedelta(seconds=cfg.cooldown_seconds)
    pending: dict[str, _Pending] = {}
    n_occurrences = 0

    for row in flagged.to_dict("records"):
        occurrences = []
        if row["rule_alert"]:
            occurrences.append((RULE_ALERT, rule_priority(row["max_abs_z"], cfg.priority_by_abs_z)))
        if row["model_alert"]:
            occurrences.append((MODEL_ALERT, cfg.model_alert_priority))

        for alert_type, priority in occurrences:
            n_occurrences += 1
            event_time = row["event_time"]
            bucket = bucket_start(event_time, cfg.bucket_minutes)
            key = (row["etf_id"], row["venue"], alert_type)

            # The alert for this quote's own bucket, else a previous alert still open.
            state = by_id.get(alert_id_for(row["etf_id"], row["venue"], alert_type, bucket))
            in_own_bucket = True
            if state is None:
                previous = latest.get(key)
                if previous is not None and previous.bucket_start <= event_time < previous.cooldown_until:
                    state, in_own_bucket = previous, False

            if state is None:
                state = AlertState(
                    alert_id=alert_id_for(row["etf_id"], row["venue"], alert_type, bucket),
                    etf_id=row["etf_id"], venue=row["venue"], alert_type=alert_type,
                    bucket_start=bucket, first_fired=event_time, last_fired=event_time,
                    occurrence_count=0, max_priority=priority, cooldown_until=event_time + cooldown,
                    last_event_seq=0, last_batch_id=batch_id,
                )
                by_id[state.alert_id] = state
                previous = latest.get(key)
                if previous is None or bucket > previous.bucket_start:
                    latest[key] = state
                pending[state.alert_id] = _Pending(state=state, is_new=True, trigger=row, priority_before=priority)

            entry = pending.get(state.alert_id)
            if entry is None:
                entry = pending[state.alert_id] = _Pending(
                    state=state, is_new=False, trigger=row, priority_before=state.max_priority
                )

            state.occurrence_count += 1
            state.last_fired = max(state.last_fired, event_time)
            if in_own_bucket:
                # Only occurrences in the alert's own bucket keep it open, so a
                # condition that never stops still yields a new alert per bucket.
                state.cooldown_until = max(state.cooldown_until, event_time + cooldown)
            state.last_batch_id = batch_id
            entry.occurrences += 1
            entry.linked.append(row["event_id"])
            if priority < state.max_priority:
                state.max_priority = priority
                entry.trigger = row             # the most severe quote explains the escalation

    for entry in pending.values():
        state = entry.state
        if entry.is_new:
            event_type = "raised"
        elif state.max_priority < entry.priority_before:
            event_type = "updated"
        else:
            event_type = None
        if event_type:
            state.last_event_seq += 1
            payload = _payload(entry, event_type, state.last_event_seq, batch_id)
            decision.events.append({
                "event_id": payload["event_id"],
                "alert_id": state.alert_id,
                "event_type": event_type,
                "event_seq": state.last_event_seq,
                "etf_id": state.etf_id,
                "venue": state.venue,
                "alert_type": state.alert_type,
                "priority": state.max_priority,
                "event_time": entry.trigger["event_time"],
                "trigger_source_ts": entry.trigger["source_ts"],
                "batch_id": batch_id,
                "payload": payload,
            })
        decision.states.append(state)
    decision.n_suppressed = n_occurrences - len(decision.events)
    return decision
