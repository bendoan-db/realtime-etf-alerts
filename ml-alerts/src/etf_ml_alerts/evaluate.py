"""Evaluate the anomaly model against labelled anomaly windows.

Labels are time windows per ETF and venue (the simulator's ground truth, or
analyst-confirmed incidents on real data). They are used for evaluation only;
the model itself is trained without them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

LABEL_COLUMNS = ["kind", "etf_id", "venue", "start_time", "end_time"]


def _to_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True)


def label_quotes(frame: pd.DataFrame, anomalies: pd.DataFrame) -> pd.Series:
    """The kind of anomaly each quote falls in, or "" for none.

    `frame` needs etf_id, venue, event_time; `anomalies` needs LABEL_COLUMNS.
    """
    labels = pd.Series("", index=frame.index, dtype="object")
    if anomalies.empty or frame.empty:
        return labels
    event_time = _to_utc(frame["event_time"])
    starts, ends = _to_utc(anomalies["start_time"]), _to_utc(anomalies["end_time"])
    groups = frame.groupby(["etf_id", "venue"]).indices
    for position, anomaly in enumerate(anomalies.itertuples(index=False)):
        rows = groups.get((anomaly.etf_id, anomaly.venue))
        if rows is None:
            continue
        times = event_time.iloc[rows]
        inside = rows[((times >= starts.iloc[position]) & (times < ends.iloc[position])).to_numpy()]
        labels.iloc[inside] = anomaly.kind
    return labels


def evaluate(scores: np.ndarray, flagged: np.ndarray, labels: pd.Series) -> dict[str, float]:
    """Quote-level precision, recall, and PR-AUC, plus recall per anomaly kind."""
    anomalous = (labels != "").to_numpy()
    flagged = np.asarray(flagged, dtype=bool)
    true_positives = int((flagged & anomalous).sum())
    metrics = {
        "quotes": float(len(labels)),
        "anomalous_quotes": float(anomalous.sum()),
        "flagged_quotes": float(flagged.sum()),
        "precision": true_positives / flagged.sum() if flagged.any() else 0.0,
        "recall": true_positives / anomalous.sum() if anomalous.any() else 0.0,
    }
    if anomalous.any() and not anomalous.all():
        metrics["pr_auc"] = float(average_precision_score(anomalous, scores))
    for kind in sorted(set(labels) - {""}):
        of_kind = (labels == kind).to_numpy()
        metrics[f"recall_{kind}"] = float((flagged & of_kind).sum() / of_kind.sum())
    return metrics


def anomaly_recall(frame: pd.DataFrame, flagged: np.ndarray, anomalies: pd.DataFrame) -> dict[str, float]:
    """Share of anomalies, per kind, with at least one flagged quote (among anomalies that have quotes)."""
    flagged = np.asarray(flagged, dtype=bool)
    event_time = _to_utc(frame["event_time"])
    starts, ends = _to_utc(anomalies["start_time"]), _to_utc(anomalies["end_time"])
    groups = frame.groupby(["etf_id", "venue"]).indices
    seen: dict[str, int] = {}
    caught: dict[str, int] = {}
    for position, anomaly in enumerate(anomalies.itertuples(index=False)):
        rows = groups.get((anomaly.etf_id, anomaly.venue))
        if rows is None:
            continue
        times = event_time.iloc[rows]
        inside = rows[((times >= starts.iloc[position]) & (times < ends.iloc[position])).to_numpy()]
        if len(inside) == 0:
            continue
        seen[anomaly.kind] = seen.get(anomaly.kind, 0) + 1
        caught[anomaly.kind] = caught.get(anomaly.kind, 0) + int(flagged[inside].any())
    return {f"anomaly_recall_{kind}": caught[kind] / seen[kind] for kind in sorted(seen)}
