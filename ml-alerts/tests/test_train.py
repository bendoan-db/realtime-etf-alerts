import numpy as np
import pandas as pd
import pytest

from etf_ml_alerts.evaluate import anomaly_recall, evaluate, label_quotes
from etf_ml_alerts.model import anomaly_scores
from etf_ml_alerts.train import example_rows, fit


def test_threshold_is_the_configured_quantile_of_training_scores(cfg, trained):
    quantile = cfg.model.threshold.quantile
    assert trained.threshold == pytest.approx(np.quantile(trained.scores, quantile))
    assert (trained.scores >= trained.threshold).mean() == pytest.approx(1 - quantile, abs=2e-4)
    assert 0 < trained.scores.min() and trained.scores.max() <= 1


def test_injected_anomalies_score_higher_than_normal_quotes(data, trained):
    frame, anomalies = data
    labels = label_quotes(frame, anomalies)
    assert trained.scores[labels != ""].min() > np.quantile(trained.scores[labels == ""], 0.99)


def test_training_is_reproducible(cfg, data, trained):
    again = fit(data[0], cfg)
    assert again.threshold == trained.threshold
    np.testing.assert_array_equal(again.scores, trained.scores)


def test_explainer_direction_is_measured(trained):
    assert trained.shap_sign in (1.0, -1.0)


def test_missing_values_are_rejected(cfg, data):
    frame = data[0].copy()
    frame.loc[5, "ret_z"] = np.nan
    with pytest.raises(ValueError, match="missing or infinite"):
        fit(frame, cfg)


def test_example_rows_contain_anomalous_and_ordinary_quotes(cfg, data, trained):
    example = example_rows(data[0], trained)
    scores = anomaly_scores(trained.estimator, example[cfg.model.features].to_numpy("float64"))
    assert len(example) == 5
    assert (scores[:2] >= trained.threshold).all() and (scores[2:] < trained.threshold).all()


def test_label_quotes_marks_only_quotes_inside_a_window(data):
    frame, anomalies = data
    labels = label_quotes(frame, anomalies)
    assert (labels != "").sum() == 12 * len(anomalies)
    first = anomalies.iloc[0]
    inside = frame[(frame["etf_id"] == first["etf_id"]) & (frame["venue"] == first["venue"])
                   & (frame["event_time"] >= first["start_time"]) & (frame["event_time"] < first["end_time"])]
    assert set(labels[inside.index]) == {first["kind"]}
    other_key = frame[(frame["etf_id"] != first["etf_id"]) & (frame["event_time"] == first["start_time"])]
    assert (labels[other_key.index] != first["kind"]).all() or other_key.empty


def test_label_quotes_without_anomalies(data):
    frame, anomalies = data
    assert (label_quotes(frame, anomalies.iloc[0:0]) == "").all()


def test_evaluation_metrics(data, trained):
    frame, anomalies = data
    labels = label_quotes(frame, anomalies)
    flagged = trained.scores >= trained.threshold
    metrics = evaluate(trained.scores, flagged, labels)
    assert metrics["quotes"] == len(frame) and metrics["anomalous_quotes"] == 12 * len(anomalies)
    assert metrics["flagged_quotes"] == flagged.sum()
    assert metrics["precision"] == pytest.approx((flagged & (labels != "")).sum() / flagged.sum())
    assert metrics["precision"] > 0.9 and metrics["pr_auc"] > 0.9
    assert {"recall_PRICE_SPIKE", "recall_SPREAD_BLOWOUT", "recall_VENUE_DISLOCATION"} <= set(metrics)

    by_anomaly = anomaly_recall(frame, trained.scores >= np.quantile(trained.scores, 0.99), anomalies)
    assert by_anomaly == {
        "anomaly_recall_PRICE_SPIKE": 1.0, "anomaly_recall_SPREAD_BLOWOUT": 1.0, "anomaly_recall_VENUE_DISLOCATION": 1.0
    }


def test_evaluation_with_hand_made_values():
    labels = pd.Series(["", "", "A", "A", "B", ""])
    scores = np.array([0.1, 0.9, 0.8, 0.2, 0.7, 0.3])
    metrics = evaluate(scores, scores >= 0.5, labels)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["recall_A"] == 0.5 and metrics["recall_B"] == 1.0
