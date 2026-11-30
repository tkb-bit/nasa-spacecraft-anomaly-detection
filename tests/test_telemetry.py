"""Automated tests for NASA spacecraft telemetry anomaly detection."""

from __future__ import annotations

import io
import numpy as np
import pandas as pd
import pytest

import app as app_module
from src.services.detector import (
    build_sequences,
    dynamic_error_threshold,
    event_f1,
    ewma_smooth,
    parse_telemetry_csv,
)


def test_ewma_dynamic_threshold_and_event_f1() -> None:
    df = pd.DataFrame({"timestep": np.arange(160), "value": np.sin(np.linspace(0, 12, 160)), "cmd_0": np.zeros(160)})
    x, y = build_sequences(df, seq_len=40)
    assert x.shape == (120, 40, 2) and y.shape == (120,)

    err = np.full(120, 0.02, dtype=np.float32)
    err[50:65] = 0.85
    smoothed = ewma_smooth(err, span=10)
    thresh, intervals = dynamic_error_threshold(smoothed)
    assert thresh > 0.05 and len(intervals) >= 1

    scores = event_f1([[90, 105]], [[92, 102]])
    assert scores["f1"] == 1.0


def test_csv_validation_and_flask_endpoints() -> None:
    with pytest.raises(ValueError, match="empty"):
        parse_telemetry_csv(b"")

    vals = np.sin(np.linspace(0, 20, 150))
    vals[95:110] += 3.5
    csv_bytes = ("value\n" + "\n".join(f"{v:.4f}" for v in vals)).encode("utf-8")

    client = app_module.app.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/api/health").status_code == 200

    up = client.post(
        "/api/upload-csv",
        data={"file": (io.BytesIO(csv_bytes), "probe.csv")},
        content_type="multipart/form-data",
    )
    assert up.status_code == 200
    assert up.get_json()["num_samples"] == 150

    bad = client.post("/api/inspect", json={"chan_id": "NON_EXISTENT"})
    assert bad.status_code == 400
