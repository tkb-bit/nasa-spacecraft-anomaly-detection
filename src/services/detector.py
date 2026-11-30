"""Telemetry windowing, EWMA dynamic thresholding (Telemanom), and Isolation Forest detection."""

from __future__ import annotations

import ast
import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest

from src.models.lstm_ae import TelemetryLSTM

SEQ_LEN = 40


def build_sequences(df: pd.DataFrame, seq_len: int = SEQ_LEN) -> tuple[np.ndarray, np.ndarray]:
    """Convert telemetry dataframe into sliding (X, y_next_value) arrays."""
    feat_cols = [c for c in df.columns if c != "timestep"]
    arr = df[feat_cols].to_numpy(dtype=np.float32)
    if len(arr) <= seq_len:
        raise ValueError(f"Telemetry stream too short ({len(arr)} rows; need > {seq_len}).")
    n = len(arr) - seq_len
    xs = np.lib.stride_tricks.sliding_window_view(arr[:-1], (seq_len, arr.shape[1]))[:, 0, :, :]
    ys = arr[seq_len:, 0]  # predict primary telemetry channel 'value'
    return np.ascontiguousarray(xs, dtype=np.float32), np.ascontiguousarray(ys, dtype=np.float32)


def ewma_smooth(errors: np.ndarray, span: int = 25) -> np.ndarray:
    """Apply exponential moving average smoothing to absolute prediction errors."""
    return pd.Series(errors).ewm(span=span, adjust=False).mean().to_numpy(dtype=np.float32)


def dynamic_error_threshold(smoothed_errors: np.ndarray, z_candidates: tuple[float, ...] = (2.5, 3.0, 3.5, 4.0, 4.5, 5.0)) -> tuple[float, list[list[int]]]:
    """Nonparametric dynamic threshold selection maximizing normalized mean-drop outside anomaly windows."""
    mu = float(np.mean(smoothed_errors))
    sd = float(np.std(smoothed_errors))
    if sd < 1e-8:
        return mu + 1e-4, []

    best_score = -1.0
    best_thresh = mu + 3.5 * sd
    for z in z_candidates:
        thresh = mu + z * sd
        anom_mask = smoothed_errors > thresh
        n_anom = int(np.sum(anom_mask))
        if n_anom == 0 or n_anom > len(smoothed_errors) * 0.45:
            continue
        nom = smoothed_errors[~anom_mask]
        delta_mu = (mu - float(np.mean(nom))) / max(mu, 1e-6)
        delta_sd = (sd - float(np.std(nom))) / max(sd, 1e-6)
        # Count contiguous anomalous sequences to penalize fragmented false positives
        transitions = np.diff(anom_mask.astype(int), prepend=0)
        n_events = max(1, int(np.sum(transitions == 1)))
        score = (delta_mu + delta_sd) / (n_events ** 0.5)
        if score > best_score:
            best_score = score
            best_thresh = thresh

    intervals = mask_to_intervals(smoothed_errors > best_thresh, min_len=4, pad_offset=SEQ_LEN)
    return round(float(best_thresh), 6), intervals


def mask_to_intervals(mask: np.ndarray, min_len: int = 8, pad_offset: int = 0, merge_gap: int = 35) -> list[list[int]]:
    """Convert boolean anomaly mask into merged [start, end] index intervals."""
    raw: list[list[int]] = []
    in_anom = False
    start = 0
    for idx, val in enumerate(mask):
        if val and not in_anom:
            in_anom = True
            start = idx
        elif not val and in_anom:
            in_anom = False
            if idx - start >= min_len:
                raw.append([start + pad_offset, idx - 1 + pad_offset])
    if in_anom and len(mask) - start >= min_len:
        raw.append([start + pad_offset, len(mask) - 1 + pad_offset])

    if not raw:
        return []
    merged: list[list[int]] = [raw[0]]
    for s, e in raw[1:]:
        if s - merged[-1][1] <= merge_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged


def event_f1(pred_intervals: list[list[int]], true_intervals: list[list[int]]) -> dict[str, float]:
    """Compute Telemanom event-level precision, recall, and F1 (1 TP per matched true event)."""
    if not true_intervals and not pred_intervals:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "fp": 0, "fn": 0}

    matched_true: set[int] = set()
    fp = 0
    for ps, pe in pred_intervals:
        hit = False
        for tidx, (ts, te) in enumerate(true_intervals):
            if not (pe < ts or ps > te):
                hit = True
                matched_true.add(tidx)
        if not hit:
            fp += 1
    tp = len(matched_true)
    fn = len(true_intervals) - tp
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, len(true_intervals))
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}


def isolation_forest_intervals(train_vals: np.ndarray, test_vals: np.ndarray, seq_len: int = SEQ_LEN) -> tuple[np.ndarray, list[list[int]]]:
    """Rolling-window feature Isolation Forest baseline."""
    def _feats(v: np.ndarray) -> np.ndarray:
        wins = np.lib.stride_tricks.sliding_window_view(v, seq_len)
        return np.column_stack([
            np.mean(wins, axis=1),
            np.std(wins, axis=1),
            np.max(wins, axis=1) - np.min(wins, axis=1),
            wins[:, -1] - wins[:, 0],
        ])

    f_tr = _feats(train_vals)
    f_te = _feats(test_vals)
    clf = IsolationForest(contamination=0.04, random_state=42, n_estimators=120)
    clf.fit(f_tr)
    raw_scores = -clf.decision_function(f_te)
    preds = clf.predict(f_te) == -1
    return raw_scores.astype(np.float32), mask_to_intervals(preds, min_len=5, pad_offset=seq_len)


def parse_telemetry_csv(raw_bytes: bytes) -> pd.DataFrame:
    """Parse uploaded single/multi-channel telemetry CSV into standardized DataFrame."""
    if not raw_bytes:
        raise ValueError("Uploaded CSV is empty.")
    df = pd.read_csv(io.BytesIO(raw_bytes))
    if df.empty:
        raise ValueError("Uploaded CSV has no rows.")
    num_df = df.select_dtypes(include=[np.number]).dropna()
    if len(num_df) <= SEQ_LEN + 10:
        raise ValueError(f"Telemetry CSV needs more than {SEQ_LEN + 10} numeric rows.")
    if "value" not in num_df.columns:
        num_df = num_df.rename(columns={num_df.columns[0]: "value"})
    return num_df


class SpacecraftAnomalyService:
    """Loads trained per-channel LSTM models and runs inference on NASA or uploaded telemetry."""

    def __init__(self, raw_dir: Path, models_dir: Path) -> None:
        self.raw_dir = raw_dir
        self.models_dir = models_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.labels_df = self._load_labels()

    def _load_labels(self) -> pd.DataFrame:
        p = self.raw_dir / "labeled_anomalies.csv"
        if p.exists():
            return pd.read_csv(p)
        return pd.DataFrame(columns=["chan_id", "spacecraft", "anomaly_sequences", "class", "num_values"])

    def list_channels(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        test_dir = self.raw_dir / "test"
        if not test_dir.exists():
            return out
        for pq in sorted(test_dir.glob("*.parquet")):
            ch = pq.stem
            row = self.labels_df[self.labels_df["chan_id"] == ch]
            sc = str(row.iloc[0]["spacecraft"]) if not row.empty else "SMAP"
            seqs = ast.literal_eval(str(row.iloc[0]["anomaly_sequences"])) if not row.empty else []
            out.append({"chan_id": ch, "spacecraft": sc, "num_true_anomalies": len(seqs)})
        return out

    def inspect_channel(self, chan_id: str) -> dict[str, Any]:
        test_pq = self.raw_dir / "test" / f"{chan_id}.parquet"
        train_pq = self.raw_dir / "train" / f"{chan_id}.parquet"
        if not test_pq.exists() or not train_pq.exists():
            raise ValueError(f"Telemetry channel '{chan_id}' not found.")

        df_tr = pd.read_parquet(train_pq)
        df_te = pd.read_parquet(test_pq)
        x_te, y_te = build_sequences(df_te, seq_len=SEQ_LEN)

        ckpt_path = self.models_dir / f"{chan_id}_lstm.pt"
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            model = TelemetryLSTM(input_dim=x_te.shape[2]).to(self.device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            preds = []
            with torch.no_grad():
                for start in range(0, len(x_te), 512):
                    xb = torch.tensor(x_te[start : start + 512], dtype=torch.float32, device=self.device)
                    preds.append(model(xb).cpu().numpy())
            y_pred = np.concatenate(preds)
        else:
            # Persistence fallback if checkpoint unavailable
            y_pred = x_te[:, -1, 0]

        errors = np.abs(y_te - y_pred)
        smoothed = ewma_smooth(errors, span=25)
        threshold, pred_intervals = dynamic_error_threshold(smoothed)

        row = self.labels_df[self.labels_df["chan_id"] == chan_id]
        sc = str(row.iloc[0]["spacecraft"]) if not row.empty else "Unknown"
        true_intervals = ast.literal_eval(str(row.iloc[0]["anomaly_sequences"])) if not row.empty else []
        anom_classes = str(row.iloc[0]["class"]) if not row.empty else "[]"
        metrics = event_f1(pred_intervals, true_intervals)

        _, if_intervals = isolation_forest_intervals(
            df_tr["value"].to_numpy(dtype=np.float32),
            df_te["value"].to_numpy(dtype=np.float32),
        )
        if_metrics = event_f1(if_intervals, true_intervals)

        timesteps = df_te["timestep"].tolist() if "timestep" in df_te.columns else list(range(len(df_te)))
        # Downsample very long streams only for JSON chart lightness if > 4000 pts
        step = max(1, len(df_te) // 2500)
        return {
            "chan_id": chan_id,
            "spacecraft": sc,
            "anomaly_classes": anom_classes,
            "num_samples": len(df_te),
            "threshold": threshold,
            "predicted_intervals": pred_intervals,
            "true_intervals": true_intervals,
            "lstm_metrics": metrics,
            "isolation_forest_metrics": if_metrics,
            "timesteps": timesteps[::step],
            "values": np.round(df_te["value"].to_numpy(dtype=np.float32)[::step], 4).tolist(),
            "error_timesteps": timesteps[SEQ_LEN:][::step],
            "smoothed_errors": np.round(smoothed[::step], 5).tolist(),
        }

    def analyze_uploaded_csv(self, raw_bytes: bytes, filename: str) -> dict[str, Any]:
        df = parse_telemetry_csv(raw_bytes)
        vals = df["value"].to_numpy(dtype=np.float32)
        # Rolling baseline predictor for arbitrary CSV stream without pre-trained channel ID
        wins = np.lib.stride_tricks.sliding_window_view(vals[:-1], SEQ_LEN)
        pred = np.mean(wins, axis=1)
        errors = np.abs(vals[SEQ_LEN:] - pred)
        smoothed = ewma_smooth(errors, span=15)
        threshold, pred_intervals = dynamic_error_threshold(smoothed)
        timesteps = list(range(len(vals)))
        return {
            "chan_id": filename,
            "spacecraft": "Custom Upload",
            "num_samples": len(vals),
            "threshold": threshold,
            "predicted_intervals": pred_intervals,
            "true_intervals": [],
            "timesteps": timesteps,
            "values": np.round(vals, 4).tolist(),
            "error_timesteps": timesteps[SEQ_LEN:],
            "smoothed_errors": np.round(smoothed, 5).tolist(),
        }
