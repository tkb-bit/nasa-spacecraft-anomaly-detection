"""Train per-channel PyTorch LSTM predictors on NASA SMAP/MSL telemetry and evaluate against Telemanom labels."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.download_data import CHANNELS, download_telemanom
from src.models.lstm_ae import TelemetryLSTM
from src.services.detector import SEQ_LEN, SpacecraftAnomalyService, build_sequences


def train_all_channels() -> None:
    raw_dir = download_telemanom()
    models_dir = ROOT_DIR / "models"
    docs_dir = ROOT_DIR / "docs"
    models_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    for ch in CHANNELS:
        df_tr = pd.read_parquet(raw_dir / "train" / f"{ch}.parquet")
        x_tr, y_tr = build_sequences(df_tr, seq_len=SEQ_LEN)

        ds = TensorDataset(torch.tensor(x_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32))
        loader = DataLoader(ds, batch_size=128, shuffle=True)

        model = TelemetryLSTM(input_dim=x_tr.shape[2], hidden_dim=64, num_layers=2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        loss_fn = nn.SmoothL1Loss()

        model.train()
        for _epoch in range(10):
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()

        torch.save({"model_state_dict": model.state_dict(), "input_dim": int(x_tr.shape[2])}, models_dir / f"{ch}_lstm.pt")
        print(f"Trained LSTM model for NASA channel {ch} ({len(x_tr)} sequences)")

    svc = SpacecraftAnomalyService(raw_dir=raw_dir, models_dir=models_dir)
    channel_reports = []
    tot_tp = tot_fp = tot_fn = 0
    if_tp = if_fp = if_fn = 0

    for ch in CHANNELS:
        res = svc.inspect_channel(ch)
        lm = res["lstm_metrics"]
        im = res["isolation_forest_metrics"]
        tot_tp += lm["tp"]
        tot_fp += lm["fp"]
        tot_fn += lm["fn"]
        if_tp += im["tp"]
        if_fp += im["fp"]
        if_fn += im["fn"]
        channel_reports.append(
            {
                "chan_id": ch,
                "spacecraft": res["spacecraft"],
                "lstm_f1": lm["f1"],
                "lstm_precision": lm["precision"],
                "lstm_recall": lm["recall"],
                "if_f1": im["f1"],
                "true_events": len(res["true_intervals"]),
                "pred_events": len(res["predicted_intervals"]),
            }
        )

    def _micro(tp: int, fp: int, fn: int) -> dict[str, float]:
        p = tp / max(1, tp + fp)
        r = tp / max(1, tp + fn)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        return {"precision": round(p, 4), "recall": round(r, 4), "micro_f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn}

    summary = {
        "dataset": "NASA SMAP & MSL Telemanom (12-channel benchmark)",
        "device": str(device),
        "models": {
            "lstm_ewma": _micro(tot_tp, tot_fp, tot_fn),
            "isolation_forest_baseline": _micro(if_tp, if_fp, if_fn),
        },
        "channels": channel_reports,
    }
    (docs_dir / "benchmark_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["models"], indent=2))


if __name__ == "__main__":
    train_all_channels()
