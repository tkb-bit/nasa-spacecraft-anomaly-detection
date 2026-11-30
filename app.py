"""Flask application for NASA SMAP/MSL Spacecraft Telemetry Anomaly Detection."""

from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from src.services.detector import SpacecraftAnomalyService

ROOT_DIR = Path(__file__).resolve().parent
RAW_DIR = ROOT_DIR / "data" / "raw"
MODELS_DIR = ROOT_DIR / "models"
BENCH_PATH = ROOT_DIR / "docs" / "benchmark_results.json"

app = Flask(__name__, template_folder=str(ROOT_DIR / "templates"), static_folder=str(ROOT_DIR / "static"))
_service: SpacecraftAnomalyService | None = None


def get_service() -> SpacecraftAnomalyService:
    global _service
    if _service is None:
        _service = SpacecraftAnomalyService(raw_dir=RAW_DIR, models_dir=MODELS_DIR)
    return _service


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/health")
def health():
    svc = get_service()
    return jsonify({"status": "ok", "channels": len(svc.list_channels()), "device": str(svc.device)})


@app.get("/api/channels")
def list_channels():
    return jsonify({"channels": get_service().list_channels()})


@app.get("/api/benchmark")
def benchmark():
    if not BENCH_PATH.exists():
        return jsonify({"available": False})
    return jsonify({"available": True, **json.loads(BENCH_PATH.read_text(encoding="utf-8"))})


@app.post("/api/inspect")
def inspect_channel():
    payload = request.get_json(silent=True) or {}
    chan_id = str(payload.get("chan_id", "")).strip()
    if not chan_id:
        return jsonify({"detail": "chan_id is required."}), 400
    try:
        return jsonify(get_service().inspect_channel(chan_id))
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 400
    except Exception as exc:
        return jsonify({"detail": f"Telemetry inspection error: {exc}"}), 500


@app.post("/api/upload-csv")
def upload_csv():
    if "file" not in request.files:
        return jsonify({"detail": "Missing file upload."}), 400
    try:
        f = request.files["file"]
        return jsonify(get_service().analyze_uploaded_csv(f.read(), f.filename or "telemetry.csv"))
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 400


if __name__ == "__main__":
    get_service()
    app.run(host="127.0.0.1", port=8002, debug=False)
