"""Download NASA SMAP & MSL telemetry channels and labeled_anomalies.csv from Hugging Face."""

from __future__ import annotations

import logging
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("telemanom_download")

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
BASE_URL = "https://huggingface.co/datasets/appleparan/telemanom/resolve/main"

# Diverse 12-channel benchmark across SMAP (satellite) and MSL (Curiosity rover)
CHANNELS = [
    "P-1", "S-1", "E-1", "E-2", "A-1", "D-1",
    "M-1", "M-2", "F-5", "T-4", "C-1", "D-14",
]


def _fetch(url: str, dest: Path, force: bool = False) -> str:
    if dest.exists() and not force and dest.stat().st_size > 0:
        return dest.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp, open(dest, "wb") as fh:
        fh.write(resp.read())
    return dest.name


def download_telemanom(channels: list[str] | None = None, force: bool = False) -> Path:
    """Download labeled_anomalies.csv and train/test parquet telemetry streams concurrently."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    targets = channels or CHANNELS
    jobs = [(f"{BASE_URL}/labeled_anomalies.csv", RAW_DIR / "labeled_anomalies.csv")]
    for ch in targets:
        jobs.append((f"{BASE_URL}/data/train/{ch}.parquet", RAW_DIR / "train" / f"{ch}.parquet"))
        jobs.append((f"{BASE_URL}/data/test/{ch}.parquet", RAW_DIR / "test" / f"{ch}.parquet"))

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_fetch, url, dest, force) for url, dest in jobs]
        for fut in as_completed(futs):
            fut.result()
    logger.info("Downloaded %d NASA telemetry channels + labels.", len(targets))
    return RAW_DIR


if __name__ == "__main__":
    download_telemanom()
