# OrbitalWatch — NASA Spacecraft Telemetry Anomaly Detection

Unsupervised multivariate anomaly detection on **NASA SMAP satellite** and **MSL Curiosity rover** telemetry channels using per-channel **PyTorch LSTM sequence predictors**, **EWMA error smoothing**, and **nonparametric dynamic thresholding (Telemanom)**, benchmarked against an **Isolation Forest** baseline.

![OrbitalWatch Dark Mode](assets/dashboard_dark.png)

## Problem Statement

Spacecraft generate thousands of multivariate command-and-sensor telemetry streams where labeled anomalies are scarce and vary wildly across subsystems. **OrbitalWatch** learns nominal sensor trajectories from healthy training streams and flags sustained prediction-error excursions without needing anomaly labels at training time.

## Features

- **Multivariate Sequence Prediction**: 2-layer PyTorch LSTM (`seq_len=40`) modeling sensor dynamics conditioned on telecommand channels.
- **Dynamic EWMA Thresholding**: Exponentially weighted moving-average error smoothing paired with Telemanom-style nonparametric threshold selection and interval merging.
- **Event-Level Ground Truth Evaluation**: Compares predicted anomaly intervals against NASA `labeled_anomalies.csv` across 12 SMAP & MSL channels.
- **Custom Telemetry CSV Scanner**: Upload any single/multi-channel numeric CSV stream for instant anomaly interval detection.

## Architecture

```text
SMAP / MSL Parquet Stream (value + telecommands)
   │
   ▼
[Sliding Window Builder (seq=40)] ──► [Per-Channel PyTorch TelemetryLSTM]
   │                                            │
   └──────────────────► Residual |y - ŷ| ◄──────┘
                              │
                              ▼
             [EWMA Smoothing + Dynamic Threshold]
                              │
                              ▼
       Anomaly Intervals vs NASA labeled_anomalies.csv
```

## Dataset Source

- **NASA SMAP & MSL Telemanom Dataset** (`appleparan/telemanom` on Hugging Face; Hundman et al., KDD 2018).
- Evaluated across 12 channels: `P-1, S-1, E-1, E-2, A-1, D-1` (SMAP) and `M-1, M-2, F-5, T-4, C-1, D-14` (MSL). See [data/README.md](data/README.md).

## Installation & How to Run

```bash
git clone https://github.com/tkb-bit/nasa-spacecraft-anomaly-detection.git
cd nasa-spacecraft-anomaly-detection
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/train_and_eval.py   # optional: pre-trained weights in models/
python app.py
```

Open `http://127.0.0.1:8002` in your browser.

## Measured 12-Channel Benchmark Performance

Evaluated with event-level overlap scoring against NASA `labeled_anomalies.csv`:

| Model | Event Precision | Event Recall | Micro F1 | True Positives | False Positives |
|:---|---:|---:|---:|---:|---:|
| **PyTorch LSTM + Dynamic EWMA** | **17.65%** | 52.94% | **26.47%** | 9 | **42** |
| Isolation Forest Baseline | 13.19% | **70.59%** | 22.22% | 12 | 79 |

## Screenshots

| Dark Mode | Light Mode |
|:---:|:---:|
| ![Dark Mode](assets/dashboard_dark.png) | ![Light Mode](assets/dashboard_light.png) |

## Testing

```bash
pytest -v
```

## License

MIT License — see [LICENSE](LICENSE).
