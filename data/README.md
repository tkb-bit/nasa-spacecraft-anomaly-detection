# Dataset Documentation — NASA SMAP & MSL Spacecraft Telemetry (Telemanom)

- **Source**: [NASA Telemanom Dataset](https://github.com/khundman/telemanom) via Hugging Face mirror ([appleparan/telemanom](https://huggingface.co/datasets/appleparan/telemanom))
- **Paper**: Hundman et al., *"Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding"*, KDD 2018
- **License**: NASA Open Source / Apache-2.0
- **Contents**: Multivariate telemetry channels from NASA's Soil Moisture Active Passive (**SMAP**) satellite and Mars Science Laboratory (**MSL / Curiosity**) rover, plus ground-truth anomaly sequence intervals (`labeled_anomalies.csv`).

## Reproducible Download

```bash
python scripts/download_data.py
```

## Limitations

- Telemetry channels are anonymized/normalized 25-feature (SMAP) or 55-feature (MSL) command + sensor streams (`s_0` = primary telemetry signal, `s_1..` = one-hot telecommand channels).
- Models are trained per spacecraft telemetry channel on nominal (unlabeled) train streams and evaluated on held-out test streams with `labeled_anomalies.csv` point-adjusted / window F1 metrics.
