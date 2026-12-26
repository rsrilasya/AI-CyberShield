
# AI CyberShield

AI-Powered Network Threat Detection Platform

## Project Overview

AI CyberShield is a machine-learning-based cybersecurity prototype
that analyses network traffic datasets and identifies potential
malicious traffic and anomalies.

## Features

- Network traffic CSV upload
- Random Forest attack classification
- Isolation Forest anomaly detection
- Risk score calculation
- Threat severity classification
- SQLite security alert history
- Interactive Streamlit dashboard
- CSV and PDF security reports

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Random Forest
- Isolation Forest
- Streamlit
- Plotly
- SQLite
- ReportLab

## Dataset

NSL-KDD network intrusion detection dataset.

## Installation

```bash
git clone YOUR_REPOSITORY_URL
cd AI-CyberShield

python -m venv .venv

# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

## Model Training

```bash
python -m src.train_model
```

## Detection Test

```bash
python -m tests.test_detection
```

## Project Structure

```text
AI_CyberShield/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── reports/
├── src/
├── tests/
├── app.py
├── requirements.txt
└── README.md
```

## Limitations

This is a dataset-based research prototype. It does not
capture live network packets, block attacks, or replace
an operational intrusion detection system.

## Future Enhancements

- Live network traffic monitoring
- Zeek and Suricata integration
- Threat intelligence integration
- Advanced attack classification
- Real-time alert notifications
