# Machine Learning-Based C2 Detection System

## Project Overview
This academic cybersecurity project focuses on detecting potential Command-and-Control (C2) network communications using machine learning and network traffic analysis. The system combines a Random Forest classifier with Zeek network monitoring to support traffic classification, live predictions, and security alerting.

## Objectives
- Identify suspicious C2 network traffic.
- Apply machine learning to network security monitoring.
- Extract and analyze network traffic features.
- Evaluate classification performance.
- Support security monitoring and incident detection.

## Technologies Used
- Python, Random Forest, Scikit-learn, Zeek, Jupyter Notebook, Kali Linux, Bash

## System Architecture
Network Traffic → Zeek Monitoring → Feature Extraction → Machine Learning Classification → Security Alerts and Dashboard

## Dataset
The project uses the BH-KSU23 dataset for model development and evaluation.

| Parameter | Value |
|---|---:|
| Total records | 468,575 |
| Training records | 374,860 |
| Testing records | 93,715 |
| Network features | 32 |
| Training split | 80% |
| Testing split | 20% |

## Model Performance

| Metric | Result |
|---|---:|
| Test accuracy | 99.75% |
| Weighted precision | 99.75% |
| Weighted recall | 99.75% |
| Weighted F1-score | 99.75% |
| Mean cross-validation F1-score | 99.72% |

The model correctly classified 93,481 out of 93,715 test records, with 234 misclassifications.

### Confusion Matrix
![Confusion Matrix](ml/reports/confusion_matrix.png)

### Feature Importance
![Feature Importance](ml/reports/feature_importance.png)

Detailed evaluation results are available in the `ml/reports/` directory.

## Repository Structure
```text
ml/
├── notebooks/    # Data exploration and model evaluation
├── reports/      # Performance metrics and visualizations
└── src/          # Data processing and model training

testing/
├── src/          # Feature extraction and prediction
├── tools/        # Monitoring, alerting and dashboard tools
├── models/       # Supporting model feature files
└── reports/      # Prediction and alert outputs

scripts/          # Environment setup scripts
requirements.txt  # Python dependencies
```

## Installation
Clone the repository and install the Python dependencies:

```bash
git clone https://github.com/Janarafat/c2-ml-live-detector.git
cd c2-ml-live-detector
pip install -r requirements.txt
```

Zeek must be installed separately for live network monitoring. The original dataset and trained model are not included in this repository. Additional setup and model training are required before running live predictions.

## Limitations
- Reported performance reflects the project's test dataset and does not guarantee equivalent performance on unseen real-world network traffic.
- Live monitoring requires an appropriately configured environment.
- This prototype is intended for educational and authorized security testing purposes.

## Academic Context
Developed as a collaborative academic cybersecurity project at the University of Prince Mugrin, within the Cybersecurity and Forensic Computing program.

## Disclaimer
This project is intended for educational, research, and defensive cybersecurity purposes.
