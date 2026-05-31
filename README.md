# NASA C-MAPSS RUL Prediction

A comprehensive end-to-end implementation for predicting Remaining Useful Life (RUL) of aircraft engines using NASA's Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) dataset.

## Project Overview

This project implements multiple machine learning and deep learning approaches to classify engine health states (Healthy, Warning, Critical) and predict RUL:

### Features
- **Data Loading**: NASA C-MAPSS dataset via official NASA repository
- **Preprocessing**: Normalization using training-set statistics, RUL discretization
- **Baseline Models**: Logistic Regression, Random Forest, SVM
- **Deep Learning Models**: MLP, 1D-CNN, GRU-based sequence model
- **Robustness Testing**: Clean vs. noisy sensor data evaluation

## RUL Classification Thresholds

| Class | Threshold | Interpretation | Action |
|-------|-----------|-----------------|--------|
| **Healthy** | RUL > 125 cycles | Normal operation | Continue operations |
| **Warning** | 25 < RUL ≤ 125 cycles | Planned maintenance | Schedule maintenance soon |
| **Critical** | RUL ≤ 25 cycles | Urgent action required | Immediate intervention |

## Quick Start

```bash
# Clone and setup
git clone https://github.com/Qurat-lab/nasa-cmapss-rul-prediction.git
cd nasa-cmapss-rul-prediction
pip install -r requirements.txt

# Download dataset
cd data
python download_dataset.py
cd ..

# Run complete pipeline
python main.py
```

## Project Structure

```
src/
├── config.py                 # Configuration and thresholds
├── data_loader.py           # Data loading and RUL discretization
├── preprocessor.py          # Preprocessing utilities
├── utils.py                 # Visualization utilities
├── evaluation.py            # Evaluation framework
└── models/
    ├── baseline_models.py   # Logistic Regression, Random Forest, SVM
    ├── neural_networks.py   # MLP, CNN, GRU models
    └── model_utils.py       # Model utilities
```

## Model Architectures

### Baseline Models
- **Logistic Regression**: L2 regularization, max_iter=1000
- **Random Forest**: 100 estimators, max_depth=15
- **SVM**: RBF kernel, C=1.0

### Deep Learning Models
- **MLP**: 128→64→32 dense layers with dropout
- **1D-CNN**: 2 conv layers (32, 64 filters) with pooling
- **GRU**: 32 units with attention to sequence patterns

## Evaluation Metrics

- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix, ROC-AUC
- Per-class performance metrics

## Results

Results are saved in `results/` directory:
- `model_performance.csv` - Performance metrics
- `plots/` - Confusion matrices, ROC curves, training histories

## References

1. NASA C-MAPSS Dataset: https://ti.arc.nasa.gov/c-mapss/
2. Saxena & Goebel (2008): "Turbofan Engine Degradation Simulation Data Set"

## License

MIT License
