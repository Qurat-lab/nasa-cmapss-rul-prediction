"""Configuration and constants for the C-MAPSS RUL prediction project."""

import os

# RUL Classification Thresholds (maintenance policy)
RUL_THRESHOLDS = {
    'healthy': 125,      # RUL > 125 cycles: Normal operation
    'warning': 25,       # 25 < RUL <= 125: Planned maintenance
    'critical': 0        # RUL <= 25: Urgent action required
}

RUL_LABELS = {
    0: 'Healthy',
    1: 'Warning',
    2: 'Critical'
}

RUL_LABELS_REVERSE = {
    'Healthy': 0,
    'Warning': 1,
    'Critical': 2
}

# Column names
SETTING_COLUMNS = ['setting1', 'setting2', 'setting3']
SENSOR_COLUMNS = [
    'sensor1', 'sensor2', 'sensor3', 'sensor4', 'sensor5',
    'sensor6', 'sensor7', 'sensor8', 'sensor9', 'sensor10',
    'sensor11', 'sensor12', 'sensor13', 'sensor14', 'sensor15',
    'sensor16', 'sensor17', 'sensor18', 'sensor19', 'sensor20',
    'sensor21', 'sensor22', 'sensor23', 'sensor24'
]

# Model hyperparameters
MODEL_CONFIG = {
    'logistic_regression': {
        'max_iter': 1000,
        'penalty': 'l2',
        'solver': 'lbfgs',
        'random_state': 42,
    },
    'random_forest': {
        'n_estimators': 100,
        'max_depth': 15,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'random_state': 42,
        'n_jobs': -1,
    },
    'svm': {
        'kernel': 'rbf',
        'C': 1.0,
        'gamma': 'scale',
        'random_state': 42,
    },
    'mlp': {
        'batch_size': 32,
        'epochs': 100,
        'validation_split': 0.2,
        'verbose': 1,
    },
    'cnn': {
        'batch_size': 32,
        'epochs': 100,
        'validation_split': 0.2,
        'verbose': 1,
    },
    'gru': {
        'batch_size': 16,
        'epochs': 100,
        'validation_split': 0.2,
        'verbose': 1,
        'sequence_length': 10,
    },
}

# Paths
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'results')
MODELS_DIR = os.path.join(RESULTS_DIR, 'models')
PLOTS_DIR = os.path.join(RESULTS_DIR, 'plots')

for directory in [DATA_DIR, RESULTS_DIR, MODELS_DIR, PLOTS_DIR]:
    os.makedirs(directory, exist_ok=True)
