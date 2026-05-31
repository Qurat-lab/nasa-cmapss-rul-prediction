"""Utility functions for model training and evaluation."""

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def calculate_metrics(y_true, y_pred, y_pred_proba=None):
    """Calculate comprehensive evaluation metrics."""
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }


def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    tf.random.set_seed(seed)
    import random
    random.seed(seed)


def get_class_weights(y_train):
    """Calculate class weights for imbalanced datasets."""
    unique, counts = np.unique(y_train, return_counts=True)
    weights = {}
    total = len(y_train)
    for label, count in zip(unique, counts):
        weights[label] = total / (len(unique) * count)
    return weights
