"""Utility functions for the C-MAPSS RUL prediction project."""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from src.config import RUL_LABELS, PLOTS_DIR
import os


def apply_noise_to_data(X, noise_std=0.05, random_state=42):
    """Add Gaussian noise to sensor data for robustness testing."""
    np.random.seed(random_state)
    noise = np.random.normal(0, noise_std, X.shape)
    return X + noise


def plot_confusion_matrix(y_true, y_pred, model_name, condition='clean', ax=None):
    """Plot confusion matrix for a model."""
    cm = confusion_matrix(y_true, y_pred)
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=list(RUL_LABELS.values()),
                yticklabels=list(RUL_LABELS.values()))
    ax.set_title(f'{model_name} - {condition.capitalize()} Data')
    ax.set_ylabel('True Label')
    ax.set_xlabel('Predicted Label')
    return cm


def print_classification_report(y_true, y_pred, model_name, condition='clean'):
    """Print detailed classification report."""
    print(f"\n{'='*60}")
    print(f"Classification Report: {model_name} ({condition.capitalize()} Data)")
    print(f"{'='*60}")
    print(classification_report(y_true, y_pred, target_names=list(RUL_LABELS.values())))


def plot_training_history(history, model_name, save=True):
    """Plot training and validation curves for neural networks."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history.history['loss'], label='Training Loss')
    axes[0].plot(history.history['val_loss'], label='Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title(f'{model_name} - Training Loss')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(history.history['accuracy'], label='Training Accuracy')
    axes[1].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title(f'{model_name} - Training Accuracy')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    if save:
        filepath = os.path.join(PLOTS_DIR, f'{model_name.lower()}_training_history.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"Saved: {filepath}")
    return fig, axes
