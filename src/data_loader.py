"""Data loading and preparation for NASA C-MAPSS dataset."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from src.config import SETTING_COLUMNS, SENSOR_COLUMNS, RUL_THRESHOLDS, RUL_LABELS_REVERSE
import os


def load_nasa_cmapss_data(train_file, test_file, rul_file=None):
    """Load NASA C-MAPSS dataset from text files."""
    column_names = ['unit_number', 'cycle'] + SETTING_COLUMNS + SENSOR_COLUMNS
    
    print(f"Loading training data from {train_file}...")
    train_df = pd.read_csv(train_file, sep=r'\s+', names=column_names)
    
    print(f"Loading test data from {test_file}...")
    test_df = pd.read_csv(test_file, sep=r'\s+', names=column_names)
    
    rul_test = None
    if rul_file and os.path.exists(rul_file):
        print(f"Loading test RUL values from {rul_file}...")
        rul_test = pd.read_csv(rul_file, names=['RUL']).values.flatten()
    
    print(f"Training data shape: {train_df.shape}")
    print(f"Test data shape: {test_df.shape}")
    
    return train_df, test_df, rul_test


def add_rul_column_to_data(df):
    """Calculate RUL for each engine unit in the dataframe."""
    df = df.copy()
    max_cycles = df.groupby('unit_number')['cycle'].max()
    df['RUL'] = df.apply(lambda row: max_cycles[row['unit_number']] - row['cycle'], axis=1)
    return df


def discretize_rul_to_labels(rul_values):
    """Convert continuous RUL values to discrete health labels.
    
    Classification Rules:
    - Healthy: RUL > 125 cycles (normal operation)
    - Warning: 25 < RUL <= 125 cycles (planned maintenance)
    - Critical: RUL <= 25 cycles (urgent action required)
    """
    labels = np.zeros(len(rul_values), dtype=int)
    labels[rul_values <= RUL_THRESHOLDS['warning']] = RUL_LABELS_REVERSE['Critical']
    warning_mask = (rul_values > RUL_THRESHOLDS['warning']) & (rul_values <= RUL_THRESHOLDS['healthy'])
    labels[warning_mask] = RUL_LABELS_REVERSE['Warning']
    labels[rul_values > RUL_THRESHOLDS['healthy']] = RUL_LABELS_REVERSE['Healthy']
    return labels


def prepare_features_and_labels(train_df, test_df):
    """Extract features and labels from dataframes."""
    feature_columns = SETTING_COLUMNS + SENSOR_COLUMNS
    
    X_train = train_df[feature_columns].values
    X_test = test_df[feature_columns].values
    
    y_train = discretize_rul_to_labels(train_df['RUL'].values)
    y_test = discretize_rul_to_labels(test_df['RUL'].values)
    
    print(f"\nFeature matrix shape: {X_train.shape}")
    print(f"Label distribution in training set:")
    unique, counts = np.unique(y_train, return_counts=True)
    for label_idx, count in zip(unique, counts):
        label_name = [k for k, v in RUL_LABELS_REVERSE.items() if v == label_idx][0]
        print(f"  Class {label_idx} ({label_name}): {count} samples ({100*count/len(y_train):.1f}%)")
    
    return X_train, y_train, X_test, y_test


def normalize_features(X_train, X_test):
    """Normalize features using training set statistics."""
    print("\nNormalizing features using training set statistics...")
    scaler = StandardScaler()
    X_train_normalized = scaler.fit_transform(X_train)
    X_test_normalized = scaler.transform(X_test)
    print(f"Mean: {X_train_normalized.mean():.6f}, Std: {X_train_normalized.std():.6f}")
    return X_train_normalized, X_test_normalized, scaler


def load_and_prepare_data(train_file, test_file, rul_file=None):
    """Complete pipeline to load and prepare C-MAPSS data."""
    train_df, test_df, _ = load_nasa_cmapss_data(train_file, test_file, rul_file)
    train_df = add_rul_column_to_data(train_df)
    test_df = add_rul_column_to_data(test_df)
    X_train, y_train, X_test, y_test = prepare_features_and_labels(train_df, test_df)
    X_train, X_test, scaler = normalize_features(X_train, X_test)
    return X_train, y_train, X_test, y_test, scaler


def create_sequences(X, y, sequence_length=10):
    """Create sequences for time-series models (e.g., GRU)."""
    X_seq, y_seq = [], []
    for i in range(len(X) - sequence_length):
        X_seq.append(X[i:i+sequence_length])
        y_seq.append(y[i+sequence_length])
    return np.array(X_seq), np.array(y_seq)
