"""Preprocessing utilities for C-MAPSS data."""

import numpy as np


class CMAPSSPreprocessor:
    """Preprocessor class for NASA C-MAPSS dataset."""
    
    def __init__(self):
        self.constant_sensors = []
        self.correlated_sensors = []
    
    def identify_constant_sensors(self, X, threshold=1e-6):
        """Identify sensors with near-zero variance."""
        variances = np.var(X, axis=0)
        constant_indices = np.where(variances < threshold)[0]
        
        if len(constant_indices) > 0:
            print(f"Identified {len(constant_indices)} constant sensors")
        else:
            print("No constant sensors identified.")
        
        self.constant_sensors = constant_indices
        return constant_indices
    
    def get_sensor_statistics(self, X):
        """Calculate statistics for each sensor."""
        return {
            'mean': np.mean(X, axis=0),
            'std': np.std(X, axis=0),
            'min': np.min(X, axis=0),
            'max': np.max(X, axis=0),
        }
    
    def print_sensor_analysis(self, X):
        """Print detailed sensor analysis."""
        stats = self.get_sensor_statistics(X)
        print("\nSensor Statistics:")
        print(f"{'Sensor':<10} {'Mean':<12} {'Std':<12} {'Min':<12} {'Max':<12}")
        print("-" * 58)
        for i in range(X.shape[1]):
            print(f"Sensor {i:<2} {stats['mean'][i]:<12.4f} {stats['std'][i]:<12.4f} {stats['min'][i]:<12.4f} {stats['max'][i]:<12.4f}")
