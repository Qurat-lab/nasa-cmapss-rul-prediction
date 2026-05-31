"""Unit tests for the C-MAPSS RUL prediction pipeline."""

import pytest
import numpy as np
from src.data_loader import discretize_rul_to_labels
from src.models.model_utils import set_seed, get_class_weights
from src.utils import apply_noise_to_data


class TestDataLoading:
    def test_rul_discretization(self):
        """Test RUL to label discretization."""
        rul_values = np.array([200, 125, 124, 26, 25, 1, 0])
        labels = discretize_rul_to_labels(rul_values)
        expected = np.array([0, 0, 1, 1, 2, 2, 2])
        assert np.array_equal(labels, expected)
    
    def test_class_weights(self):
        """Test class weight calculation."""
        y_train = np.array([0, 0, 0, 1, 1, 2])
        weights = get_class_weights(y_train)
        assert len(weights) == 3
        assert weights[2] > weights[0]


class TestPreprocessing:
    def test_noise_addition(self):
        """Test Gaussian noise addition."""
        X = np.ones((100, 10))
        X_noisy = apply_noise_to_data(X, noise_std=0.1, random_state=42)
        assert X.shape == X_noisy.shape
        assert not np.allclose(X, X_noisy)


class TestModels:
    def test_set_seed(self):
        """Test random seed setting."""
        set_seed(42)
        a1 = np.random.randn(10)
        set_seed(42)
        a2 = np.random.randn(10)
        assert np.allclose(a1, a2)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
