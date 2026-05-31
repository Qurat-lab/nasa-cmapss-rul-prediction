"""Baseline machine learning models for C-MAPSS RUL prediction."""

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from src.config import MODEL_CONFIG
from src.models.model_utils import calculate_metrics


class BaselineModelTrainer:
    """Trainer for baseline machine learning models."""
    
    def __init__(self):
        self.models = {}
        self.results = {}
    
    def train_logistic_regression(self, X_train, y_train):
        """Train Logistic Regression model."""
        print("\nTraining Logistic Regression...")
        config = MODEL_CONFIG['logistic_regression']
        model = LogisticRegression(**config)
        model.fit(X_train, y_train)
        self.models['logistic_regression'] = model
        print("✓ Logistic Regression trained")
        return model
    
    def train_random_forest(self, X_train, y_train):
        """Train Random Forest model."""
        print("\nTraining Random Forest...")
        config = MODEL_CONFIG['random_forest']
        model = RandomForestClassifier(**config)
        model.fit(X_train, y_train)
        self.models['random_forest'] = model
        print("✓ Random Forest trained")
        return model
    
    def train_svm(self, X_train, y_train):
        """Train Support Vector Machine model."""
        print("\nTraining Support Vector Machine...")
        config = MODEL_CONFIG['svm'].copy()
        config['probability'] = True
        model = SVC(**config)
        model.fit(X_train, y_train)
        self.models['svm'] = model
        print("✓ SVM trained")
        return model
    
    def train_all_baseline_models(self, X_train, y_train):
        """Train all baseline models."""
        self.train_logistic_regression(X_train, y_train)
        self.train_random_forest(X_train, y_train)
        self.train_svm(X_train, y_train)
    
    def evaluate_on_data(self, X_test, y_test, condition='clean'):
        """Evaluate all trained models on test data."""
        results = {}
        for model_name, model in self.models.items():
            print(f"\nEvaluating {model_name} on {condition} data...")
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)
            metrics = calculate_metrics(y_test, y_pred, y_pred_proba)
            results[model_name] = {'y_pred': y_pred, 'y_pred_proba': y_pred_proba, 'metrics': metrics}
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
        self.results[condition] = results
        return results
