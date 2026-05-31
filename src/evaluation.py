"""Evaluation and comparison utilities."""

import pandas as pd
import matplotlib.pyplot as plt
from src.config import PLOTS_DIR, RESULTS_DIR
from src.utils import plot_confusion_matrix, print_classification_report, plot_training_history
import os


class CMAPSSEvaluator:
    """Comprehensive evaluation class for C-MAPSS models."""
    
    def __init__(self):
        self.baseline_results = {}
        self.neural_results = {}
    
    def evaluate_all_models(self, baseline_trainer, neural_trainer, X_test, y_test):
        """Evaluate all models on both clean and noisy data."""
        from src.utils import apply_noise_to_data
        print("\n" + "="*60)
        print("EVALUATING ON CLEAN DATA")
        print("="*60)
        baseline_clean = baseline_trainer.evaluate_on_data(X_test, y_test, condition='clean')
        neural_clean = neural_trainer.evaluate_on_data(X_test, y_test, condition='clean')
        print("\n" + "="*60)
        print("EVALUATING ON NOISY DATA")
        print("="*60)
        X_test_noisy = apply_noise_to_data(X_test, noise_std=0.05)
        baseline_noisy = baseline_trainer.evaluate_on_data(X_test_noisy, y_test, condition='noisy')
        neural_noisy = neural_trainer.evaluate_on_data(X_test_noisy, y_test, condition='noisy')
        self.baseline_results = {'clean': baseline_clean, 'noisy': baseline_noisy}
        self.neural_results = {'clean': neural_clean, 'noisy': neural_noisy}
    
    def generate_reports(self, baseline_trainer, neural_trainer, X_test, y_test):
        """Generate detailed classification reports."""
        print("\n" + "="*60)
        print("CLASSIFICATION REPORTS - CLEAN DATA")
        print("="*60)
        for model_name, results in self.baseline_results['clean'].items():
            print_classification_report(y_test, results['y_pred'], model_name, 'clean')
        for model_name, results in self.neural_results['clean'].items():
            print_classification_report(y_test, results['y_pred'], model_name, 'clean')
        print("\n" + "="*60)
        print("CLASSIFICATION REPORTS - NOISY DATA")
        print("="*60)
        for model_name, results in self.baseline_results['noisy'].items():
            print_classification_report(y_test, results['y_pred'], model_name, 'noisy')
        for model_name, results in self.neural_results['noisy'].items():
            print_classification_report(y_test, results['y_pred'], model_name, 'noisy')
    
    def plot_all_results(self, neural_trainer, X_test, y_test):
        """Plot training histories."""
        print("\nPlotting training histories...")
        for model_name, history in neural_trainer.histories.items():
            plot_training_history(history, model_name)
    
    def save_results_to_csv(self):
        """Save evaluation results to CSV files."""
        print("\nSaving results to CSV...")
        results_list = []
        for condition in ['clean', 'noisy']:
            for model_name, results in self.baseline_results[condition].items():
                metrics = results['metrics']
                results_list.append({
                    'Model': model_name,
                    'Condition': condition,
                    'Type': 'Baseline',
                    'Accuracy': metrics['accuracy'],
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'F1-Score': metrics['f1'],
                })
            for model_name, results in self.neural_results[condition].items():
                metrics = results['metrics']
                results_list.append({
                    'Model': model_name,
                    'Condition': condition,
                    'Type': 'Neural',
                    'Accuracy': metrics['accuracy'],
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'F1-Score': metrics['f1'],
                })
        df_results = pd.DataFrame(results_list)
        filepath = os.path.join(RESULTS_DIR, 'model_performance.csv')
        df_results.to_csv(filepath, index=False)
        print(f"Saved: {filepath}")
        print("\n" + "="*80)
        print("PERFORMANCE SUMMARY")
        print("="*80)
        print(df_results.to_string(index=False))
        return df_results
