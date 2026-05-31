"""Main script to run the complete C-MAPSS RUL prediction pipeline."""

import os
import sys
from pathlib import Path
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent))

from src.data_loader import load_and_prepare_data
from src.preprocessor import CMAPSSPreprocessor
from src.models.baseline_models import BaselineModelTrainer
from src.models.neural_networks import NeuralNetworkModels
from src.models.model_utils import set_seed
from src.evaluation import CMAPSSEvaluator
from src.config import DATA_DIR, RESULTS_DIR


def main():
    """Main pipeline execution."""
    print("\n" + "="*80)
    print("NASA C-MAPSS RUL PREDICTION - COMPLETE PIPELINE")
    print("="*80)
    
    set_seed(42)
    
    dataset_name = 'FD001'
    train_file = os.path.join(DATA_DIR, f'train_{dataset_name}.txt')
    test_file = os.path.join(DATA_DIR, f'test_{dataset_name}.txt')
    rul_file = os.path.join(DATA_DIR, f'RUL_{dataset_name}.txt')
    
    if not os.path.exists(train_file):
        print(f"\n⚠ Training file not found: {train_file}")
        print("Please download the dataset first:")
        print("  cd data && python download_dataset.py")
        return
    
    # STEP 1: LOAD AND PREPARE DATA
    print("\n" + "-"*80)
    print("STEP 1: LOADING AND PREPARING DATA")
    print("-"*80)
    
    X_train, y_train, X_test, y_test, scaler = load_and_prepare_data(
        train_file, test_file, rul_file
    )
    
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42
    )
    
    print(f"\nData shapes:")
    print(f"  Training: {X_train_split.shape}")
    print(f"  Validation: {X_val.shape}")
    print(f"  Test: {X_test.shape}")
    
    # STEP 2: DATA PREPROCESSING ANALYSIS
    print("\n" + "-"*80)
    print("STEP 2: DATA PREPROCESSING ANALYSIS")
    print("-"*80)
    
    preprocessor = CMAPSSPreprocessor()
    preprocessor.identify_constant_sensors(X_train_split)
    preprocessor.print_sensor_analysis(X_train_split)
    
    # STEP 3: TRAIN BASELINE MODELS
    print("\n" + "-"*80)
    print("STEP 3: TRAINING BASELINE MODELS")
    print("-"*80)
    
    baseline_trainer = BaselineModelTrainer()
    baseline_trainer.train_all_baseline_models(X_train_split, y_train_split)
    
    # STEP 4: TRAIN NEURAL NETWORKS
    print("\n" + "-"*80)
    print("STEP 4: TRAINING NEURAL NETWORKS")
    print("-"*80)
    
    neural_trainer = NeuralNetworkModels()
    neural_trainer.train_mlp(X_train_split, y_train_split, X_val, y_val)
    neural_trainer.train_cnn(X_train_split, y_train_split, X_val, y_val)
    neural_trainer.train_gru(X_train_split, y_train_split, X_val, y_val, sequence_length=10)
    
    # STEP 5: COMPREHENSIVE EVALUATION
    print("\n" + "-"*80)
    print("STEP 5: COMPREHENSIVE EVALUATION")
    print("-"*80)
    
    evaluator = CMAPSSEvaluator()
    evaluator.evaluate_all_models(baseline_trainer, neural_trainer, X_test, y_test)
    
    # STEP 6: GENERATE REPORTS
    print("\n" + "-"*80)
    print("STEP 6: DETAILED CLASSIFICATION REPORTS")
    print("-"*80)
    
    evaluator.generate_reports(baseline_trainer, neural_trainer, X_test, y_test)
    
    # STEP 7: VISUALIZATION
    print("\n" + "-"*80)
    print("STEP 7: VISUALIZATION")
    print("-"*80)
    
    evaluator.plot_all_results(neural_trainer, X_test, y_test)
    
    # STEP 8: SAVE RESULTS
    print("\n" + "-"*80)
    print("STEP 8: SAVING RESULTS")
    print("-"*80)
    
    results_df = evaluator.save_results_to_csv()
    
    print("\n" + "="*80)
    print("PIPELINE EXECUTION COMPLETE!")
    print("="*80)
    print(f"\nResults saved to: {RESULTS_DIR}")
    print(f"Key files:")
    print(f"  - {os.path.join(RESULTS_DIR, 'model_performance.csv')}")
    print(f"  - {os.path.join(RESULTS_DIR, 'plots/')}")
    

if __name__ == '__main__':
    main()
