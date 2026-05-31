"""Deep learning models for C-MAPSS RUL prediction."""

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers, models
from src.config import MODEL_CONFIG
from src.models.model_utils import calculate_metrics, get_class_weights


class NeuralNetworkModels:
    """Deep learning models for C-MAPSS RUL prediction."""
    
    def __init__(self):
        self.models = {}
        self.histories = {}
        self.results = {}
    
    def build_mlp(self, input_shape, n_classes=3):
        """Build Multi-Layer Perceptron (MLP) model."""
        model = models.Sequential([
            layers.Input(shape=(input_shape,)),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(n_classes, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return model
    
    def build_cnn(self, input_shape, n_classes=3):
        """Build 1D-Convolutional Neural Network (CNN) model."""
        model = models.Sequential([
            layers.Input(shape=(input_shape, 1)),
            layers.Conv1D(32, kernel_size=3, activation='relu', padding='same'),
            layers.MaxPooling1D(pool_size=2),
            layers.Conv1D(64, kernel_size=3, activation='relu', padding='same'),
            layers.MaxPooling1D(pool_size=2),
            layers.Flatten(),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(n_classes, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return model
    
    def build_gru(self, input_shape, sequence_length=10, n_classes=3):
        """Build GRU-based sequence model."""
        model = models.Sequential([
            layers.Input(shape=(sequence_length, input_shape)),
            layers.GRU(32, return_sequences=False),
            layers.Dense(16, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(n_classes, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        return model
    
    def train_mlp(self, X_train, y_train, X_val=None, y_val=None):
        """Train MLP model."""
        print("\nTraining Multi-Layer Perceptron (MLP)...")
        model = self.build_mlp(X_train.shape[1])
        config = MODEL_CONFIG['mlp']
        class_weights = get_class_weights(y_train)
        history = model.fit(X_train, y_train, validation_data=(X_val, y_val) if X_val is not None else None,
                          class_weight=class_weights, epochs=config['epochs'], batch_size=config['batch_size'],
                          verbose=config['verbose'], callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)])
        self.models['mlp'] = model
        self.histories['mlp'] = history
        print("✓ MLP trained")
    
    def train_cnn(self, X_train, y_train, X_val=None, y_val=None):
        """Train CNN model."""
        print("\nTraining 1D-CNN...")
        model = self.build_cnn(X_train.shape[1])
        config = MODEL_CONFIG['cnn']
        X_train_cnn = np.expand_dims(X_train, axis=-1)
        X_val_cnn = np.expand_dims(X_val, axis=-1) if X_val is not None else None
        class_weights = get_class_weights(y_train)
        history = model.fit(X_train_cnn, y_train, validation_data=(X_val_cnn, y_val) if X_val is not None else None,
                          class_weight=class_weights, epochs=config['epochs'], batch_size=config['batch_size'],
                          verbose=config['verbose'], callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)])
        self.models['cnn'] = model
        self.histories['cnn'] = history
        print("✓ CNN trained")
    
    def train_gru(self, X_train, y_train, X_val=None, y_val=None, sequence_length=10):
        """Train GRU model."""
        print("\nTraining GRU model...")
        from src.data_loader import create_sequences
        X_train_seq, y_train_seq = create_sequences(X_train, y_train, sequence_length)
        if len(X_train_seq) == 0:
            print("⚠ Not enough samples. Skipping GRU.")
            return
        X_val_seq, y_val_seq = None, None
        if X_val is not None:
            X_val_seq, y_val_seq = create_sequences(X_val, y_val, sequence_length)
        model = self.build_gru(X_train_seq.shape[2], sequence_length)
        config = MODEL_CONFIG['gru']
        class_weights = get_class_weights(y_train_seq)
        history = model.fit(X_train_seq, y_train_seq, validation_data=(X_val_seq, y_val_seq) if X_val_seq is not None else None,
                          class_weight=class_weights, epochs=config['epochs'], batch_size=config['batch_size'],
                          verbose=config['verbose'], callbacks=[keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)])
        self.models['gru'] = model
        self.histories['gru'] = history
        print("✓ GRU trained")
    
    def evaluate_on_data(self, X_test, y_test, condition='clean', sequence_length=10):
        """Evaluate all trained models on test data."""
        results = {}
        for model_name, model in self.models.items():
            print(f"\nEvaluating {model_name} on {condition} data...")
            if model_name == 'cnn':
                X_test_model = np.expand_dims(X_test, axis=-1)
                y_test_eval = y_test
            elif model_name == 'gru':
                from src.data_loader import create_sequences
                X_test_model, y_test_eval = create_sequences(X_test, y_test, sequence_length)
            else:
                X_test_model = X_test
                y_test_eval = y_test
            y_pred_proba = model.predict(X_test_model, verbose=0)
            y_pred = np.argmax(y_pred_proba, axis=1)
            metrics = calculate_metrics(y_test_eval, y_pred, y_pred_proba)
            results[model_name] = {'y_pred': y_pred, 'y_pred_proba': y_pred_proba, 'metrics': metrics}
            print(f"  Accuracy: {metrics['accuracy']:.4f}")
        self.results[condition] = results
        return results
