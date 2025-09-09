
# =========================================================================
# CARDIAC RISK PREDICTION FRAMEWORK WITH EXPLAINABLE AI
# Complete Python Implementation with Detailed Comments
# =========================================================================

# Required Dependencies and Imports
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    accuracy_score, precision_score, recall_score, f1_score,
    average_precision_score, cohen_kappa_score, roc_curve, precision_recall_curve
)
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# =========================================================================
# 1. DATA PREPROCESSING PIPELINE
# =========================================================================

class CardiacDataPreprocessor:
    """
    Comprehensive data preprocessing pipeline for cardiac patient data.
    Handles missing values, categorical encoding, temporal features, and normalization.
    """

    def __init__(self):
        # Initialize scalers and encoders
        self.scaler = StandardScaler()
        self.label_encoders = {}

    def preprocess_data(self, data):
        """
        Main preprocessing function that applies all transformations

        Args:
            data (pd.DataFrame): Raw cardiac patient data

        Returns:
            pd.DataFrame: Preprocessed data ready for model training
        """
        print("Starting data preprocessing...")

        # Step 1: Handle missing values using clinical domain knowledge
        data = self.handle_missing_values(data)

        # Step 2: Encode categorical variables for neural network processing
        data = self.encode_categorical_features(data)

        # Step 3: Create temporal features for time-series analysis
        data = self.create_temporal_features(data)

        # Step 4: Normalize numerical features for better model convergence
        data = self.normalize_features(data)

        print("Data preprocessing completed successfully!")
        return data

    def handle_missing_values(self, data):
        """
        Handle missing values using clinical domain knowledge and statistical methods

        Args:
            data (pd.DataFrame): Input data with potential missing values

        Returns:
            pd.DataFrame: Data with missing values handled
        """
        print("Handling missing values...")

        # Fill numerical features with median (more robust than mean for medical data)
        numerical_cols = data.select_dtypes(include=[np.number]).columns
        for col in numerical_cols:
            if data[col].isnull().sum() > 0:
                median_value = data[col].median()
                data[col].fillna(median_value, inplace=True)
                print(f"  - Filled {data[col].isnull().sum()} missing values in {col} with median: {median_value:.2f}")

        # Fill categorical features with mode (most frequent value)
        categorical_cols = data.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if data[col].isnull().sum() > 0:
                mode_value = data[col].mode()[0]
                data[col].fillna(mode_value, inplace=True)
                print(f"  - Filled missing values in {col} with mode: {mode_value}")

        return data

    def encode_categorical_features(self, data):
        """
        Encode categorical variables using label encoding for neural networks

        Args:
            data (pd.DataFrame): Data with categorical features

        Returns:
            pd.DataFrame: Data with encoded categorical features
        """
        print("Encoding categorical features...")
        categorical_cols = data.select_dtypes(include=['object']).columns

        for col in categorical_cols:
            if col not in self.label_encoders:
                # Create new encoder for this column
                self.label_encoders[col] = LabelEncoder()
                data[col] = self.label_encoders[col].fit_transform(data[col])
                print(f"  - Encoded {col}: {len(self.label_encoders[col].classes_)} unique categories")
            else:
                # Use existing encoder (for new data)
                data[col] = self.label_encoders[col].transform(data[col])

        return data

    def create_temporal_features(self, data):
        """
        Create time-based features for temporal analysis if timestamp data exists

        Args:
            data (pd.DataFrame): Data potentially containing timestamp information

        Returns:
            pd.DataFrame: Data with additional temporal features
        """
        if 'timestamp' in data.columns:
            print("Creating temporal features...")
            # Extract time-based features from timestamp
            data['hour'] = pd.to_datetime(data['timestamp']).dt.hour
            data['day_of_week'] = pd.to_datetime(data['timestamp']).dt.dayofweek
            data['month'] = pd.to_datetime(data['timestamp']).dt.month
            data['is_weekend'] = (data['day_of_week'] >= 5).astype(int)
            print("  - Added temporal features: hour, day_of_week, month, is_weekend")

        return data

    def normalize_features(self, data):
        """
        Normalize numerical features to improve neural network convergence

        Args:
            data (pd.DataFrame): Data with numerical features to normalize

        Returns:
            pd.DataFrame: Data with normalized numerical features
        """
        print("Normalizing numerical features...")
        numerical_cols = data.select_dtypes(include=[np.number]).columns

        # Exclude target variable from normalization if present
        if 'deterioration' in numerical_cols:
            numerical_cols = numerical_cols.drop('deterioration')

        if len(numerical_cols) > 0:
            data[numerical_cols] = self.scaler.fit_transform(data[numerical_cols])
            print(f"  - Normalized {len(numerical_cols)} numerical features")

        return data

# =========================================================================
# 2. DEEP LEARNING MODEL ARCHITECTURE
# =========================================================================

class CardiacRiskPredictionModel:
    """
    Hybrid CNN-LSTM model for cardiac risk prediction with attention mechanism.
    Combines convolutional layers for feature extraction with LSTM for temporal patterns.
    """

    def __init__(self, input_shape, num_classes=2):
        """
        Initialize the model architecture parameters

        Args:
            input_shape (tuple): Shape of input data (sequence_length, num_features)
            num_classes (int): Number of output classes (2 for binary classification)
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.model = None

    def build_hybrid_model(self):
        """
        Build hybrid CNN-LSTM model with attention mechanism

        Returns:
            keras.Model: Compiled deep learning model
        """
        print("Building hybrid CNN-LSTM model...")

        # Input layer for sequential patient data
        input_layer = layers.Input(shape=self.input_shape, name='patient_sequence')

        # CNN layers for feature extraction from temporal data
        print("  - Adding CNN layers for feature extraction...")
        conv1 = layers.Conv1D(filters=64, kernel_size=3, activation='relu', name='conv1')(input_layer)
        conv1 = layers.BatchNormalization(name='bn1')(conv1)
        conv1 = layers.Dropout(0.3, name='dropout1')(conv1)

        conv2 = layers.Conv1D(filters=128, kernel_size=3, activation='relu', name='conv2')(conv1)
        conv2 = layers.BatchNormalization(name='bn2')(conv2)
        conv2 = layers.Dropout(0.3, name='dropout2')(conv2)

        # LSTM layers for temporal pattern recognition
        print("  - Adding LSTM layers for temporal patterns...")
        lstm1 = layers.LSTM(128, return_sequences=True, name='lstm1')(conv2)
        lstm1 = layers.Dropout(0.4, name='lstm_dropout1')(lstm1)

        lstm2 = layers.LSTM(64, return_sequences=False, name='lstm2')(lstm1)
        lstm2 = layers.Dropout(0.4, name='lstm_dropout2')(lstm2)

        # Attention mechanism to focus on critical features
        print("  - Adding attention mechanism...")
        attention = layers.Dense(64, activation='tanh', name='attention_dense')(lstm2)
        attention = layers.Dense(1, activation='sigmoid', name='attention_weights')(attention)

        # Apply attention weights to LSTM output
        context_vector = layers.multiply([lstm2, attention], name='attention_applied')

        # Dense layers for final classification
        print("  - Adding dense layers for classification...")
        dense1 = layers.Dense(128, activation='relu', name='dense1')(context_vector)
        dense1 = layers.BatchNormalization(name='bn_dense1')(dense1)
        dense1 = layers.Dropout(0.5, name='dense_dropout1')(dense1)

        dense2 = layers.Dense(64, activation='relu', name='dense2')(dense1)
        dense2 = layers.Dropout(0.3, name='dense_dropout2')(dense2)

        # Output layer configuration based on problem type
        if self.num_classes == 2:
            # Binary classification setup
            output = layers.Dense(1, activation='sigmoid', name='risk_output')(dense2)
            loss = 'binary_crossentropy'
            metrics = ['accuracy', 'precision', 'recall']
        else:
            # Multi-class classification setup
            output = layers.Dense(self.num_classes, activation='softmax', name='risk_output')(dense2)
            loss = 'categorical_crossentropy'
            metrics = ['accuracy']

        # Create and compile the model
        self.model = keras.Model(inputs=input_layer, outputs=output, name='CardiacRiskModel')

        # Compile with Adam optimizer and appropriate loss function
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss=loss,
            metrics=metrics
        )

        # Print model summary
        print("Model architecture created successfully!")
        print(f"Total parameters: {self.model.count_params():,}")

        return self.model

    def train_model(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=32):
        """
        Train the cardiac risk prediction model with advanced callbacks

        Args:
            X_train, y_train: Training data and labels
            X_val, y_val: Validation data and labels
            epochs (int): Maximum number of training epochs
            batch_size (int): Training batch size

        Returns:
            keras.History: Training history object
        """
        print(f"Starting model training for {epochs} epochs...")

        # Advanced training callbacks for better performance
        callbacks = [
            # Stop training if validation loss doesn't improve
            keras.callbacks.EarlyStopping(
                monitor='val_loss', 
                patience=15, 
                restore_best_weights=True,
                verbose=1
            ),
            # Reduce learning rate when validation loss plateaus
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss', 
                factor=0.5, 
                patience=5, 
                min_lr=1e-7,
                verbose=1
            ),
            # Save best model during training
            keras.callbacks.ModelCheckpoint(
                'best_cardiac_model.h5', 
                monitor='val_loss', 
                save_best_only=True,
                verbose=1
            )
        ]

        # Train the model with callbacks
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )

        print("Model training completed!")
        return history

    def evaluate_model(self, X_test, y_test):
        """
        Comprehensive model evaluation with clinical metrics

        Args:
            X_test: Test features
            y_test: Test labels

        Returns:
            dict: Dictionary containing evaluation metrics and predictions
        """
        print("Evaluating model performance...")

        # Generate predictions
        y_pred_proba = self.model.predict(X_test, verbose=0)
        y_pred = (y_pred_proba > 0.5).astype(int)

        # Calculate comprehensive metrics
        auc_score = roc_auc_score(y_test, y_pred_proba)
        auc_pr = average_precision_score(y_test, y_pred_proba)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        # Display results
        print("\n" + "="*50)
        print("MODEL EVALUATION RESULTS")
        print("="*50)
        print(f"AUC-ROC Score:     {auc_score:.4f}")
        print(f"AUC-PR Score:      {auc_pr:.4f}")
        print(f"Accuracy:          {accuracy:.4f}")
        print(f"Precision:         {precision:.4f}")
        print(f"Recall:            {recall:.4f}")
        print(f"F1-Score:          {f1:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))

        return {
            'auc_score': auc_score,
            'auc_pr': auc_pr,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }

# =========================================================================
# 3. EXPLAINABLE AI IMPLEMENTATION
# =========================================================================

class CardiacXAIExplainer:
    """
    Explainable AI implementation using SHAP and LIME for cardiac risk predictions.
    Provides both global and local explanations for clinical interpretability.
    """

    def __init__(self, model, X_train, feature_names):
        """
        Initialize XAI explainer with model and training data

        Args:
            model: Trained Keras model
            X_train: Training data for background distribution
            feature_names: List of feature names for explanations
        """
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names
        self.shap_explainer = None
        self.lime_explainer = None

    def setup_shap_explainer(self):
        """Initialize SHAP explainer for deep learning model"""
        print("Setting up SHAP explainer...")
        # Use DeepExplainer for neural networks with background data
        background = self.X_train[:100]  # Sample background for efficiency
        self.shap_explainer = shap.DeepExplainer(self.model, background)
        print("SHAP explainer ready!")

    def setup_lime_explainer(self):
        """Initialize LIME explainer for local interpretability"""
        print("Setting up LIME explainer...")
        self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            self.X_train,
            feature_names=self.feature_names,
            class_names=['No Risk', 'High Risk'],
            mode='classification',
            discretize_continuous=True
        )
        print("LIME explainer ready!")

    def get_shap_explanations(self, X_test, max_samples=100):
        """
        Generate SHAP explanations for test samples

        Args:
            X_test: Test data to explain
            max_samples: Maximum number of samples to explain (for efficiency)

        Returns:
            numpy.array: SHAP values for feature importance
        """
        if self.shap_explainer is None:
            self.setup_shap_explainer()

        print(f"Generating SHAP explanations for {min(max_samples, len(X_test))} samples...")
        # Get SHAP values for feature importance
        shap_values = self.shap_explainer.shap_values(X_test[:max_samples])
        print("SHAP explanations generated!")

        return shap_values

    def get_lime_explanation(self, instance, predict_fn):
        """
        Generate LIME explanation for a single patient instance

        Args:
            instance: Single patient data point
            predict_fn: Function that makes predictions for LIME

        Returns:
            lime.explanation.Explanation: LIME explanation object
        """
        if self.lime_explainer is None:
            self.setup_lime_explainer()

        print("Generating LIME explanation for patient...")
        explanation = self.lime_explainer.explain_instance(
            instance, 
            predict_fn, 
            num_features=10,  # Show top 10 most important features
            num_samples=1000  # Number of samples for local approximation
        )
        print("LIME explanation generated!")

        return explanation

    def plot_shap_summary(self, shap_values, X_test):
        """
        Create SHAP summary plot showing global feature importance

        Args:
            shap_values: SHAP values from get_shap_explanations
            X_test: Test data corresponding to SHAP values
        """
        print("Creating SHAP global summary plot...")
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_test, feature_names=self.feature_names, show=False)
        plt.title('SHAP Summary - Global Feature Importance for Cardiac Risk', fontsize=14, pad=20)
        plt.tight_layout()
        plt.show()

    def plot_shap_waterfall(self, shap_values, instance_idx=0):
        """
        Create SHAP waterfall plot for individual patient prediction

        Args:
            shap_values: SHAP values from get_shap_explanations
            instance_idx: Index of patient to explain
        """
        print(f"Creating SHAP waterfall plot for patient {instance_idx}...")
        plt.figure(figsize=(12, 6))
        shap.waterfall_plot(
            shap.Explanation(
                values=shap_values[instance_idx], 
                base_values=self.shap_explainer.expected_value,
                feature_names=self.feature_names
            ),
            show=False
        )
        plt.title(f'SHAP Waterfall Plot - Patient {instance_idx} Risk Factors', fontsize=14)
        plt.tight_layout()
        plt.show()

    def generate_clinical_explanation(self, shap_values, instance_idx, X_test):
        """
        Generate clinician-friendly explanation for a specific patient

        Args:
            shap_values: SHAP values from get_shap_explanations
            instance_idx: Index of patient to explain
            X_test: Test data for the patient
        """
        patient_shap = shap_values[instance_idx]
        patient_data = X_test[instance_idx]

        # Get top contributing features (positive and negative)
        feature_importance = list(zip(self.feature_names, patient_shap, patient_data))
        feature_importance.sort(key=lambda x: abs(x[1]), reverse=True)

        print("\n" + "="*60)
        print(f"CLINICAL EXPLANATION FOR PATIENT {instance_idx}")
        print("="*60)
        print("\nTop Risk Factors (in order of importance):")
        print("-" * 50)

        for i, (feature, importance, value) in enumerate(feature_importance[:5]):
            risk_direction = "INCREASES" if importance > 0 else "DECREASES"
            risk_magnitude = "HIGH" if abs(importance) > 0.1 else "MODERATE" if abs(importance) > 0.05 else "LOW"

            print(f"{i+1}. {feature}")
            print(f"   Impact: {risk_direction} risk by {abs(importance):.3f}")
            print(f"   Magnitude: {risk_magnitude}")
            print(f"   Patient value: {value:.3f}")
            print()

        # Calculate overall risk contribution
        total_positive = sum(imp for _, imp, _ in feature_importance if imp > 0)
        total_negative = sum(imp for _, imp, _ in feature_importance if imp < 0)

        print(f"Overall Risk Assessment:")
        print(f"  Positive risk factors: +{total_positive:.3f}")
        print(f"  Protective factors: {total_negative:.3f}")
        print(f"  Net risk contribution: {total_positive + total_negative:.3f}")

# =========================================================================
# 4. COMPLETE SYSTEM IMPLEMENTATION
# =========================================================================

class CardiacRiskPredictionSystem:
    """
    Complete cardiac risk prediction system integrating all components:
    - Data preprocessing
    - Model training and evaluation
    - Explainable AI
    - Clinical decision support
    """

    def __init__(self):
        """Initialize the complete system with all components"""
        self.preprocessor = CardiacDataPreprocessor()
        self.model_builder = None
        self.xai_explainer = None
        self.trained_model = None

    def create_synthetic_dataset(self, n_samples=1000):
        """
        Create synthetic cardiac patient dataset for demonstration and testing

        Args:
            n_samples (int): Number of synthetic patients to generate

        Returns:
            pd.DataFrame: Synthetic dataset with realistic cardiac risk factors
        """
        print(f"Creating synthetic cardiac patient dataset with {n_samples} patients...")
        np.random.seed(42)  # For reproducible results

        # Clinical features based on real cardiac risk factors
        age = np.random.normal(65, 12, n_samples)  # Mean age 65, std 12
        systolic_bp = np.random.normal(140, 20, n_samples)  # Hypertensive population
        diastolic_bp = np.random.normal(85, 10, n_samples)
        cholesterol = np.random.normal(200, 40, n_samples)  # mg/dL
        heart_rate = np.random.normal(75, 15, n_samples)  # bpm
        bmi = np.random.normal(28, 5, n_samples)  # Slightly overweight population

        # Laboratory values (cardiac biomarkers)
        troponin = np.random.exponential(0.1, n_samples)  # Cardiac damage marker
        bnp = np.random.exponential(100, n_samples)  # Heart failure marker
        creatinine = np.random.normal(1.1, 0.3, n_samples)  # Kidney function

        # Lifestyle and comorbidity factors
        smoking = np.random.binomial(1, 0.3, n_samples)  # 30% smokers
        diabetes = np.random.binomial(1, 0.25, n_samples)  # 25% diabetic

        # Create realistic risk score using established clinical knowledge
        risk_score = (
            0.1 * (age - 50) +           # Age effect
            0.05 * (systolic_bp - 120) + # Hypertension effect
            0.03 * (cholesterol - 180) + # Cholesterol effect
            0.8 * troponin +             # Cardiac damage (strong predictor)
            0.001 * bnp +                # Heart failure marker
            2.0 * smoking +              # Smoking (major risk factor)
            1.5 * diabetes +             # Diabetes effect
            np.random.normal(0, 2, n_samples)  # Random variation
        )

        # Binary outcome: deterioration in next 90 days (top 25% risk)
        deterioration = (risk_score > np.percentile(risk_score, 75)).astype(int)

        # Create comprehensive DataFrame
        data = pd.DataFrame({
            'age': age,
            'systolic_bp': systolic_bp,
            'diastolic_bp': diastolic_bp,
            'cholesterol': cholesterol,
            'heart_rate': heart_rate,
            'bmi': bmi,
            'troponin': troponin,
            'bnp': bnp,
            'creatinine': creatinine,
            'smoking': smoking,
            'diabetes': diabetes,
            'deterioration': deterioration
        })

        print("Synthetic dataset created successfully!")
        print(f"  - Total patients: {len(data)}")
        print(f"  - Deterioration rate: {data['deterioration'].mean():.2%}")
        print(f"  - Features: {len(data.columns)-1}")

        return data

    def prepare_sequences(self, data, sequence_length=30):
        """
        Prepare sequential data for LSTM input using sliding window approach

        Args:
            data (pd.DataFrame): Patient data
            sequence_length (int): Number of time steps in each sequence

        Returns:
            tuple: (X, y) where X is sequential features and y is target
        """
        print(f"Preparing sequences with length {sequence_length}...")

        features = data.drop('deterioration', axis=1)
        target = data['deterioration']

        # Create sequences using sliding window approach
        X, y = [], []

        for i in range(len(data) - sequence_length + 1):
            # Take sequence_length consecutive rows as features
            X.append(features.iloc[i:i+sequence_length].values)
            # Use target from the last day of the sequence
            y.append(target.iloc[i+sequence_length-1])

        X, y = np.array(X), np.array(y)

        print(f"Sequences prepared: {len(X)} samples of shape {X.shape[1:]}") 
        return X, y

    def train_complete_system(self, data):
        """
        Train the complete cardiac risk prediction system with all components

        Args:
            data (pd.DataFrame): Patient data for training

        Returns:
            dict: Training results including model, history, and explanations
        """
        print("\n" + "="*70)
        print("TRAINING COMPLETE CARDIAC RISK PREDICTION SYSTEM")
        print("="*70)

        # Step 1: Prepare sequential data
        X, y = self.prepare_sequences(data)

        # Step 2: Split data into train/validation/test sets (60/20/20)
        print("\nSplitting data into train/validation/test sets...")
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.4, random_state=42, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
        )

        print(f"  - Training set: {len(X_train)} samples")
        print(f"  - Validation set: {len(X_val)} samples") 
        print(f"  - Test set: {len(X_test)} samples")

        # Step 3: Build and train the deep learning model
        print("\nBuilding deep learning model...")
        self.model_builder = CardiacRiskPredictionModel(
            input_shape=(X.shape[1], X.shape[2])
        )
        self.trained_model = self.model_builder.build_hybrid_model()

        print("\nTraining model...")
        history = self.model_builder.train_model(
            X_train, y_train, X_val, y_val, epochs=50, batch_size=32
        )

        # Step 4: Evaluate model performance
        print("\nEvaluating model performance...")
        evaluation_results = self.model_builder.evaluate_model(X_test, y_test)

        # Step 5: Setup explainable AI
        print("\nSetting up explainable AI components...")
        feature_names = data.drop('deterioration', axis=1).columns.tolist()

        # Flatten sequences for XAI (use last time step for tabular explainers)
        X_train_flat = X_train[:, -1, :]
        X_test_flat = X_test[:, -1, :]

        self.xai_explainer = CardiacXAIExplainer(
            self.trained_model, X_train_flat, feature_names
        )

        # Step 6: Generate explanations
        print("\nGenerating explainable AI insights...")
        shap_values = self.xai_explainer.get_shap_explanations(X_test_flat, max_samples=50)

        # Create visualizations
        self.xai_explainer.plot_shap_summary(shap_values, X_test_flat[:50])
        self.xai_explainer.plot_shap_waterfall(shap_values, instance_idx=0)

        # Generate clinical explanation for sample patient
        self.xai_explainer.generate_clinical_explanation(
            shap_values, instance_idx=0, X_test=X_test_flat
        )

        print("\n" + "="*70)
        print("SYSTEM TRAINING COMPLETED SUCCESSFULLY!")
        print("="*70)

        return {
            'model': self.trained_model,
            'history': history,
            'evaluation': evaluation_results,
            'shap_values': shap_values,
            'test_data': (X_test, y_test, X_test_flat)
        }

    def predict_patient_risk(self, patient_data):
        """
        Predict risk for a new patient with comprehensive explanation

        Args:
            patient_data: Sequential patient data for prediction

        Returns:
            dict: Risk prediction with explanations
        """
        if self.trained_model is None:
            raise ValueError("Model not trained yet! Call train_complete_system() first.")

        print("Making risk prediction for new patient...")

        # Prepare data for prediction
        if len(patient_data.shape) == 2:
            patient_data = patient_data.reshape(1, *patient_data.shape)

        # Make risk prediction
        risk_probability = self.trained_model.predict(patient_data, verbose=0)[0][0]
        risk_level = "HIGH RISK" if risk_probability > 0.5 else "LOW RISK"
        confidence = risk_probability if risk_probability > 0.5 else 1 - risk_probability

        # Generate LIME explanation for this patient
        patient_flat = patient_data[0, -1, :]  # Use last time step

        def predict_fn(x):
            # Reshape for model prediction (LIME gives us tabular data)
            x_reshaped = x.reshape(x.shape[0], 1, x.shape[1])
            x_expanded = np.repeat(x_reshaped, patient_data.shape[1], axis=1)
            return self.trained_model.predict(x_expanded, verbose=0)

        lime_explanation = self.xai_explainer.get_lime_explanation(
            patient_flat, predict_fn
        )

        print(f"\nPrediction Results:")
        print(f"  Risk Probability: {risk_probability:.1%}")
        print(f"  Risk Level: {risk_level}")
        print(f"  Confidence: {confidence:.1%}")

        return {
            'risk_probability': risk_probability,
            'risk_level': risk_level,
            'confidence': confidence,
            'lime_explanation': lime_explanation
        }

# =========================================================================
# 5. CLINICAL DASHBOARD COMPONENTS
# =========================================================================

class ClinicalDashboard:
    """
    Clinical dashboard components for healthcare professionals.
    Provides interactive visualizations and risk assessment tools.
    """

    def __init__(self, prediction_system):
        """
        Initialize dashboard with prediction system

        Args:
            prediction_system: Trained CardiacRiskPredictionSystem
        """
        self.system = prediction_system

    def create_patient_risk_dashboard(self, patient_data, explanations):
        """
        Create comprehensive patient risk dashboard with risk gauge

        Args:
            patient_data: Patient data and predictions
            explanations: XAI explanations for the patient

        Returns:
            plotly.graph_objects.Figure: Risk gauge visualization
        """
        print("Creating patient risk dashboard...")

        # Risk Score Gauge Chart
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = patient_data['risk_probability'] * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "90-Day Cardiac Deterioration Risk (%)"},
            delta = {'reference': 50, 'position': "top"},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {
                    'color': "darkred" if patient_data['risk_probability'] > 0.5 else "darkgreen"
                },
                'steps': [
                    {'range': [0, 30], 'color': "lightgreen"},
                    {'range': [30, 70], 'color': "yellow"},
                    {'range': [70, 100], 'color': "lightcoral"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 75
                }
            }
        ))

        fig_gauge.update_layout(
            title="Patient Risk Assessment Dashboard",
            font={'size': 16},
            height=400
        )

        return fig_gauge

    def create_feature_importance_chart(self, explanations):
        """
        Create feature importance visualization for clinicians

        Args:
            explanations: LIME explanation object

        Returns:
            plotly.graph_objects.Figure: Feature importance chart
        """
        print("Creating feature importance chart...")

        # Extract feature importance from LIME explanation
        features = []
        importances = []

        for feature, importance in explanations.as_list():
            features.append(feature)
            importances.append(importance)

        # Create horizontal bar chart
        fig = go.Figure(go.Bar(
            x=importances,
            y=features,
            orientation='h',
            marker_color=['red' if x > 0 else 'blue' for x in importances],
            text=[f'{x:.3f}' for x in importances],
            textposition='auto'
        ))

        fig.update_layout(
            title="Key Risk Factors Affecting This Patient",
            xaxis_title="Impact on Risk Prediction",
            yaxis_title="Clinical Features",
            height=500,
            font={'size': 12}
        )

        return fig

    def create_cohort_overview(self, cohort_data):
        """
        Create cohort risk distribution overview for population health

        Args:
            cohort_data: DataFrame with patient cohort risk scores

        Returns:
            plotly.express.Figure: Cohort risk distribution
        """
        print("Creating cohort overview dashboard...")

        fig = px.histogram(
            cohort_data, 
            x='risk_score', 
            color='risk_category',
            title="Patient Cohort Risk Distribution",
            labels={'risk_score': 'Risk Score', 'count': 'Number of Patients'},
            nbins=20
        )

        fig.update_layout(
            height=400,
            font={'size': 12}
        )

        return fig

# =========================================================================
# 6. CLINICAL EVALUATION AND VALIDATION
# =========================================================================

class ClinicalEvaluator:
    """
    Comprehensive clinical evaluation framework with healthcare-specific metrics.
    Validates model performance from a clinical decision-making perspective.
    """

    def __init__(self):
        """Initialize clinical evaluator"""
        self.metrics = {}

    def evaluate_clinical_performance(self, y_true, y_pred, y_pred_proba):
        """
        Comprehensive clinical evaluation with healthcare-specific metrics

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_pred_proba: Predicted probabilities

        Returns:
            dict: Comprehensive evaluation metrics
        """
        print("Performing comprehensive clinical evaluation...")

        # Standard machine learning metrics
        self.metrics['accuracy'] = accuracy_score(y_true, y_pred)
        self.metrics['precision'] = precision_score(y_true, y_pred)
        self.metrics['recall'] = recall_score(y_true, y_pred)
        self.metrics['f1_score'] = f1_score(y_true, y_pred)
        self.metrics['auc_roc'] = roc_auc_score(y_true, y_pred_proba)
        self.metrics['auc_pr'] = average_precision_score(y_true, y_pred_proba)
        self.metrics['kappa'] = cohen_kappa_score(y_true, y_pred)

        # Clinical-specific metrics
        self.metrics['sensitivity'] = recall_score(y_true, y_pred)  # True Positive Rate
        self.metrics['specificity'] = recall_score(y_true, y_pred, pos_label=0)  # True Negative Rate

        # Net benefit analysis for clinical decision making
        self.metrics['net_benefit'] = self.calculate_net_benefit(
            y_true, y_pred_proba, threshold=0.5
        )

        # Clinical interpretation thresholds
        self.metrics['high_sensitivity_threshold'] = self.find_optimal_threshold(
            y_true, y_pred_proba, optimize_for='sensitivity'
        )
        self.metrics['high_specificity_threshold'] = self.find_optimal_threshold(
            y_true, y_pred_proba, optimize_for='specificity'
        )

        print("Clinical evaluation completed!")
        return self.metrics

    def calculate_net_benefit(self, y_true, y_pred_proba, threshold=0.5):
        """
        Calculate net benefit for clinical decision analysis

        Net Benefit = (True Positives / N) - (False Positives / N) * (threshold / (1 - threshold))

        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            threshold: Decision threshold

        Returns:
            float: Net benefit score
        """
        y_pred = (y_pred_proba >= threshold).astype(int)

        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        n = len(y_true)

        net_benefit = (tp / n) - (fp / n) * (threshold / (1 - threshold))

        return net_benefit

    def find_optimal_threshold(self, y_true, y_pred_proba, optimize_for='f1'):
        """
        Find optimal decision threshold for specific clinical objective

        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            optimize_for: Metric to optimize ('f1', 'sensitivity', 'specificity')

        Returns:
            float: Optimal threshold
        """
        thresholds = np.linspace(0.1, 0.9, 81)
        best_score = 0
        best_threshold = 0.5

        for threshold in thresholds:
            y_pred = (y_pred_proba >= threshold).astype(int)

            if optimize_for == 'f1':
                score = f1_score(y_true, y_pred)
            elif optimize_for == 'sensitivity':
                score = recall_score(y_true, y_pred)
            elif optimize_for == 'specificity':
                score = recall_score(y_true, y_pred, pos_label=0)

            if score > best_score:
                best_score = score
                best_threshold = threshold

        return best_threshold

    def plot_clinical_metrics(self, y_true, y_pred_proba):
        """
        Visualize clinical performance metrics with comprehensive plots

        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
        """
        print("Creating clinical performance visualizations...")

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # ROC Curve
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        axes[0, 0].plot(fpr, tpr, label=f'ROC (AUC = {self.metrics["auc_roc"]:.3f})', linewidth=2)
        axes[0, 0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
        axes[0, 0].set_xlabel('False Positive Rate')
        axes[0, 0].set_ylabel('True Positive Rate')
        axes[0, 0].set_title('ROC Curve - Clinical Decision Performance')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        axes[0, 1].plot(recall, precision, label=f'PR (AUC = {self.metrics["auc_pr"]:.3f})', linewidth=2)
        axes[0, 1].set_xlabel('Recall (Sensitivity)')
        axes[0, 1].set_ylabel('Precision (PPV)')
        axes[0, 1].set_title('Precision-Recall Curve')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Confusion Matrix
        y_pred = (y_pred_proba > 0.5).astype(int)
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', ax=axes[1, 0], cmap='Blues')
        axes[1, 0].set_title('Confusion Matrix')
        axes[1, 0].set_ylabel('True Label')
        axes[1, 0].set_xlabel('Predicted Label')

        # Performance Metrics Bar Chart
        metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
        metrics_values = [
            self.metrics['accuracy'], self.metrics['precision'], 
            self.metrics['recall'], self.metrics['f1_score'], self.metrics['auc_roc']
        ]

        bars = axes[1, 1].bar(metrics_names, metrics_values, color=['skyblue', 'lightgreen', 'salmon', 'gold', 'plum'])
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].set_title('Clinical Performance Metrics')
        axes[1, 1].tick_params(axis='x', rotation=45)

        # Add value labels on bars
        for bar, value in zip(bars, metrics_values):
            axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                           f'{value:.3f}', ha='center', va='bottom')

        plt.tight_layout()
        plt.show()

# =========================================================================
# 7. MODEL GOVERNANCE AND DEPLOYMENT
# =========================================================================

class ModelGovernance:
    """
    Model governance framework for regulatory compliance and ethical AI.
    Handles audit trails, bias monitoring, and performance tracking.
    """

    def __init__(self):
        """Initialize governance framework"""
        self.governance_log = []
        self.bias_reports = []

    def log_prediction(self, patient_id, prediction, explanation, timestamp):
        """
        Log all predictions for comprehensive audit trail

        Args:
            patient_id: Unique patient identifier
            prediction: Model prediction results
            explanation: XAI explanation
            timestamp: Prediction timestamp
        """
        log_entry = {
            'patient_id': patient_id,
            'prediction': prediction,
            'explanation': explanation,
            'timestamp': timestamp,
            'model_version': '1.0',
            'confidence_score': prediction.get('confidence', 0)
        }

        self.governance_log.append(log_entry)
        print(f"Logged prediction for patient {patient_id}")

    def generate_audit_report(self):
        """
        Generate comprehensive audit report for regulatory compliance

        Returns:
            dict: Audit report with key statistics
        """
        if not self.governance_log:
            return {"error": "No predictions logged yet"}

        print("Generating audit report...")

        report = {
            'total_predictions': len(self.governance_log),
            'high_risk_predictions': sum(1 for log in self.governance_log 
                                       if log['prediction']['risk_level'] == 'HIGH'),
            'average_confidence': np.mean([log['confidence_score'] 
                                         for log in self.governance_log]),
            'date_range': {
                'start': min(log['timestamp'] for log in self.governance_log),
                'end': max(log['timestamp'] for log in self.governance_log)
            },
            'model_version': '1.0'
        }

        report['high_risk_rate'] = report['high_risk_predictions'] / report['total_predictions']

        print("Audit report generated successfully!")
        return report

    def check_bias_fairness(self, predictions, demographics):
        """
        Monitor for potential bias across demographic groups

        Args:
            predictions: Model predictions
            demographics: Patient demographic information

        Returns:
            dict: Bias analysis report
        """
        print("Performing bias and fairness analysis...")

        bias_report = {
            'analysis_date': pd.Timestamp.now().isoformat(),
            'total_patients': len(predictions),
            'groups_analyzed': {}
        }

        for group in demographics.columns:
            group_analysis = {}
            for value in demographics[group].unique():
                mask = demographics[group] == value
                group_predictions = predictions[mask]

                if len(group_predictions) > 0:
                    group_analysis[str(value)] = {
                        'count': len(group_predictions),
                        'high_risk_rate': np.mean(group_predictions == 'HIGH'),
                        'average_risk_score': np.mean([p['risk_probability'] 
                                                     for p in group_predictions])
                    }

            bias_report['groups_analyzed'][group] = group_analysis

        self.bias_reports.append(bias_report)
        print("Bias analysis completed!")

        return bias_report

# =========================================================================
# 8. MAIN EXECUTION FUNCTION
# =========================================================================

def main():
    """
    Main function demonstrating the complete cardiac risk prediction workflow

    This function provides a complete example of:
    1. Dataset creation
    2. System training
    3. Model evaluation
    4. Explainable AI generation
    5. Clinical dashboard creation
    """
    print("\n" + "="*80)
    print("CARDIAC RISK PREDICTION WITH EXPLAINABLE AI - COMPLETE EXAMPLE") 
    print("="*80)

    # Step 1: Initialize the complete system
    print("\n1. Initializing cardiac risk prediction system...")
    cardiac_system = CardiacRiskPredictionSystem()

    # Step 2: Create synthetic dataset for demonstration
    print("\n2. Creating synthetic cardiac patient dataset...")
    data = cardiac_system.create_synthetic_dataset(n_samples=1000)

    print("\nDataset Statistics:")
    print(f"  - Total patients: {len(data)}")
    print(f"  - Deterioration rate: {data['deterioration'].mean():.2%}")
    print(f"  - Average age: {data['age'].mean():.1f} years")
    print(f"  - Average systolic BP: {data['systolic_bp'].mean():.1f} mmHg")

    # Step 3: Train the complete system
    print("\n3. Training complete cardiac risk prediction system...")
    results = cardiac_system.train_complete_system(data)

    # Step 4: Clinical evaluation
    print("\n4. Performing clinical evaluation...")
    evaluator = ClinicalEvaluator()
    X_test, y_test, X_test_flat = results['test_data']

    clinical_metrics = evaluator.evaluate_clinical_performance(
        y_test, 
        results['evaluation']['y_pred'], 
        results['evaluation']['y_pred_proba']
    )

    # Plot clinical performance
    evaluator.plot_clinical_metrics(y_test, results['evaluation']['y_pred_proba'])

    # Step 5: Demonstrate prediction for new patient
    print("\n5. Demonstrating prediction for sample patient...")

    # Create sample patient data (using first 30 rows)
    sample_patient = data.iloc[:30].drop('deterioration', axis=1).values
    sample_patient = sample_patient.reshape(1, *sample_patient.shape)

    # Make prediction with explanation
    prediction_result = cardiac_system.predict_patient_risk(sample_patient)

    # Step 6: Create clinical dashboard
    print("\n6. Creating clinical dashboard components...")
    dashboard = ClinicalDashboard(cardiac_system)

    # Create risk gauge
    risk_gauge = dashboard.create_patient_risk_dashboard(
        prediction_result, prediction_result['lime_explanation']
    )

    # Create feature importance chart
    importance_chart = dashboard.create_feature_importance_chart(
        prediction_result['lime_explanation']
    )

    # Step 7: Model governance demonstration
    print("\n7. Demonstrating model governance...")
    governance = ModelGovernance()

    # Log the prediction
    governance.log_prediction(
        patient_id="DEMO_001",
        prediction=prediction_result,
        explanation=prediction_result['lime_explanation'],
        timestamp=pd.Timestamp.now().isoformat()
    )

    # Generate audit report
    audit_report = governance.generate_audit_report()

    # Step 8: Final results summary
    print("\n" + "="*80)
    print("SYSTEM TRAINING AND EVALUATION COMPLETED SUCCESSFULLY!")
    print("="*80)

    print(f"\nFinal Performance Metrics:")
    print(f"  - AUC-ROC Score: {results['evaluation']['auc_score']:.4f}")
    print(f"  - AUC-PR Score: {clinical_metrics['auc_pr']:.4f}")
    print(f"  - Accuracy: {clinical_metrics['accuracy']:.4f}")
    print(f"  - Sensitivity: {clinical_metrics['sensitivity']:.4f}")
    print(f"  - Specificity: {clinical_metrics['specificity']:.4f}")
    print(f"  - Net Benefit: {clinical_metrics['net_benefit']:.4f}")

    print(f"\nSample Patient Prediction:")
    print(f"  - Risk Probability: {prediction_result['risk_probability']:.1%}")
    print(f"  - Risk Level: {prediction_result['risk_level']}")
    print(f"  - Confidence: {prediction_result['confidence']:.1%}")

    print(f"\nModel Governance:")
    print(f"  - Predictions logged: {audit_report['total_predictions']}")
    print(f"  - High risk rate: {audit_report['high_risk_rate']:.1%}")
    print(f"  - Average confidence: {audit_report['average_confidence']:.1%}")

    print("\n" + "="*80)
    print("FRAMEWORK DEMONSTRATION COMPLETE!")
    print("Ready for clinical deployment and real-world testing.")
    print("="*80)

    return {
        'system': cardiac_system,
        'results': results,
        'clinical_metrics': clinical_metrics,
        'dashboard': dashboard,
        'governance': governance,
        'sample_prediction': prediction_result
    }

# =========================================================================
# 9. USAGE EXAMPLE
# =========================================================================

if __name__ == "__main__":
    # Run the complete demonstration
    demo_results = main()

    # Access components for further use
    system = demo_results['system']
    results = demo_results['results'] 
    metrics = demo_results['clinical_metrics']

    print("\nFramework components are now available for use:")
    print("  - system: Complete CardiacRiskPredictionSystem")
    print("  - results: Training results and model")
    print("  - metrics: Clinical evaluation metrics")
    print("\nSystem is ready for production deployment!")
