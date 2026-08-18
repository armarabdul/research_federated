"""
============================================================
Medical Data Loader Module
============================================================
Handles loading, preprocessing, and preparing medical datasets
for federated learning experiments.

Supported Datasets:
  - Breast Cancer Wisconsin (primary)
  - Heart Disease (UCI)
  - PIMA Diabetes
============================================================
"""

import os
import sys
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, RobustScaler, StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.logger import get_logger

logger = get_logger("DataLoader")


class MedicalDataLoader:
    """
    Loads and preprocesses medical datasets for classification tasks.
    
    Supports multiple medical datasets and provides consistent
    preprocessing pipeline including missing value handling,
    feature scaling, label encoding, and dataset balancing.
    """
    
    SUPPORTED_DATASETS = ["breast_cancer", "heart_disease", "diabetes"]
    
    def __init__(
        self,
        dataset_name: str = "breast_cancer",
        test_size: float = 0.2,
        val_size: float = 0.1,
        scaling_method: str = "standard",
        random_state: int = 42,
        data_dir: str = None,
    ):
        """
        Initialize the data loader.
        
        Args:
            dataset_name: Name of the dataset to load
            test_size: Fraction of data for testing
            val_size: Fraction of training data for validation
            scaling_method: Scaling method (standard, minmax, robust)
            random_state: Random seed for reproducibility
            data_dir: Directory to store/load datasets
        """
        if dataset_name not in self.SUPPORTED_DATASETS:
            raise ValueError(
                f"Dataset '{dataset_name}' not supported. "
                f"Choose from: {self.SUPPORTED_DATASETS}"
            )
        
        self.dataset_name = dataset_name
        self.test_size = test_size
        self.val_size = val_size
        self.scaling_method = scaling_method
        self.random_state = random_state
        self.data_dir = data_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset", "raw"
        )
        os.makedirs(self.data_dir, exist_ok=True)
        
        self.scaler = None
        self.label_encoder = None
        self.feature_names = None
        self.num_features = None
        self.num_classes = None
        self.class_names = None
    
    def load_dataset(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load the specified medical dataset.
        
        Returns:
            Tuple of (features, labels)
        """
        logger.info(f"Loading dataset: {self.dataset_name}")
        
        if self.dataset_name == "breast_cancer":
            X, y = self._load_breast_cancer()
        elif self.dataset_name == "heart_disease":
            X, y = self._load_heart_disease()
        elif self.dataset_name == "diabetes":
            X, y = self._load_diabetes()
        else:
            raise ValueError(f"Unknown dataset: {self.dataset_name}")
        
        self.num_features = X.shape[1]
        self.num_classes = len(np.unique(y))
        
        logger.info(f"Dataset loaded: {X.shape[0]} samples, {X.shape[1]} features, {self.num_classes} classes")
        logger.info(f"Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
        
        return X, y
    
    def _load_breast_cancer(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load Breast Cancer Wisconsin dataset from sklearn."""
        data = load_breast_cancer()
        self.feature_names = list(data.feature_names)
        self.class_names = list(data.target_names)
        return data.data, data.target
    
    def _load_heart_disease(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load Heart Disease dataset.
        Downloads from UCI repository if not available locally.
        """
        filepath = os.path.join(self.data_dir, "heart_disease.csv")
        
        if not os.path.exists(filepath):
            logger.info("Generating Heart Disease dataset...")
            # Generate a synthetic heart disease dataset for demonstration
            np.random.seed(self.random_state)
            n_samples = 920
            
            # Features based on UCI Heart Disease dataset structure
            age = np.random.normal(54, 9, n_samples).astype(int)
            sex = np.random.binomial(1, 0.68, n_samples)
            cp = np.random.randint(0, 4, n_samples)
            trestbps = np.random.normal(132, 18, n_samples)
            chol = np.random.normal(247, 52, n_samples)
            fbs = np.random.binomial(1, 0.15, n_samples)
            restecg = np.random.randint(0, 3, n_samples)
            thalach = np.random.normal(150, 23, n_samples)
            exang = np.random.binomial(1, 0.33, n_samples)
            oldpeak = np.abs(np.random.normal(1.04, 1.16, n_samples))
            slope = np.random.randint(0, 3, n_samples)
            ca = np.random.randint(0, 4, n_samples)
            thal = np.random.randint(0, 3, n_samples)
            
            # Target: correlated with features
            logit = (
                0.03 * age + 0.5 * sex + 0.3 * cp - 0.01 * thalach
                + 0.5 * exang + 0.3 * oldpeak + 0.2 * ca - 3.5
            )
            prob = 1 / (1 + np.exp(-logit))
            target = (prob > 0.5).astype(int)
            
            df = pd.DataFrame({
                "age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
                "chol": chol, "fbs": fbs, "restecg": restecg,
                "thalach": thalach, "exang": exang, "oldpeak": oldpeak,
                "slope": slope, "ca": ca, "thal": thal, "target": target,
            })
            df.to_csv(filepath, index=False)
            logger.info(f"Heart Disease dataset saved to {filepath}")
        
        df = pd.read_csv(filepath)
        self.feature_names = [c for c in df.columns if c != "target"]
        self.class_names = ["No Disease", "Disease"]
        X = df.drop("target", axis=1).values
        y = df["target"].values
        return X, y
    
    def _load_diabetes(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load PIMA Diabetes dataset.
        Generates synthetic version if not available locally.
        """
        filepath = os.path.join(self.data_dir, "diabetes.csv")
        
        if not os.path.exists(filepath):
            logger.info("Generating PIMA Diabetes dataset...")
            np.random.seed(self.random_state)
            n_samples = 768
            
            pregnancies = np.random.poisson(3.8, n_samples)
            glucose = np.random.normal(121, 32, n_samples).clip(0)
            blood_pressure = np.random.normal(69, 19, n_samples).clip(0)
            skin_thickness = np.random.normal(20, 16, n_samples).clip(0)
            insulin = np.random.normal(80, 115, n_samples).clip(0)
            bmi = np.random.normal(32, 8, n_samples).clip(0)
            dpf = np.random.exponential(0.47, n_samples)
            age = np.random.normal(33, 12, n_samples).clip(21).astype(int)
            
            logit = (
                0.02 * pregnancies + 0.02 * glucose - 0.01 * blood_pressure
                + 0.05 * bmi + 0.5 * dpf + 0.01 * age - 4.0
            )
            prob = 1 / (1 + np.exp(-logit))
            outcome = (prob > 0.5).astype(int)
            
            df = pd.DataFrame({
                "Pregnancies": pregnancies, "Glucose": glucose,
                "BloodPressure": blood_pressure, "SkinThickness": skin_thickness,
                "Insulin": insulin, "BMI": bmi,
                "DiabetesPedigreeFunction": dpf, "Age": age, "Outcome": outcome,
            })
            df.to_csv(filepath, index=False)
            logger.info(f"Diabetes dataset saved to {filepath}")
        
        df = pd.read_csv(filepath)
        self.feature_names = [c for c in df.columns if c != "Outcome"]
        self.class_names = ["No Diabetes", "Diabetes"]
        X = df.drop("Outcome", axis=1).values
        y = df["Outcome"].values
        return X, y
    
    def preprocess(
        self, X: np.ndarray, y: np.ndarray, balance: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Full preprocessing pipeline.
        
        Steps:
            1. Handle missing values
            2. Feature scaling
            3. Label encoding (if needed)
            4. Dataset balancing (optional)
        
        Args:
            X: Feature matrix
            y: Label vector
            balance: Whether to balance the dataset
        
        Returns:
            Preprocessed (X, y)
        """
        logger.info("Starting preprocessing pipeline...")
        
        # Step 1: Handle missing values
        X = self._handle_missing_values(X)
        
        # Step 2: Feature scaling
        X = self._scale_features(X)
        
        # Step 3: Label encoding
        y = self._encode_labels(y)
        
        # Step 4: Balance dataset
        if balance:
            X, y = self._balance_dataset(X, y)
        
        logger.info(f"Preprocessing complete: {X.shape[0]} samples, {X.shape[1]} features")
        return X, y
    
    def _handle_missing_values(self, X: np.ndarray) -> np.ndarray:
        """Impute missing values using median strategy."""
        if np.isnan(X).any():
            logger.info(f"Found {np.isnan(X).sum()} missing values, imputing...")
            imputer = SimpleImputer(strategy="median")
            X = imputer.fit_transform(X)
        return X
    
    def _scale_features(self, X: np.ndarray) -> np.ndarray:
        """Scale features using the configured method."""
        if self.scaling_method == "standard":
            self.scaler = StandardScaler()
        elif self.scaling_method == "minmax":
            self.scaler = MinMaxScaler()
        elif self.scaling_method == "robust":
            self.scaler = RobustScaler()
        else:
            logger.warning(f"Unknown scaling method: {self.scaling_method}. Using StandardScaler.")
            self.scaler = StandardScaler()
        
        X = self.scaler.fit_transform(X)
        logger.info(f"Features scaled using {self.scaling_method} scaler")
        return X
    
    def _encode_labels(self, y: np.ndarray) -> np.ndarray:
        """Encode labels to integers if needed."""
        if y.dtype == object or y.dtype.kind in ("U", "S"):
            self.label_encoder = LabelEncoder()
            y = self.label_encoder.fit_transform(y)
            logger.info("Labels encoded using LabelEncoder")
        return y
    
    def _balance_dataset(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Balance dataset using oversampling of minority class."""
        unique, counts = np.unique(y, return_counts=True)
        
        if len(unique) < 2:
            return X, y
        
        max_count = max(counts)
        imbalance_ratio = min(counts) / max_count
        
        if imbalance_ratio > 0.8:
            logger.info("Dataset is already balanced (ratio > 0.8)")
            return X, y
        
        logger.info(f"Balancing dataset (imbalance ratio: {imbalance_ratio:.3f})")
        
        # Simple random oversampling
        X_balanced, y_balanced = [X], [y]
        for cls in unique:
            cls_count = counts[cls == unique][0]
            if cls_count < max_count:
                cls_indices = np.where(y == cls)[0]
                oversample_indices = np.random.choice(
                    cls_indices, size=max_count - cls_count, replace=True
                )
                X_balanced.append(X[oversample_indices])
                y_balanced.append(y[oversample_indices])
        
        X = np.vstack(X_balanced)
        y = np.concatenate(y_balanced)
        
        # Shuffle
        perm = np.random.permutation(len(y))
        X, y = X[perm], y[perm]
        
        logger.info(f"Dataset balanced: {len(y)} samples")
        return X, y
    
    def split_data(
        self, X: np.ndarray, y: np.ndarray
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Split data into train, validation, and test sets.
        
        Returns:
            Dictionary with 'train', 'val', 'test' splits
        """
        # First split: train+val vs test
        X_trainval, X_test, y_trainval, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )
        
        # Second split: train vs val
        if self.val_size > 0:
            val_fraction = self.val_size / (1 - self.test_size)
            X_train, X_val, y_train, y_val = train_test_split(
                X_trainval, y_trainval,
                test_size=val_fraction,
                random_state=self.random_state,
                stratify=y_trainval,
            )
        else:
            X_train, y_train = X_trainval, y_trainval
            X_val, y_val = np.array([]), np.array([])
        
        splits = {
            "train": (X_train, y_train),
            "val": (X_val, y_val),
            "test": (X_test, y_test),
        }
        
        logger.info(
            f"Data split — Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}"
        )
        return splits
    
    def prepare_splits(
        self, X: np.ndarray, y: np.ndarray, balance_train: bool = True
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Leak-free preprocessing pipeline.

        Unlike ``preprocess`` + ``split_data``, every fitted transform and any
        resampling is confined to the training partition, so the validation and
        test sets remain untouched, unseen data:

            1. Split raw data into train / val / test (stratified)
            2. Fit the imputer and scaler on the training split only
            3. Apply those fitted transforms to val and test
            4. Oversample the minority class in the training split only

        Args:
            X: Raw feature matrix
            y: Raw label vector
            balance_train: Oversample the minority class within the train split

        Returns:
            Dictionary with 'train', 'val', 'test' splits
        """
        logger.info("Starting leak-free preprocessing pipeline...")

        y = self._encode_labels(y)

        # ── Step 1: split before any fitting or resampling ──
        X_trainval, X_test, y_trainval, y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state, stratify=y
        )

        if self.val_size > 0:
            val_fraction = self.val_size / (1 - self.test_size)
            X_train, X_val, y_train, y_val = train_test_split(
                X_trainval, y_trainval,
                test_size=val_fraction,
                random_state=self.random_state,
                stratify=y_trainval,
            )
        else:
            X_train, y_train = X_trainval, y_trainval
            X_val, y_val = np.empty((0, X.shape[1])), np.array([])

        # ── Step 2: fit imputer and scaler on the training split only ──
        if np.isnan(X_train).any() or np.isnan(X_test).any():
            imputer = SimpleImputer(strategy="median")
            X_train = imputer.fit_transform(X_train)
            X_test = imputer.transform(X_test)
            if len(X_val) > 0:
                X_val = imputer.transform(X_val)

        if self.scaling_method == "standard":
            self.scaler = StandardScaler()
        elif self.scaling_method == "minmax":
            self.scaler = MinMaxScaler()
        elif self.scaling_method == "robust":
            self.scaler = RobustScaler()
        else:
            logger.warning(f"Unknown scaling method: {self.scaling_method}. Using StandardScaler.")
            self.scaler = StandardScaler()

        # ── Step 3: transform (never re-fit) the held-out splits ──
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)
        if len(X_val) > 0:
            X_val = self.scaler.transform(X_val)
        logger.info(f"Scaler fitted on training split only ({self.scaling_method})")

        # ── Step 4: oversample the minority class inside the train split only ──
        if balance_train:
            X_train, y_train = self._oversample(X_train, y_train)

        splits = {
            "train": (X_train, y_train),
            "val": (X_val, y_val),
            "test": (X_test, y_test),
        }

        logger.info(
            f"Leak-free split — Train: {len(y_train)}, Val: {len(y_val)}, Test: {len(y_test)}"
        )
        return splits

    def _oversample(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Random oversampling of minority classes up to the majority count."""
        unique, counts = np.unique(y, return_counts=True)
        if len(unique) < 2:
            return X, y

        max_count = int(max(counts))
        rng = np.random.RandomState(self.random_state)

        X_parts, y_parts = [X], [y]
        for cls, cnt in zip(unique, counts):
            if cnt < max_count:
                cls_indices = np.where(y == cls)[0]
                extra = rng.choice(cls_indices, size=max_count - int(cnt), replace=True)
                X_parts.append(X[extra])
                y_parts.append(y[extra])

        X_bal = np.vstack(X_parts)
        y_bal = np.concatenate(y_parts)

        perm = rng.permutation(len(y_bal))
        X_bal, y_bal = X_bal[perm], y_bal[perm]

        logger.info(
            f"Training split oversampled: {len(y)} -> {len(y_bal)} samples "
            f"(minority classes duplicated within train only)"
        )
        return X_bal, y_bal

    def get_dataset_info(self) -> Dict:
        """Return dataset metadata."""
        return {
            "name": self.dataset_name,
            "num_features": self.num_features,
            "num_classes": self.num_classes,
            "feature_names": self.feature_names,
            "class_names": self.class_names,
            "scaling_method": self.scaling_method,
        }
