"""
Speed Modification Detection Classifier

This script trains a classifier to detect speed modifications in speech recordings
using filterbank (FBANK) features. The classifier distinguishes between five
speed categories: very slow, slow, normal, fast, and very fast.

Speed modification uniformly changes both pitch and duration, making it generally
easier to detect than tempo modification (which preserves pitch).

Author: Awon Alnsour
Date: 12/11/2025
"""

import argparse
from pathlib import Path
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer


# Constants
N_CHANNELS = 64  # Number of frequency channels in FBANK features


def average_frames(X: np.ndarray) -> np.ndarray:
    """
    Average FBANK features over time frames to produce per-band features.
    
    For speed detection, temporal averaging is effective because speed changes
    affect spectral content uniformly across time.
    
    Parameters
    ----------
    X : np.ndarray
        Flattened FBANK features of shape (n_samples, n_channels * n_frames)
        
    Returns
    -------
    np.ndarray
        Averaged features of shape (n_samples, n_channels)
    """
    n_samples = X.shape[0]
    n_frames = X.shape[1] // N_CHANNELS
    
    # Reshape to 3D and average across time dimension
    X_3d = X.reshape(n_samples, N_CHANNELS, n_frames)
    return np.mean(X_3d, axis=2)


def train(data_file: Path, model_file: Path) -> Pipeline:
    """
    Train a speed detection classifier.
    
    Parameters
    ----------
    data_file : Path
        Path to training data file
    model_file : Path
        Path to save trained model
        
    Returns
    -------
    Pipeline
        Trained scikit-learn pipeline
        
    Raises
    ------
    FileNotFoundError
        If data file doesn't exist
    """
    # Validate input file
    if not data_file.exists():
        raise FileNotFoundError(f"Training data file not found: {data_file}")
    
    # Create model directory if needed
    model_file.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading training data from: {data_file}")
    train_data = joblib.load(data_file)
    
    X_train = train_data["features"]
    y_train = train_data["target"].astype(int)
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Number of samples: {len(y_train)}")
    print(f"Class distribution: {np.bincount(y_train)}")
    
    # Average across time frames and create classification pipeline
    pipeline = Pipeline([
        ("average_frames", FunctionTransformer(average_frames, validate=False)),
        ("scaler", StandardScaler()),
        ("classifier", LinearSVC(
            max_iter=5000,
            multi_class='ovr',
            random_state=42,
            C=1.0,
            class_weight='balanced'
        )),
    ])
    
    # Train the model
    print("Training model...")
    pipeline.fit(X_train, y_train)
    
    # Save the trained model
    joblib.dump(pipeline, model_file)
    print(f"Model saved to: {model_file}")
    
    return pipeline


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train modified speed model")
    parser.add_argument(
        "data_file",
        type=Path,
        help="Path to training data file (joblib format)",
    )
    parser.add_argument(
        "model_file",
        type=Path,
        help="Path to save trained model (joblib format)",
    )
    args = parser.parse_args()

    train(args.data_file, args.model_file)
