"""
train.py - Train Wi-Fi Fingerprinting Model
Combines all CSV files, trains KNN + Random Forest, compares accuracy, saves best model.
"""

import os
import glob
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import joblib


def load_all_data(data_folder='data'):
    """Find all CSV files and combine into one DataFrame."""
    csv_files = glob.glob(os.path.join(data_folder, 'wifi_data_*.csv'))
    
    if not csv_files:
        print("No CSV files found in data/ folder!")
        print("Run collect.py first to gather data.")
        return None
    
    print(f"Found {len(csv_files)} CSV file(s):")
    for f in csv_files:
        print(f"  {os.path.basename(f)}")
    
    all_data = []
    for file in csv_files:
        df = pd.read_csv(file)
        all_data.append(df)
    
    combined = pd.concat(all_data, ignore_index=True)
    # Fill missing router readings with -100 (default low RSSI)
    combined = combined.fillna(-100)
    print(f"\nCombined dataset: {len(combined)} total samples")
    return combined


def prepare_data(df):
    """Split into features (X) and labels (y)."""
    # Drop non-feature columns
    feature_cols = [c for c in df.columns if c not in ['label', 'timestamp']]
    
    X = df[feature_cols].to_numpy(dtype=float)
    y = df['label'].to_numpy(dtype=str)
    
    print(f"Features (routers): {feature_cols}")
    print(f"Labels (zones): {sorted(set(y))}")
    print(f"Shape: {X.shape[0]} samples × {X.shape[1]} features")
    
    return X, y, feature_cols


def train_models(X, y):
    """Train and compare KNN and Random Forest."""
    # Split: 80% train, 20% test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nTraining set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # KNN needs scaled features (distance-based)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    results = {}
    
    # --- KNN ---
    print("\n" + "="*50)
    print("Training KNN...")
    knn = KNeighborsClassifier(n_neighbors=3)
    knn.fit(X_train_scaled, y_train)
    knn_pred = knn.predict(X_test_scaled)
    knn_acc = accuracy_score(y_test, knn_pred)
    print(f"KNN Accuracy: {knn_acc:.2%}")
    results['KNN'] = (knn, scaler, knn_acc)
    
    # --- Random Forest ---
    print("\n" + "="*50)
    print("Training Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)  # No scaling needed for trees
    rf_pred = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, rf_pred)
    print(f"Random Forest Accuracy: {rf_acc:.2%}")
    results['RandomForest'] = (rf, None, rf_acc)
    
    # --- Compare ---
    print("\n" + "="*50)
    print("MODEL COMPARISON")
    print("="*50)
    for name, (_, _, acc) in results.items():
        print(f"  {name:15s}: {acc:.2%}")
    
    # Pick best
    best_name = max(results, key=lambda k: results[k][2])
    best_model, best_scaler, best_acc = results[best_name]
    
    print(f"\nBest model: {best_name} ({best_acc:.2%})")
    
    # Detailed report for best model
    print(f"\nDetailed classification report for {best_name}:")
    if best_name == 'KNN':
        y_pred = best_model.predict(X_test_scaled)
    else:
        y_pred = best_model.predict(X_test)
    print(classification_report(y_test, y_pred))
    
    return best_model, best_scaler, best_name, feature_cols


def save_model(model, scaler, model_name, feature_cols, folder='model'):
    """Save model, scaler, and metadata."""
    os.makedirs(folder, exist_ok=True)
    
    # Save model
    joblib.dump(model, os.path.join(folder, 'model.pkl'))
    
    # Save scaler (None if Random Forest)
    if scaler:
        joblib.dump(scaler, os.path.join(folder, 'scaler.pkl'))
    
    # Save metadata
    metadata = {
        'model_type': model_name,
        'feature_columns': feature_cols,
        'has_scaler': scaler is not None
    }
    joblib.dump(metadata, os.path.join(folder, 'metadata.pkl'))
    
    print(f"\nSaved to {folder}/:")
    print(f"  model.pkl      ({model_name})")
    print(f"  scaler.pkl     (StandardScaler)")
    print(f"  metadata.pkl   (feature names, config)")


if __name__ == '__main__':
    # 1. Load data
    df = load_all_data()
    if df is None:
        exit(1)
    
    # 2. Prepare
    X, y, feature_cols = prepare_data(df)
    
    # 3. Train & compare
    model, scaler, model_name, feature_cols = train_models(X, y)
    
    # 4. Save
    save_model(model, scaler, model_name, feature_cols)
    
    print("\n" + "="*50)
    print("Training complete! Next: run predict.py for live predictions.")
    print("="*50)
