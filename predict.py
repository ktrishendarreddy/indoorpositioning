"""
predict.py - Live Wi-Fi Location Prediction with Rolling Averaging
"""

import os
import time
import joblib
from collections import deque
import numpy as np
from collect import scan_wifi_networks


def load_model(folder='model'):
    model = joblib.load(os.path.join(folder, 'model.pkl'))
    metadata = joblib.load(os.path.join(folder, 'metadata.pkl'))
    scaler = joblib.load(os.path.join(folder, 'scaler.pkl')) if metadata.get('has_scaler') else None
    feature_cols = metadata['feature_columns']
    model_type = metadata.get('model_type', 'Unknown')
    print(f"Loaded {model_type} model, tracking {len(feature_cols)} routers")
    return model, scaler, feature_cols


def predict_location(model, scaler, feature_cols, averaged_features):
    X = [averaged_features]
    if scaler:
        X = scaler.transform(X)
    prediction = model.predict(X)[0]
    probs = model.predict_proba(X)[0] if hasattr(model, 'predict_proba') else None
    
    # Calculate confidence based on prediction probabilities
    if probs is not None:
        # Match class order from the model classes
        classes = model.classes_
        pred_idx = list(classes).index(prediction)
        confidence = probs[pred_idx]
    else:
        confidence = None
        
    return prediction, confidence


def main():
    if not os.path.exists('model/model.pkl'):
        print("No model found. Run: python train.py")
        return

    model, scaler, feature_cols = load_model()

    print("\nWalk to each room. Watch the prediction.")
    print("Press Ctrl+C to stop\n")

    # Rolling window of the last 20 scans
    window_size = 20
    history = deque(maxlen=window_size)

    try:
        while True:
            networks = scan_wifi_networks()
            raw_features = [networks.get(ssid, -100) for ssid in feature_cols]
            history.append(raw_features)
            
            # Compute average RSSI per router over the history window
            # axis=0 computes the mean along the samples (columns)
            avg_features = np.mean(history, axis=0).tolist()
            
            pred, conf = predict_location(model, scaler, feature_cols, avg_features)
            
            # Format output
            conf_str = f" ({conf:.0%})" if conf is not None else ""
            samples_str = f" [Avg of {len(history)} samples]"
            
            # Optional: print summary of top signal strengths to show active connections
            top_routers = sorted(
                [(ssid, avg_rssi) for ssid, avg_rssi in zip(feature_cols, avg_features) if avg_rssi > -100],
                key=lambda x: x[1],
                reverse=True
            )[:2]
            router_summary = ", ".join([f"{ssid}: {rssi:.1f}dBm" for ssid, rssi in top_routers])
            router_summary_str = f" | Top routers: {router_summary}" if top_routers else ""
            
            print(f"  [{pred}]{conf_str}{samples_str}{router_summary_str}")
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == '__main__':
    main()
