# AI-Powered Wi-Fi Indoor Positioning System

A real-time indoor localization and tracking system that uses Wi-Fi fingerprinting and machine learning (KNN / Random Forest) to determine which room you are standing in. Built with Python and styled using CustomTkinter.

---

## 🚀 Key Features

* **Data Collector (`collect.py`)**: Automatically scans and captures Wi-Fi signal strengths (RSSI) on Windows using native `netsh` (no external network adapters or complex drivers required).
* **Machine Learning Engine (`train.py`)**: Consolidates collected signal datasets, trains both KNN and Random Forest models, compares classification accuracy, and saves the best performer.
* **Rolling Prediction CLI (`predict.py`)**: Connects to your live Wi-Fi adapter, applies a 20-sample sliding average filter to smooth RSSI noise, and shows live location predictions.
* **Interactive 2D Room Map GUI (`gui.py`)**: 
  * Sleek CustomTkinter dark-mode desktop interface.
  * Multi-threaded Wi-Fi scanning to keep the GUI fully responsive.
  * Real-time location tracking indicator (glowing red dot) with smooth linear easing animation transitions between rooms.
  * Outlier detection and vote-agreement threshold filters to handle environment changes and weak/lost Wi-Fi signals gracefully.

---

## 📂 Codebase Structure

* **`collect.py`**: Wi-Fi RSSI signal collection utility.
* **`train.py`**: Model training, evaluation, and model serialization script.
* **`predict.py`**: Live command-line location prediction with rolling averages.
* **`gui.py`**: Robust desktop floor plan map with smooth visual locator tracking.
* **`data/`**: Directory containing zone-specific Wi-Fi training datasets (`.csv`).
* **`model/`**: Serialized model files, scaling transformers, and metadata.

---

## 🛠️ Getting Started

### 1. Installation
Clone the repository and install the dependencies:
```bash
pip install -r requirements.txt
```

### 2. Collect Data
Stand in each room and collect signal strengths. We recommend 100–200 samples per zone:
```bash
python collect.py
```
*Specify the SSIDs you wish to track (or type `ALL`), input your room code (e.g., `A1`, `B2`, `K1`, `M1`), and start scanning.*

### 3. Train the Model
Combine your collected CSV files and train the classifiers:
```bash
python train.py
```
*This will evaluate KNN and Random Forest accuracies and save the best model under the `model/` folder.*

### 4. Run the Live Trackers
Choose between the console predictor or the 2D desktop map GUI:

**For CLI:**
```bash
python predict.py
```

**For GUI:**
```bash
python gui.py
```
*Click **Start Tracking** to watch the animated radar dot dynamically follow you as you walk between zones!*
