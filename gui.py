"""
gui.py - Robust Live Wi-Fi Location Map
Adds: adaptive buffering, confidence thresholding, outlier detection, and smooth dot transitions.
"""

import customtkinter as ctk
import threading
import time
import joblib
import os
import numpy as np
from collections import Counter, deque
from collect import scan_wifi_networks


class IndoorMapApp:
    def __init__(self):
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        
        self.window = ctk.CTk()
        self.window.title("AI Indoor Positioning System v2")
        self.window.geometry("700x650")
        self.window.resizable(False, False)
        
        self.model, self.scaler, self.feature_cols = self.load_model()
        self.zones = ['A1', 'B2', 'K1', 'M1']
        
        # Training data for outlier detection
        self.training_stats = self.compute_training_stats()
        
        self.build_ui()
        
        self.running = False
        self.current_zone = None
        self.readings_buffer = []
        self.confidence_history = []
        
        # Tuning parameters
        self.buffer_size = 30          # More samples for stability
        self.confidence_threshold = 0.7  # Only accept predictions above 70%
        self.min_agreement = 0.6      # At least 60% of votes must agree

        # Animation Coordinates
        self.current_x = 0
        self.current_y = 0
        self.target_x = 0
        self.target_y = 0

        # Handle window close gracefully to stop scanning threads
        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)

        # Start animation loop
        self.animate_dot()
        
    def load_model(self):
        model = joblib.load('model/model.pkl')
        metadata = joblib.load('model/metadata.pkl')
        scaler = joblib.load('model/scaler.pkl') if metadata.get('has_scaler') else None
        feature_cols = metadata['feature_columns']
        return model, scaler, feature_cols
    
    def compute_training_stats(self):
        """Load training data to know 'normal' RSSI ranges per zone."""
        import pandas as pd, glob
        files = glob.glob('data/wifi_data_*.csv')
        if not files:
            return {}, {}
        all_data = pd.concat([pd.read_csv(f) for f in files])
        
        stats = {}
        for zone in self.zones:
            zone_data = all_data[all_data['label'] == zone]
            if not zone_data.empty:
                feature_cols = [c for c in zone_data.columns if c not in ['label', 'timestamp']]
                stats[zone] = {
                    'mean': zone_data[feature_cols].mean().values,
                    'std': zone_data[feature_cols].std().values
                }
        return stats
    
    def build_ui(self):
        title = ctk.CTkLabel(self.window, text="AI Indoor Positioning", 
                             font=ctk.CTkFont(size=24, weight="bold"))
        title.pack(pady=(20, 5))
        
        subtitle = ctk.CTkLabel(self.window, text="Robust Wi-Fi Fingerprinting + KNN", 
                                font=ctk.CTkFont(size=13), text_color="gray")
        subtitle.pack(pady=(0, 10))
        
        # Map
        self.map_frame = ctk.CTkFrame(self.window, width=500, height=350)
        self.map_frame.pack(pady=15)
        self.map_frame.pack_propagate(False)
        
        self.canvas = ctk.CTkCanvas(self.map_frame, width=500, height=350, 
                                    bg="#1a1a2e", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.draw_map()
        
        # Status
        status_frame = ctk.CTkFrame(self.window)
        status_frame.pack(pady=(0, 8), padx=40, fill="x")
        
        self.status_label = ctk.CTkLabel(status_frame, text="Status: Idle", font=ctk.CTkFont(size=13))
        self.status_label.pack(side="left", padx=20, pady=10)
        
        self.zone_label = ctk.CTkLabel(status_frame, text="Zone: --", 
                                       font=ctk.CTkFont(size=14, weight="bold"))
        self.zone_label.pack(side="right", padx=20, pady=10)
        
        # Confidence
        conf_frame = ctk.CTkFrame(self.window)
        conf_frame.pack(pady=(0, 8), padx=40, fill="x")
        
        ctk.CTkLabel(conf_frame, text="Confidence:", font=ctk.CTkFont(size=11)).pack(side="left", padx=20)
        self.confidence_bar = ctk.CTkProgressBar(conf_frame, width=250)
        self.confidence_bar.pack(side="left", padx=10, pady=10)
        self.confidence_bar.set(0)
        self.confidence_text = ctk.CTkLabel(conf_frame, text="0%", font=ctk.CTkFont(size=11))
        self.confidence_text.pack(side="left", padx=10)
        
        # Agreement ratio
        agree_frame = ctk.CTkFrame(self.window)
        agree_frame.pack(pady=(0, 8), padx=40, fill="x")
        
        ctk.CTkLabel(agree_frame, text="Vote agreement:", font=ctk.CTkFont(size=11)).pack(side="left", padx=20)
        self.agree_bar = ctk.CTkProgressBar(agree_frame, width=250)
        self.agree_bar.pack(side="left", padx=10, pady=10)
        self.agree_bar.set(0)
        self.agree_text = ctk.CTkLabel(agree_frame, text="0%", font=ctk.CTkFont(size=11))
        self.agree_text.pack(side="left", padx=10)
        
        # Outlier warning
        self.outlier_label = ctk.CTkLabel(self.window, text="", 
                                          font=ctk.CTkFont(size=12), text_color="orange")
        self.outlier_label.pack(pady=(0, 5))
        
        # Buttons
        btn_frame = ctk.CTkFrame(self.window, fg_color="transparent")
        btn_frame.pack(pady=10)
        
        self.start_btn = ctk.CTkButton(btn_frame, text="Start Tracking", 
                                       command=self.start_tracking,
                                       font=ctk.CTkFont(size=14, weight="bold"),
                                       width=140, height=38)
        self.start_btn.pack(side="left", padx=8)
        
        self.stop_btn = ctk.CTkButton(btn_frame, text="Stop", 
                                      command=self.stop_tracking,
                                      font=ctk.CTkFont(size=14),
                                      width=140, height=38,
                                      fg_color="red", hover_color="darkred")
        self.stop_btn.pack(side="left", padx=8)
        
        # Router count
        router_frame = ctk.CTkFrame(self.window)
        router_frame.pack(pady=(8, 15), padx=40, fill="x")
        
        ctk.CTkLabel(router_frame, text=f"Tracking {len(self.feature_cols)} routers", 
                     font=ctk.CTkFont(size=10), text_color="gray").pack(pady=4)
    
    def draw_map(self):
        self.canvas.delete("all")
        self.zone_positions = {
            'A1': (125, 87),   # top-left
            'B2': (375, 87),   # top-right
            'K1': (125, 262),  # bottom-left
            'M1': (375, 262)   # bottom-right
        }
        
        colors = {"A1": "#16213e", "B2": "#0f3460", "K1": "#16213e", "M1": "#0f3460"}
        
        self.canvas.create_rectangle(10, 10, 240, 165, fill=colors["A1"], outline="#e94560", width=2)
        self.canvas.create_text(125, 87, text="A1", font=("Helvetica", 20, "bold"), fill="white")
        
        self.canvas.create_rectangle(260, 10, 490, 165, fill=colors["B2"], outline="#e94560", width=2)
        self.canvas.create_text(375, 87, text="B2", font=("Helvetica", 20, "bold"), fill="white")
        
        self.canvas.create_rectangle(10, 185, 240, 340, fill=colors["K1"], outline="#e94560", width=2)
        self.canvas.create_text(125, 262, text="K1", font=("Helvetica", 20, "bold"), fill="white")
        
        self.canvas.create_rectangle(260, 185, 490, 340, fill=colors["M1"], outline="#e94560", width=2)
        self.canvas.create_text(375, 262, text="M1", font=("Helvetica", 20, "bold"), fill="white")
        
        self.dot = self.canvas.create_oval(0, 0, 0, 0, fill="#e94560", outline="white", width=2)
        self.dot_label = self.canvas.create_text(0, 0, text="", font=("Helvetica", 10, "bold"), fill="white")
        self.unknown_dot = self.canvas.create_text(250, 175, text="?", font=("Helvetica", 40, "bold"), 
                                                    fill="orange", state="hidden")
    
    def predict_zone(self):
        networks = scan_wifi_networks()
        features = [networks.get(ssid, -100) for ssid in self.feature_cols]
        X = [features]
        
        if self.scaler:
            X = self.scaler.transform(X)
        
        prediction = self.model.predict(X)[0]
        probs = self.model.predict_proba(X)[0] if hasattr(self.model, 'predict_proba') else None
        confidence = max(probs) if probs is not None else 0.5
        
        # Check if this is an outlier (far from any training data)
        is_outlier = True
        for zone, stats in self.training_stats.items():
            dist = np.mean(np.abs(np.array(features) - stats['mean']))
            if dist < 3 * np.mean(stats['std']):  # Within 3 std devs
                is_outlier = False
                break
        
        return prediction, confidence, features, is_outlier
    
    def tracking_loop(self):
        while self.running:
            pred, conf, features, is_outlier = self.predict_zone()
            self.readings_buffer.append((pred, conf, is_outlier))
            
            # Maintain rolling window buffer (no clearing to prevent 15-second lag)
            if len(self.readings_buffer) > self.buffer_size:
                self.readings_buffer.pop(0)
            
            if len(self.readings_buffer) > 0:
                predictions = [r[0] for r in self.readings_buffer]
                confidences = [r[1] for r in self.readings_buffer]
                outliers = sum([r[2] for r in self.readings_buffer])
                
                vote = Counter(predictions)
                top_zone, top_count = vote.most_common(1)[0]
                agreement = top_count / len(predictions)
                avg_conf = sum(confidences) / len(confidences)
                outlier_ratio = outliers / len(predictions)
                
                # Check thresholds once we have a small warm-up window
                if len(self.readings_buffer) >= 5:
                    if agreement >= self.min_agreement and avg_conf >= self.confidence_threshold and outlier_ratio < 0.3:
                        self.window.after(0, lambda z=top_zone, c=avg_conf, a=agreement: 
                                          self.update_ui(z, c, a, False))
                    else:
                        # Uncertain — show "unknown" state
                        self.window.after(0, lambda c=avg_conf, a=agreement, o=outlier_ratio: 
                                          self.update_ui_uncertain(c, a, o))
                else:
                    # Warm up prediction directly
                    self.window.after(0, lambda z=top_zone, c=avg_conf, a=agreement: 
                                      self.update_ui(z, c, a, False))
            
            time.sleep(0.5)
    
    def update_ui(self, zone, confidence, agreement, is_outlier):
        self.zone_label.configure(text=f"Zone: {zone}")
        self.confidence_bar.set(confidence)
        self.confidence_text.configure(text=f"{confidence:.0%}")
        self.agree_bar.set(agreement)
        self.agree_text.configure(text=f"{agreement:.0%}")
        self.outlier_label.configure(text="")
        self.canvas.itemconfig(self.unknown_dot, state="hidden")
        self.move_dot(zone)
    
    def update_ui_uncertain(self, confidence, agreement, outlier_ratio):
        self.zone_label.configure(text="Zone: ???")
        self.confidence_bar.set(confidence)
        self.confidence_text.configure(text=f"{confidence:.0%}")
        self.agree_bar.set(agreement)
        self.agree_text.configure(text=f"{agreement:.0%}")
        
        if outlier_ratio > 0.3:
            self.outlier_label.configure(text="⚠️ Unfamiliar Wi-Fi environment")
        elif agreement < self.min_agreement:
            self.outlier_label.configure(text="⚠️ Votes disagree — stay still")
        else:
            self.outlier_label.configure(text="⚠️ Low confidence — collecting more data")
        
        # Show question mark in center
        self.canvas.itemconfig(self.unknown_dot, state="normal")
        self.canvas.coords(self.dot, 0, 0, 0, 0)
        self.canvas.coords(self.dot_label, 0, 0)
        self.current_zone = None
        self.canvas.delete("highlight")
    
    def move_dot(self, zone):
        if zone not in self.zone_positions:
            return
        x, y = self.zone_positions[zone]
        
        # First prediction starts dot directly at room center
        if self.current_zone is None:
            self.current_x = x
            self.current_y = y
            
        self.current_zone = zone
        self.target_x = x
        self.target_y = y
        self.canvas.itemconfig(self.dot_label, text=zone)
        
        self.canvas.delete("highlight")
        rects = {"A1": (10, 10, 240, 165), "B2": (260, 10, 490, 165),
                 "K1": (10, 185, 240, 340), "M1": (260, 185, 490, 340)}
        if zone in rects:
            x1, y1, x2, y2 = rects[zone]
            self.canvas.create_rectangle(x1, y1, x2, y2, outline="#00ff88", width=4, tags="highlight")

    def animate_dot(self):
        """Frame-by-frame interpolation to slide the dot between rooms."""
        if self.current_zone is not None:
            dx = self.target_x - self.current_x
            dy = self.target_y - self.current_y
            
            self.current_x += dx * 0.1
            self.current_y += dy * 0.1

            self.canvas.coords(self.dot, self.current_x-15, self.current_y-15, self.current_x+15, self.current_y+15)
            self.canvas.coords(self.dot_label, self.current_x, self.current_y+25)
            
        self.window.after(30, self.animate_dot)
    
    def start_tracking(self):
        if not self.running:
            self.running = True
            self.status_label.configure(text="Status: Tracking...", text_color="#00ff88")
            self.readings_buffer = []
            thread = threading.Thread(target=self.tracking_loop, daemon=True)
            thread.start()
    
    def stop_tracking(self):
        self.running = False
        self.status_label.configure(text="Status: Stopped", text_color="gray")

    def on_closing(self):
        """Gracefully stop scanning thread and close the Tkinter app."""
        self.running = False
        self.window.destroy()
    
    def run(self):
        self.window.mainloop()


if __name__ == '__main__':
    app = IndoorMapApp()
    app.run()
