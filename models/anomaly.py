import numpy as np
import pickle
import os
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

MODEL_PATH = "saved_models/isolation_forest.pkl"
SCALER_PATH = "saved_models/scaler.pkl"

class AnomalyDetector:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.trained = False

    def _prepare_features(self, df):
        features = df[["traffic_load", "speed_kmh", "aqi", "co2", "pm25", "hour"]].values
        return features

    def train(self, df):
        print("[AnomalyDetector] Training Isolation Forest...")
        X = self._prepare_features(df)
        X_scaled = self.scaler.fit_transform(X)

        self.model = IsolationForest(
            n_estimators=200,
            contamination=0.05,  # expect ~5% anomalies
            random_state=42,
            n_jobs=-1
        )
        self.model.fit(X_scaled)
        self.trained = True

        os.makedirs("saved_models", exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(self.model, f)
        with open(SCALER_PATH, "wb") as f:
            pickle.dump(self.scaler, f)

        print("[AnomalyDetector] Training complete. Model saved.")

    def load(self):
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            with open(MODEL_PATH, "rb") as f:
                self.model = pickle.load(f)
            with open(SCALER_PATH, "rb") as f:
                self.scaler = pickle.load(f)
            self.trained = True
            print("[AnomalyDetector] Model loaded from disk.")
            return True
        return False

    def predict(self, district_data: dict) -> dict:
        """Predict anomaly for a single district snapshot"""
        if not self.trained:
            return {"is_anomaly": False, "score": 0.0, "confidence": 0.0}

        import datetime
        hour = datetime.datetime.now().hour
        X = np.array([[
            district_data["traffic_load"],
            district_data["speed_kmh"],
            district_data["aqi"],
            district_data["co2"],
            district_data["pm25"],
            hour
        ]])
        X_scaled = self.scaler.transform(X)
        prediction = self.model.predict(X_scaled)[0]   # -1 anomaly, 1 normal
        score = self.model.score_samples(X_scaled)[0]  # lower = more anomalous

        # Normalize score to 0-1 confidence
        confidence = min(1.0, max(0.0, (-score + 0.5) * 2))

        return {
            "is_anomaly": bool(prediction == -1),
            "score": round(float(score), 3),
            "confidence": round(float(confidence), 3),
            "label": "АНОМАЛИЯ" if prediction == -1 else "НОРМА"
        }

    def predict_batch(self, current_data: dict) -> dict:
        """Predict anomalies for all districts"""
        results = {}
        for dist_id, dist_info in current_data.items():
            results[dist_id] = self.predict(dist_info)
        return results
