import numpy as np
import torch
import torch.nn as nn
import os
from sklearn.preprocessing import MinMaxScaler
import pickle

MODEL_PATH = "saved_models/lstm_model.pt"
LSTM_SCALER_PATH = "saved_models/lstm_scaler.pkl"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class LSTMNet(nn.Module):
    def __init__(self, input_size=5, hidden_size=128, num_layers=2, output_size=5):
        super(LSTMNet, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=0.2)
        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(DEVICE)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(DEVICE)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc1(out[:, -1, :])
        out = self.relu(out)
        out = self.fc2(out)
        return out


class LSTMForecaster:
    def __init__(self, seq_len=24, forecast_hours=24):
        self.seq_len = seq_len
        self.forecast_hours = forecast_hours
        self.model = None
        self.scaler = MinMaxScaler()
        self.trained = False
        self.features = ["traffic_load", "speed_kmh", "aqi", "co2", "pm25"]
        print(f"[LSTM] Using device: {DEVICE}")

    def _make_sequences(self, data):
        X, y = [], []
        for i in range(len(data) - self.seq_len):
            X.append(data[i:i + self.seq_len])
            y.append(data[i + self.seq_len])
        return np.array(X), np.array(y)

    def train(self, df, epochs=60):
        print(f"[LSTM] Training on {DEVICE}...")
        # Use first district as training data (patterns are shared)
        district_data = df[df["district_id"] == "almaly"].sort_values("timestamp")
        values = district_data[self.features].values.astype(np.float32)

        scaled = self.scaler.fit_transform(values)
        X, y = self._make_sequences(scaled)

        X_tensor = torch.FloatTensor(X).to(DEVICE)
        y_tensor = torch.FloatTensor(y).to(DEVICE)

        self.model = LSTMNet(
            input_size=len(self.features),
            hidden_size=128,
            num_layers=2,
            output_size=len(self.features)
        ).to(DEVICE)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.MSELoss()
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

        self.model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            output = self.model(X_tensor)
            loss = criterion(output, y_tensor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch [{epoch+1}/{epochs}] Loss: {loss.item():.6f}")

        os.makedirs("saved_models", exist_ok=True)
        torch.save(self.model.state_dict(), MODEL_PATH)
        with open(LSTM_SCALER_PATH, "wb") as f:
            pickle.dump(self.scaler, f)
        self.trained = True
        print("[LSTM] Training complete. Model saved.")

    def load(self):
        if os.path.exists(MODEL_PATH) and os.path.exists(LSTM_SCALER_PATH):
            self.model = LSTMNet(
                input_size=len(self.features),
                hidden_size=128,
                num_layers=2,
                output_size=len(self.features)
            ).to(DEVICE)
            self.model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
            self.model.eval()
            with open(LSTM_SCALER_PATH, "rb") as f:
                self.scaler = pickle.load(f)
            self.trained = True
            print("[LSTM] Model loaded from disk.")
            return True
        return False

    def forecast(self, df, district_id="almaly"):
        """Forecast next 24 hours for a district"""
        if not self.trained:
            return []

        district_data = df[df["district_id"] == district_id].sort_values("timestamp")
        if len(district_data) < self.seq_len:
            return []

        values = district_data[self.features].values[-self.seq_len:].astype(np.float32)
        scaled = self.scaler.transform(values)

        self.model.eval()
        predictions = []
        current_seq = torch.FloatTensor(scaled).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            for _ in range(self.forecast_hours):
                pred = self.model(current_seq)
                pred_np = pred.cpu().numpy()
                predictions.append(pred_np[0])
                # Slide window
                new_step = torch.FloatTensor(pred_np).unsqueeze(0).to(DEVICE)
                current_seq = torch.cat([current_seq[:, 1:, :], new_step], dim=1)

        predictions = np.array(predictions)
        predictions_inv = self.scaler.inverse_transform(predictions)

        from datetime import datetime, timedelta
        now = datetime.now()
        result = []
        for i, pred in enumerate(predictions_inv):
            result.append({
                "hour": i + 1,
                "timestamp": (now + timedelta(hours=i + 1)).strftime("%H:%M"),
                "traffic_load": round(float(np.clip(pred[0], 0, 100)), 1),
                "speed_kmh": round(float(np.clip(pred[1], 0, 120)), 1),
                "aqi": round(float(np.clip(pred[2], 0, 300)), 1),
                "co2": round(float(np.clip(pred[3], 100, 500)), 1),
                "pm25": round(float(np.clip(pred[4], 0, 150)), 1),
            })
        return result
