from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.generator import generate_historical_data, get_current_data, DISTRICTS
from models.anomaly import AnomalyDetector
from models.lstm_forecast import LSTMForecaster
from models.ai_analyst import analyze

app = Flask(__name__, static_folder="static")
CORS(app)

# Global model instances
anomaly_detector = AnomalyDetector()
lstm_forecaster = LSTMForecaster()
historical_df = None

def initialize_models():
    global historical_df
    print("\n" + "="*50)
    print("  Smart City Dashboard — Initializing AI Models")
    print("="*50)

    print("\n[1/4] Generating historical data (72 hours)...")
    historical_df = generate_historical_data(hours=72)
    print(f"       Generated {len(historical_df)} records across {len(DISTRICTS)} districts")

    print("\n[2/4] Loading or training Isolation Forest...")
    if not anomaly_detector.load():
        anomaly_detector.train(historical_df)

    print("\n[3/4] Loading or training LSTM forecaster...")
    if not lstm_forecaster.load():
        lstm_forecaster.train(historical_df, epochs=60)

    print("\n[4/4] All models ready!")
    print("="*50)
    print("  Dashboard: http://localhost:5000")
    print("="*50 + "\n")

# ─── API Routes ───────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@app.route("/api/data")
def api_data():
    """Current data for all districts"""
    data = get_current_data()
    return jsonify({"status": "ok", "districts": data})

@app.route("/api/anomalies")
def api_anomalies():
    """Anomaly detection results"""
    current = get_current_data()
    anomalies = anomaly_detector.predict_batch(current)
    
    anomaly_list = []
    for dist_id, result in anomalies.items():
        if result["is_anomaly"]:
            anomaly_list.append({
                "district_id": dist_id,
                "district_name": DISTRICTS[dist_id]["name"],
                **result
            })
    
    return jsonify({
        "status": "ok",
        "anomaly_count": len(anomaly_list),
        "anomalies": anomaly_list,
        "all_districts": anomalies
    })

@app.route("/api/forecast")
def api_forecast():
    """LSTM forecast for next 24 hours"""
    forecasts = {}
    for dist_id in DISTRICTS:
        forecast = lstm_forecaster.forecast(historical_df, district_id=dist_id)
        if not forecast:
            # fallback for districts with less data
            forecast = lstm_forecaster.forecast(historical_df, district_id="almaly")
        forecasts[dist_id] = forecast[:24]
    
    return jsonify({"status": "ok", "forecasts": forecasts})

@app.route("/api/recommendations")
def api_recommendations():
    """AI-generated recommendations"""
    current = get_current_data()
    anomalies = anomaly_detector.predict_batch(current)
    forecast = lstm_forecaster.forecast(historical_df, "almaly")
    analysis = analyze(current, anomalies, forecast)
    return jsonify({"status": "ok", "analysis": analysis})

@app.route("/api/district/<district_id>")
def api_district(district_id):
    """Detailed data for a specific district"""
    current = get_current_data()
    if district_id not in current:
        return jsonify({"error": "District not found"}), 404
    
    anomaly = anomaly_detector.predict(current[district_id])
    forecast = lstm_forecaster.forecast(historical_df, district_id)
    
    # Historical data for charts (last 24 hours)
    history = historical_df[historical_df["district_id"] == district_id].tail(24)
    history_list = history[["timestamp", "traffic_load", "speed_kmh", "aqi", "co2", "pm25"]].to_dict("records")
    
    return jsonify({
        "status": "ok",
        "district": current[district_id],
        "anomaly": anomaly,
        "forecast": forecast[:12],
        "history": history_list
    })

@app.route("/api/status")
def api_status():
    """Overall city status"""
    current = get_current_data()
    anomalies = anomaly_detector.predict_batch(current)
    
    critical = sum(1 for d in current.values() if d["status"] == "critical")
    warning = sum(1 for d in current.values() if d["status"] == "warning")
    anomaly_count = sum(1 for a in anomalies.values() if a["is_anomaly"])
    
    if critical > 0:
        overall = "critical"
    elif warning > 1:
        overall = "warning"
    else:
        overall = "normal"
    
    return jsonify({
        "status": "ok",
        "overall": overall,
        "critical_districts": critical,
        "warning_districts": warning,
        "normal_districts": len(current) - critical - warning,
        "anomalies_detected": anomaly_count,
    })

@app.route("/api/history/<district_id>")
def api_history(district_id):
    """Historical time series for charts"""
    history = historical_df[historical_df["district_id"] == district_id].tail(48)
    records = history[["timestamp", "traffic_load", "aqi", "co2", "pm25", "speed_kmh", "is_anomaly"]].to_dict("records")
    return jsonify({"status": "ok", "history": records})

if __name__ == "__main__":
    initialize_models()
    app.run(debug=False, host="0.0.0.0", port=5000)
