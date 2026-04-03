import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import requests

# ─── API KEYS ────────────────────────────────────────
OPENWEATHER_KEY = 
TWOGIS_KEY = "afb8bbf3-cae7-4e93-98ce-1f2a1fd2f687"

# ─── Districts with real Almaty coordinates ──────────
DISTRICTS = {
    "almaly": {
        "name": "Алмалинский", "lat": 43.2551, "lng": 76.9453,
        "traffic_base": 75, "aqi_base": 130,
        "roads": ["проспект Абая", "улица Панфилова"]
    },
    "bostandyk": {
        "name": "Бостандыкский", "lat": 43.2100, "lng": 76.8900,
        "traffic_base": 60, "aqi_base": 95,
        "roads": ["проспект Аль-Фараби", "улица Тимирязева"]
    },
    "medeu": {
        "name": "Медеуский", "lat": 43.2565, "lng": 76.9785,
        "traffic_base": 70, "aqi_base": 110,
        "roads": ["проспект Достык", "улица Сейфуллина"]
    },
    "zhetysu": {
        "name": "Жетысуский", "lat": 43.2950, "lng": 77.0100,
        "traffic_base": 65, "aqi_base": 155,
        "roads": ["проспект Суюнбая", "улица Рыскулова"]
    },
    "turksib": {
        "name": "Турксибский", "lat": 43.3200, "lng": 77.0500,
        "traffic_base": 55, "aqi_base": 140,
        "roads": ["Турксибская трасса", "улица Байзакова"]
    },
    "auezov": {
        "name": "Ауэзовский", "lat": 43.2500, "lng": 76.8700,
        "traffic_base": 68, "aqi_base": 125,
        "roads": ["проспект Алтынсарина", "улица Жандосова"]
    },
    "alatau": {
        "name": "Алатауский", "lat": 43.1900, "lng": 76.8200,
        "traffic_base": 45, "aqi_base": 90,
        "roads": ["улица Саина", "проспект Райымбека"]
    },
    "nauryzybai": {
        "name": "Наурызбайский", "lat": 43.1700, "lng": 76.7800,
        "traffic_base": 50, "aqi_base": 100,
        "roads": ["улица Наурызбай батыра", "трасса А-2"]
    },
}

# ─── Cache for real data ──────────────────────────────
_weather_cache = {}
_air_cache = {}
_traffic_cache = {}
_cache_time = None
CACHE_MINUTES = 5


def _cache_valid():
    if _cache_time is None:
        return False
    return (datetime.now() - _cache_time).seconds < CACHE_MINUTES * 60


def fetch_real_weather():
    """Fetch real weather + AQI for Almaty center"""
    global _weather_cache, _cache_time
    try:
        # Current weather
        url = f"https://api.openweathermap.org/data/2.5/weather?lat=43.238&lon=76.900&appid={OPENWEATHER_KEY}&units=metric"
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            data = r.json()
            _weather_cache["temp"] = data["main"]["temp"]
            _weather_cache["humidity"] = data["main"]["humidity"]
            _weather_cache["wind"] = data["wind"]["speed"]
            _weather_cache["description"] = data["weather"][0]["description"]
            print(f"[Weather] Real data: {data['main']['temp']}°C, {data['weather'][0]['description']}")
    except Exception as e:
        print(f"[Weather] API error: {e}, using defaults")
        _weather_cache = {"temp": 12, "humidity": 45, "wind": 3.5, "description": "облачно"}

    return _weather_cache


def fetch_real_air_quality(lat, lng):
    """Fetch real air quality from OpenWeatherMap Air Pollution API"""
    try:
        url = f"http://api.openweathermap.org/data/2.5/air_pollution?lat={lat}&lon={lng}&appid={OPENWEATHER_KEY}"
        r = requests.get(url, timeout=5)
        if r.status_code == 200:
            data = r.json()
            components = data["list"][0]["components"]
            aqi_index = data["list"][0]["main"]["aqi"]  # 1-5 scale
            
            # Convert OWM AQI (1-5) to standard AQI (0-300)
            aqi_map = {1: 25, 2: 75, 3: 125, 4: 175, 5: 250}
            aqi = aqi_map.get(aqi_index, 100)
            
            return {
                "aqi": aqi,
                "co2": round(components.get("co", 200) / 10, 1),  # convert μg/m³
                "pm25": round(components.get("pm2_5", 20), 1),
                "pm10": round(components.get("pm10", 30), 1),
                "no2": round(components.get("no2", 10), 1),
                "real": True
            }
    except Exception as e:
        print(f"[AirQuality] API error: {e}")
    
    return {"aqi": 100, "co2": 200, "pm25": 20, "pm10": 30, "no2": 10, "real": False}


def fetch_traffic_2gis(district_id):
    """Fetch real traffic from 2GIS for a district"""
    dist = DISTRICTS[district_id]
    try:
        # 2GIS routing API to get traffic info
        lat, lng = dist["lat"], dist["lng"]
        # Small offset for route
        lat2, lng2 = lat + 0.01, lng + 0.01
        
        url = (
            f"https://routing.api.2gis.com/routing/7.0.0/global?"
            f"key={TWOGIS_KEY}"
        )
        payload = {
            "points": [
                {"type": "stop", "x": lng, "y": lat},
                {"type": "stop", "x": lng2, "y": lat2}
            ],
            "transport": "car",
            "traffic_mode": "statistic"
        }
        r = requests.post(url, json=payload, timeout=5)
        if r.status_code == 200:
            data = r.json()
            routes = data.get("result", [{}])[0].get("routes", [{}])
            if routes:
                duration = routes[0].get("duration", 300)
                distance = routes[0].get("total_distance", 1000)
                # Calculate speed and traffic load
                speed = (distance / 1000) / (duration / 3600) if duration > 0 else 40
                speed = min(80, max(5, speed))
                traffic_load = max(10, min(100, (1 - speed / 80) * 100))
                print(f"[2GIS] {dist['name']}: speed={speed:.0f}km/h traffic={traffic_load:.0f}%")
                return {"traffic_load": round(traffic_load, 1), "speed_kmh": round(speed, 1), "real": True}
    except Exception as e:
        print(f"[2GIS] Error for {district_id}: {e}")
    
    return {"traffic_load": None, "speed_kmh": None, "real": False}


def get_time_multiplier(hour, is_weekend=False):
    if is_weekend:
        if 10 <= hour <= 14: return 1.3
        elif 17 <= hour <= 20: return 1.2
        elif 2 <= hour <= 5: return 0.3
        else: return 0.7
    else:
        if 7 <= hour <= 9: return 1.8
        elif 17 <= hour <= 19: return 1.7
        elif 12 <= hour <= 13: return 1.2
        elif 1 <= hour <= 5: return 0.25
        else: return 0.9


def generate_historical_data(hours=72):
    """Generate realistic historical data (used for ML training)"""
    records = []
    now = datetime.now()

    for h in range(hours, 0, -1):
        timestamp = now - timedelta(hours=h)
        hour = timestamp.hour
        is_weekend = timestamp.weekday() >= 5
        time_mult = get_time_multiplier(hour, is_weekend)

        for dist_id, dist_info in DISTRICTS.items():
            traffic = dist_info["traffic_base"] * time_mult
            traffic = min(100, max(5, traffic + np.random.normal(0, 5)))
            speed = max(5, 80 - (traffic * 0.7) + np.random.normal(0, 3))
            aqi_traffic_effect = (traffic - 50) * 0.4
            aqi = dist_info["aqi_base"] + aqi_traffic_effect + np.random.normal(0, 8)
            aqi = max(20, min(300, aqi))
            co2 = 180 + (traffic * 1.5) + np.random.normal(0, 15)
            co2 = max(100, min(500, co2))
            pm25 = (aqi / 4) + np.random.normal(0, 3)
            pm25 = max(5, min(150, pm25))

            is_anomaly = False
            if random.random() < 0.05:
                anomaly_type = random.choice(["traffic_spike", "aqi_spike", "both"])
                if anomaly_type in ["traffic_spike", "both"]:
                    traffic = min(100, traffic * 1.6)
                    speed = max(3, speed * 0.4)
                if anomaly_type in ["aqi_spike", "both"]:
                    aqi = min(300, aqi * 1.8)
                    co2 = min(500, co2 * 1.5)
                    pm25 = min(150, pm25 * 2)
                is_anomaly = True

            records.append({
                "timestamp": timestamp.isoformat(),
                "district_id": dist_id,
                "district_name": dist_info["name"],
                "traffic_load": round(traffic, 1),
                "speed_kmh": round(speed, 1),
                "aqi": round(aqi, 1),
                "co2": round(co2, 1),
                "pm25": round(pm25, 1),
                "is_anomaly": is_anomaly,
                "hour": hour,
                "is_weekend": is_weekend,
            })

    return pd.DataFrame(records)


def get_current_data():
    """Get current data — real API + simulation blend"""
    now = datetime.now()
    hour = now.hour
    is_weekend = now.weekday() >= 5
    time_mult = get_time_multiplier(hour, is_weekend)

    # Fetch real weather once
    weather = fetch_real_weather()
    
    # Wind affects AQI — higher wind = better air dispersion
    wind_factor = max(0.5, 1.5 - weather.get("wind", 3) * 0.1)
    # Temperature affects traffic — cold = more cars
    temp_factor = 1.1 if weather.get("temp", 15) < 5 else 1.0

    result = {}
    for dist_id, dist_info in DISTRICTS.items():
        
        # Try real air quality API
        air = fetch_real_air_quality(dist_info["lat"], dist_info["lng"])
        
        # Try real traffic from 2GIS
        traffic_real = fetch_traffic_2gis(dist_id)

        # ── Traffic ──
        if traffic_real["real"] and traffic_real["traffic_load"]:
            traffic = traffic_real["traffic_load"] * temp_factor
            speed = traffic_real["speed_kmh"]
            data_source = "2GIS (реальные)"
        else:
            traffic = dist_info["traffic_base"] * time_mult * temp_factor
            traffic = min(100, max(5, traffic + np.random.normal(0, 4)))
            speed = max(5, 80 - (traffic * 0.7) + np.random.normal(0, 2))
            data_source = "Симуляция"

        # ── Air Quality ──
        if air["real"]:
            aqi = air["aqi"] * wind_factor + np.random.normal(0, 5)
            co2 = air["co2"] + np.random.normal(0, 10)
            pm25 = air["pm25"] + np.random.normal(0, 2)
            air_source = "OpenWeatherMap (реальные)"
        else:
            aqi = dist_info["aqi_base"] + (traffic - 50) * 0.4 * wind_factor + np.random.normal(0, 6)
            co2 = 180 + (traffic * 1.5) + np.random.normal(0, 10)
            pm25 = (aqi / 4) + np.random.normal(0, 2)
            air_source = "Симуляция"

        aqi = round(max(20, min(300, aqi)), 1)
        co2 = round(max(100, min(500, co2)), 1)
        pm25 = round(max(5, min(150, pm25)), 1)
        traffic = round(min(100, max(5, traffic)), 1)
        speed = round(min(120, max(3, speed)), 1)

        def get_status(t, a):
            if t > 80 or a > 150: return "critical"
            elif t > 60 or a > 100: return "warning"
            return "normal"

        result[dist_id] = {
            "id": dist_id,
            "name": dist_info["name"],
            "lat": dist_info["lat"],
            "lng": dist_info["lng"],
            "traffic_load": traffic,
            "speed_kmh": speed,
            "aqi": aqi,
            "co2": co2,
            "pm25": pm25,
            "status": get_status(traffic, aqi),
            "timestamp": now.isoformat(),
            "weather": {
                "temp": weather.get("temp", "—"),
                "humidity": weather.get("humidity", "—"),
                "wind": weather.get("wind", "—"),
                "description": weather.get("description", "—"),
            },
            "data_sources": {
                "traffic": data_source,
                "air": air_source,
            }
        }

    return result
