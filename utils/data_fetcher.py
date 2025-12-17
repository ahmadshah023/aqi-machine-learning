import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Tuple
import os

class AQIDataFetcher:
    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.environ.get("AQI_API_KEY")
        self.base_url = "https://api.openweathermap.org/data/2.5"
    
    def fetch_current_aqi(self, lat: float, lon: float) -> dict:
        if not self.api_key:
            return self._generate_synthetic_current(lat, lon)
        
        url = f"{self.base_url}/air_pollution"
        params = {"lat": lat, "lon": lon, "appid": self.api_key}
        
        try:
            response = requests.get(url, params=params, timeout=10)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"API fetch failed: {e}. Using synthetic data.")
            return self._generate_synthetic_current(lat, lon)
    
    def fetch_historical_aqi(self, lat: float, lon: float, 
                             start_date: datetime, end_date: datetime) -> pd.DataFrame:
        if not self.api_key:
            return self._generate_synthetic_historical(start_date, end_date, lat, lon)
        
        url = f"{self.base_url}/air_pollution/history"
        start_ts = int(start_date.timestamp())
        end_ts = int(end_date.timestamp())
        
        params = {
            "lat": lat, "lon": lon,
            "start": start_ts, "end": end_ts,
            "appid": self.api_key
        }
        
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
            return self._parse_historical_response(data)
        except Exception as e:
            print(f"Historical fetch failed: {e}. Using synthetic data.")
            return self._generate_synthetic_historical(start_date, end_date, lat, lon)
    
    def _parse_historical_response(self, data: dict) -> pd.DataFrame:
        records = []
        for item in data.get("list", []):
            record = {
                "timestamp": datetime.fromtimestamp(item["dt"]),
                "aqi": item["main"]["aqi"],
                "co": item["components"].get("co", 0),
                "no": item["components"].get("no", 0),
                "no2": item["components"].get("no2", 0),
                "o3": item["components"].get("o3", 0),
                "so2": item["components"].get("so2", 0),
                "pm2_5": item["components"].get("pm2_5", 0),
                "pm10": item["components"].get("pm10", 0),
                "nh3": item["components"].get("nh3", 0)
            }
            records.append(record)
        return pd.DataFrame(records)
    
    def _generate_synthetic_current(self, lat: float, lon: float) -> dict:
        np.random.seed(int(datetime.now().timestamp()) % 1000)
        base_aqi = 50 + np.random.randn() * 20
        
        return {
            "coord": {"lat": lat, "lon": lon},
            "list": [{
                "dt": int(datetime.now().timestamp()),
                "main": {"aqi": int(np.clip(base_aqi / 50, 1, 5))},
                "components": {
                    "co": max(0, 200 + np.random.randn() * 50),
                    "no": max(0, 5 + np.random.randn() * 2),
                    "no2": max(0, 20 + np.random.randn() * 10),
                    "o3": max(0, 60 + np.random.randn() * 20),
                    "so2": max(0, 5 + np.random.randn() * 2),
                    "pm2_5": max(0, base_aqi),
                    "pm10": max(0, base_aqi * 1.5),
                    "nh3": max(0, 2 + np.random.randn())
                }
            }]
        }
    
    def _generate_synthetic_historical(self, start_date: datetime, end_date: datetime,
                                        lat: float = 40.7128, lon: float = -74.0060) -> pd.DataFrame:
        np.random.seed(42)
        
        hours = int((end_date - start_date).total_seconds() / 3600)
        timestamps = [start_date + timedelta(hours=i) for i in range(hours)]
        
        n = len(timestamps)
        
        trend = np.linspace(0, 10, n)
        seasonal_daily = 15 * np.sin(2 * np.pi * np.arange(n) / 24)
        seasonal_weekly = 10 * np.sin(2 * np.pi * np.arange(n) / (24 * 7))
        noise = np.random.randn(n) * 10
        
        base_pm25 = 35 + trend + seasonal_daily + seasonal_weekly + noise
        base_pm25 = np.clip(base_pm25, 5, 200)
        
        df = pd.DataFrame({
            "timestamp": timestamps,
            "pm2_5": base_pm25,
            "pm10": base_pm25 * (1.4 + np.random.randn(n) * 0.1),
            "o3": np.clip(50 + seasonal_daily * 2 + np.random.randn(n) * 15, 10, 150),
            "no2": np.clip(25 + np.random.randn(n) * 10, 5, 80),
            "so2": np.clip(8 + np.random.randn(n) * 3, 1, 30),
            "co": np.clip(300 + np.random.randn(n) * 50, 100, 600),
            "no": np.clip(10 + np.random.randn(n) * 5, 1, 50),
            "nh3": np.clip(5 + np.random.randn(n) * 2, 0.5, 15),
            "latitude": lat,
            "longitude": lon
        })
        
        df["aqi"] = self._calculate_aqi(df["pm2_5"].values)
        df["aqi_category"] = df["aqi"].apply(self._get_aqi_category)
        
        df["hour"] = df["timestamp"].dt.hour
        df["day_of_week"] = df["timestamp"].dt.dayofweek
        df["month"] = df["timestamp"].dt.month
        df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
        
        return df
    
    def _calculate_aqi(self, pm25: np.ndarray) -> np.ndarray:
        breakpoints = [
            (0, 12.0, 0, 50),
            (12.1, 35.4, 51, 100),
            (35.5, 55.4, 101, 150),
            (55.5, 150.4, 151, 200),
            (150.5, 250.4, 201, 300),
            (250.5, 500.4, 301, 500)
        ]
        
        aqi = np.zeros_like(pm25)
        for i, val in enumerate(pm25):
            for bp_lo, bp_hi, aqi_lo, aqi_hi in breakpoints:
                if bp_lo <= val <= bp_hi:
                    aqi[i] = ((aqi_hi - aqi_lo) / (bp_hi - bp_lo)) * (val - bp_lo) + aqi_lo
                    break
            else:
                aqi[i] = 500 if val > 500 else 0
        
        return aqi.astype(int)
    
    def _get_aqi_category(self, aqi: int) -> str:
        if aqi <= 50:
            return "Good"
        elif aqi <= 100:
            return "Moderate"
        elif aqi <= 150:
            return "Unhealthy for Sensitive Groups"
        elif aqi <= 200:
            return "Unhealthy"
        elif aqi <= 300:
            return "Very Unhealthy"
        else:
            return "Hazardous"


def fetch_weather_data(lat: float, lon: float, api_key: str = None) -> dict:
    api_key = api_key or os.environ.get("OPENWEATHER_API_KEY")
    
    if not api_key:
        np.random.seed(int(datetime.now().timestamp()) % 1000)
        return {
            "temperature": 20 + np.random.randn() * 10,
            "humidity": 60 + np.random.randn() * 20,
            "pressure": 1013 + np.random.randn() * 10,
            "wind_speed": 5 + np.random.randn() * 3,
            "wind_direction": np.random.randint(0, 360)
        }
    
    url = f"https://api.openweathermap.org/data/2.5/weather"
    params = {"lat": lat, "lon": lon, "appid": api_key, "units": "metric"}
    
    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        return {
            "temperature": data["main"]["temp"],
            "humidity": data["main"]["humidity"],
            "pressure": data["main"]["pressure"],
            "wind_speed": data["wind"]["speed"],
            "wind_direction": data["wind"].get("deg", 0)
        }
    except Exception as e:
        print(f"Weather fetch failed: {e}")
        return {}
