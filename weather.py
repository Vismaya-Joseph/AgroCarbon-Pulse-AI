"""
weather.py
==========
Weather integration for AgroCarbon Pulse AI.
Uses OpenWeatherMap free API — no payment needed.

Drop this file into your project folder alongside app.py.

Usage in app.py:
    from weather import get_weather, get_farm_advice
"""

import requests
from datetime import datetime


# ──────────────────────────────────────────────────────────────
# MAIN WEATHER FETCH FUNCTION
# ──────────────────────────────────────────────────────────────

def get_weather(location: str, api_key: str) -> dict | None:
    """
    Fetch current weather for a location using OpenWeatherMap API.
    
    For Kerala locations, automatically tries the nearest district headquarters
    if the exact village isn't found.

    Returns a dict with weather data, or None if fetch fails.

    Parameters:
        location : string — village/city name e.g. "Kottayam" or "Thrissur"
        api_key  : string — your OpenWeatherMap API key from secrets.toml
    """
    
    # Kerala district headquarters (all 14 districts) as fallback
    KERALA_DISTRICTS = [
        "Thiruvananthapuram", "Kollam", "Pathanamthitta", "Alappuzha",
        "Kottayam", "Idukki", "Ernakulam", "Thrissur",
        "Palakkad", "Malappuram", "Kozhikode", "Wayanad",
        "Kannur", "Kasaragod"
    ]
    
    def try_location(loc: str) -> dict | None:
        """Helper to try fetching weather for a location"""
        try:
            url = "https://api.openweathermap.org/data/2.5/weather"
            params = {
                "q":     f"{loc},Kerala,IN",
                "appid": api_key,
                "units": "metric",
                "lang":  "en",
            }
            response = requests.get(url, params=params, timeout=5)

            if response.status_code == 200:
                data = response.json()
                return {
                    "location":    data["name"],
                    "temp":        round(data["main"]["temp"], 1),
                    "feels_like":  round(data["main"]["feels_like"], 1),
                    "humidity":    data["main"]["humidity"],
                    "condition":   data["weather"][0]["main"],
                    "description": data["weather"][0]["description"],
                    "wind_speed":  round(data["wind"]["speed"] * 3.6, 1),
                    "icon":        data["weather"][0]["icon"],
                    "visibility":  data.get("visibility", 10000) // 1000,
                }
            return None
        except Exception:
            return None
    
    # Try 1: Exact location as provided
    result = try_location(location)
    if result:
        return result
    
    # Try 2: Check if location contains any district name, use that
    location_lower = location.lower()
    for district in KERALA_DISTRICTS:
        if district.lower() in location_lower:
            result = try_location(district)
            if result:
                return result
    
    # Try 3: Find nearest district by simple string matching
    # (e.g., "Pattimattam" → try Pathanamthitta, "Naduvannur" → try Kozhikode)
    location_start = location_lower[:4]  # first 4 chars
    for district in KERALA_DISTRICTS:
        if district.lower().startswith(location_start):
            result = try_location(district)
            if result:
                return result
    
    # Try 4: Default to major cities in sequence
    for fallback in ["Kochi", "Kozhikode", "Thiruvananthapuram", "Thrissur"]:
        result = try_location(fallback)
        if result:
            return result
    
    return None


# ──────────────────────────────────────────────────────────────
# FARMING ADVICE BASED ON WEATHER
# ──────────────────────────────────────────────────────────────

def get_farm_advice(weather: dict, farmer_loc: str) -> list[dict]:
    """
    Generate crop-specific farming advice based on current weather.

    Returns a list of advice dicts with keys:
        icon     — emoji
        level    — "warning" | "success" | "info"
        message  — advice string
    """
    advice = []
    condition = weather["condition"].lower()    # e.g. "rain", "clear"
    humidity  = weather["humidity"]             # 0-100%
    temp      = weather["temp"]                 # Celsius
    wind      = weather["wind_speed"]           # km/h

    # ── Rain / Thunderstorm ──────────────────────────────────
    if condition in ["rain", "drizzle", "thunderstorm"]:
        advice.append({
            "icon": "🌧️", "level": "warning",
            "message": "Heavy rain detected — Avoid Rubber tapping today. "
                       "Latex quality drops significantly when bark is wet."
        })
        advice.append({
            "icon": "🌧️", "level": "warning",
            "message": "Do not apply fertilizers today. Rain will wash nutrients "
                       "away before absorption, wasting money."
        })
        advice.append({
            "icon": "✅", "level": "success",
            "message": "Good day to transplant Banana or Tapioca seedlings — "
                       "soil moisture is ideal and transplant shock is reduced."
        })

    # ── Clear / Sunny ────────────────────────────────────────
    elif condition in ["clear", "sunny"]:
        advice.append({
            "icon": "☀️", "level": "success",
            "message": "Excellent day for Rubber tapping — dry bark gives best "
                       "latex flow. Start tapping early morning before 8 AM."
        })
        advice.append({
            "icon": "☀️", "level": "success",
            "message": "Good conditions for Black Pepper and Cardamom harvesting. "
                       "Dry weather helps with post-harvest sun drying."
        })
        if temp > 34:
            advice.append({
                "icon": "🌡️", "level": "warning",
                "message": f"Temperature is high ({temp}°C) — water your Banana "
                           "and Vegetable crops in the evening to prevent heat stress."
            })

    # ── Clouds / Overcast ────────────────────────────────────
    elif condition in ["clouds"]:
        advice.append({
            "icon": "☁️", "level": "info",
            "message": "Overcast conditions — suitable for applying pesticides "
                       "and foliar sprays. Chemicals are less likely to evaporate quickly."
        })
        advice.append({
            "icon": "☁️", "level": "success",
            "message": "Good day for field work and weeding — cooler temperatures "
                       "make outdoor labor more comfortable."
        })

    # ── Mist / Fog ───────────────────────────────────────────
    elif condition in ["mist", "fog", "haze", "smoke"]:
        advice.append({
            "icon": "🌫️", "level": "warning",
            "message": "Mist/fog increases risk of fungal diseases on Pepper and "
                       "Cardamom. Check plants for powdery mildew."
        })
        advice.append({
            "icon": "🌫️", "level": "info",
            "message": "Visibility is low — avoid transport of perishable produce "
                       "like Vegetables until conditions improve."
        })

    # ── High Humidity (always check regardless of condition) ──
    if humidity > 85:
        advice.append({
            "icon": "💧", "level": "warning",
            "message": f"Very high humidity ({humidity}%) — high risk of fungal "
                       "infection on Coconut and Arecanut. Consider preventive spraying."
        })

    # ── Low Humidity ─────────────────────────────────────────
    if humidity < 40:
        advice.append({
            "icon": "🏜️", "level": "warning",
            "message": f"Low humidity ({humidity}%) — Cardamom plants are sensitive "
                       "to dry conditions. Ensure adequate irrigation today."
        })

    # ── Strong Wind ──────────────────────────────────────────
    if wind > 30:
        advice.append({
            "icon": "💨", "level": "warning",
            "message": f"Strong winds ({wind} km/h) — avoid spraying pesticides "
                       "or fertilizers. Secure young Banana plants if possible."
        })

    # ── Ideal conditions fallback ────────────────────────────
    if not advice:
        advice.append({
            "icon": "🌿", "level": "success",
            "message": "Weather conditions look favorable for general farm work today."
        })

    return advice


# ──────────────────────────────────────────────────────────────
# WEATHER EMOJI HELPER
# ──────────────────────────────────────────────────────────────

def weather_emoji(condition: str) -> str:
    """Return a display emoji for the weather condition."""
    mapping = {
        "clear":        "☀️",
        "sunny":        "☀️",
        "clouds":       "⛅",
        "rain":         "🌧️",
        "drizzle":      "🌦️",
        "thunderstorm": "⛈️",
        "snow":         "❄️",
        "mist":         "🌫️",
        "fog":          "🌫️",
        "haze":         "🌫️",
        "smoke":        "🌫️",
    }
    return mapping.get(condition.lower(), "🌤️")
