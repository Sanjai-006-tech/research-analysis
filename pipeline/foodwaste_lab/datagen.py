"""365-day synthetic institutional food-service dataset.

Identical logic (and identical PRNG consumption order) to the browser
platform: weekly seasonality, monthly seasonality, weather modifier,
holiday spikes, Gaussian noise, lag features.
"""
import datetime
import math

from .rng import mulberry32, gaussian, js_round, clamp

DATA_DAYS = 365
BASE_DEMAND = 320
WEEKLY_MULT = [0.85, 0.90, 0.95, 1.00, 1.10, 1.30, 1.15]  # Mon..Sun
MONTHLY_MULT = [1.05, 0.98, 0.92, 0.88, 0.85, 0.82, 0.84, 0.88, 0.92, 0.98, 1.08, 1.12]
HOLIDAYS = {0, 25, 46, 74, 120, 150, 182, 210, 258, 300, 320, 345, 355, 364}

FEATURE_NAMES = ["day_of_week", "weather", "occupancy/600", "holiday", "lag1/500", "lag7/500"]


def generate_dataset(seed=42):
    rng = mulberry32(seed)
    data = []
    start = datetime.date(2025, 1, 1)
    for i in range(DATA_DAYS):
        date = start + datetime.timedelta(days=i)
        dow = date.weekday()          # Monday = 0 (matches the JS conversion)
        month = date.month - 1
        month_frac = (i % 365) / 365
        base_sunny = 5 + 3 * math.sin(2 * math.pi * (month_frac - 0.25))
        weather = clamp(js_round(base_sunny + gaussian(rng, 0, 1.2)), 0, 10)
        holiday = 1 if i in HOLIDAYS else 0
        weather_mod = 0.82 + weather * 0.036
        holiday_mod = 1.35 if holiday else 1.0
        occupancy = clamp(js_round(BASE_DEMAND * WEEKLY_MULT[dow] * (0.85 + rng() * 0.3)), 50, 600)
        demand = max(50, js_round(
            BASE_DEMAND * WEEKLY_MULT[dow] * MONTHLY_MULT[month]
            * weather_mod * holiday_mod + gaussian(rng, 0, 12)))
        tr_waste = max(2.0, demand * (0.12 + rng() * 0.06))
        data.append({
            "day": i, "date": date.isoformat(), "dow": dow, "month": month,
            "weather": weather, "holiday": holiday, "occupancy": occupancy,
            "demand": demand, "traditional_waste": round(tr_waste, 1),
        })
    for i, d in enumerate(data):
        d["lag1"] = data[i - 1]["demand"] if i > 0 else d["demand"]
        d["lag7"] = data[i - 7]["demand"] if i >= 7 else d["demand"]
    return data


def feature_vector(d):
    return [d["dow"], d["weather"], d["occupancy"] / 600, d["holiday"],
            d["lag1"] / 500, d["lag7"] / 500]
