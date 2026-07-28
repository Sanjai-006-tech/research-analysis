"""Closed-loop error propagation, 30-day operational simulation, and the
carbon-payback audit of the models themselves.
"""
from .rng import mean
from .datagen import feature_vector
from .metrics import KG_PER_SERVING, CO2E_PER_KG

DEVICE_WATTS = 15            # incremental CPU draw of in-browser/CPU training
GRID_KG_PER_KWH = 0.71       # India grid intensity (CEA), kg CO₂ / kWh
CLOUD_WATTS = 300            # hypothetical data-centre GPU
CLOUD_TRAIN_SEC = 18 * 60    # 18-minute full LSTM training claim


def _predict(key, models, x, lag7):
    if key == "naive":
        return lag7
    if key == "lstm":
        return models["lstm"].predict(x)
    return models[key].predict(x)


def recursive_horizon(models, dataset, origins, horizon=30):
    """Feed each model its own predictions as lag inputs — error compounding.
    Returns {model: [MAPE% at horizon 1..30 averaged over origins]}."""
    out = {}
    for key in ("lr", "rf", "lstm", "naive"):
        ape_sum = [0.0] * horizon
        for origin in origins:
            sim = [d["demand"] for d in dataset]
            for h in range(horizon):
                t = origin + h
                d = dataset[t]
                lag1, lag7 = sim[t - 1], sim[t - 7]
                x = [d["dow"], d["weather"], d["occupancy"] / 600, d["holiday"],
                     lag1 / 500, lag7 / 500]
                pred = _predict(key, models, x, lag7)
                sim[t] = pred                       # the closed loop
                ape_sum[h] += abs(pred - d["demand"]) / d["demand"]
        out[key] = [s / len(origins) * 100 for s in ape_sum]
    return out


def operational_sim(models, dataset, start=335, days=30):
    """Deploy each strategy for `days` days: prep from forecast + buffer,
    measure realized waste (kg) and unmet demand (servings).

    Traditional rule: mean of last 7 actual days × 1.15 buffer.
    AI strategies:    one-step forecast × 1.05 buffer.
    """
    strategies = ["trad", "lr", "rf", "lstm", "naive"]
    op = {s: {"waste": 0.0, "unmet": 0.0, "cum_waste": []} for s in strategies}
    for i in range(days):
        t = start + i
        d = dataset[t]
        for s in strategies:
            if s == "trad":
                prev7 = [dataset[t - k]["demand"] for k in range(1, 8)]
                prep = mean(prev7) * 1.15
            else:
                prep = _predict(s, models, feature_vector(d), d["lag7"]) * 1.05
            waste_kg = max(0.0, prep - d["demand"]) * KG_PER_SERVING
            op[s]["waste"] += waste_kg
            op[s]["unmet"] += max(0.0, d["demand"] - prep)
            op[s]["cum_waste"].append(round(op[s]["waste"], 2))
    for s in strategies:
        op[s]["waste_per_day"] = op[s]["waste"] / days
    return op


def carbon_audit(train_ms, op):
    """Training CO₂ vs CO₂ saved through waste avoided (vs traditional rule)."""
    trad = op["trad"]["waste_per_day"]
    out = {}
    for key in ("lr", "rf", "lstm"):
        train_sec = train_ms[key] / 1000
        kwh = DEVICE_WATTS * train_sec / 3.6e6
        train_co2_g = kwh * GRID_KG_PER_KWH * 1000
        saved_kg_day = trad - op[key]["waste_per_day"]
        saved_co2_g_day = saved_kg_day * CO2E_PER_KG * 1000
        payback_sec = (train_co2_g / saved_co2_g_day * 86400
                       if saved_co2_g_day > 0 else float("inf"))
        net_year_kg = ((saved_co2_g_day * 365 - train_co2_g) / 1000
                       if saved_co2_g_day > 0 else -train_co2_g / 1000)
        out[key] = {"train_j": DEVICE_WATTS * train_sec, "train_co2_g": train_co2_g,
                    "saved_kg_day": saved_kg_day, "saved_co2_g_day": saved_co2_g_day,
                    "payback_sec": payback_sec, "net_year_kg": net_year_kg}
    # hypothetical cloud-trained LSTM
    cloud_kwh = CLOUD_WATTS * CLOUD_TRAIN_SEC / 3.6e6
    cloud_co2_g = cloud_kwh * GRID_KG_PER_KWH * 1000
    lstm_saved = out["lstm"]["saved_co2_g_day"]
    out["cloud_lstm"] = {
        "train_j": CLOUD_WATTS * CLOUD_TRAIN_SEC, "train_co2_g": cloud_co2_g,
        "saved_kg_day": out["lstm"]["saved_kg_day"], "saved_co2_g_day": lstm_saved,
        "payback_sec": (cloud_co2_g / lstm_saved * 86400 if lstm_saved > 0 else float("inf")),
        "net_year_kg": ((lstm_saved * 365 - cloud_co2_g) / 1000 if lstm_saved > 0
                        else -cloud_co2_g / 1000)}
    return out
