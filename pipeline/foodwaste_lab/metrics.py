"""Evaluation machinery: regression metrics, bootstrap CIs, paired
significance tests, waste-risk classification (confusion matrix,
precision/recall/F1, cost-weighted accuracy) and the novel WACE metric.
"""
import math

from .rng import mulberry32, mean, pstdev, sample_std, percentile, norm_cdf

# ── WACE constants (declared, adjustable; see METHODOLOGY.md) ──────────────
KG_PER_SERVING = 0.18      # kg of surplus food per over-predicted serving
FOOD_COST = 120            # ₹ / kg (institutional mixed-meal average)
CO2E_PER_KG = 2.5          # kg CO₂e per kg food (FAO food-footprint range)
CO2_PRICE = 6              # ₹ / kg CO₂e (India carbon-market order of magnitude)
DISPOSAL = 5               # ₹ / kg waste handling
WATER_L_PER_KG = 1000      # embedded litres of water per kg mixed cooked food
UNDER_COST = 30            # ₹ per unmet serving (lost service value / goodwill)
OVER_COST_PER_KG = FOOD_COST + CO2E_PER_KG * CO2_PRICE + DISPOSAL  # ₹140/kg

# Misclassification cost matrix (row = actual, col = predicted) L/M/H.
# Missing a High-waste day (pred Low) costs 10; over-caution costs ≤ 2.
COST_MATRIX = [[0, 1, 2],
               [3, 0, 1.5],
               [10, 4, 0]]


def eval_preds(preds, y):
    errs = [p - yv for p, yv in zip(preds, y)]
    abs_e = [abs(e) for e in errs]
    mae = mean(abs_e)
    rmse = math.sqrt(mean([e * e for e in errs]))
    ym = mean(y)
    ss_t = sum((v - ym) ** 2 for v in y)
    ss_r = sum(e * e for e in errs)
    r2 = 1 - ss_r / ss_t
    mape = mean([abs_e[i] / max(1, y[i]) for i in range(len(y))]) * 100
    return {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape, "errs": errs}


def bootstrap_mape_ci(errs, actual, B=1000, seed=7):
    rng = mulberry32(seed)
    n = len(errs)
    mapes = []
    for _ in range(B):
        s = 0.0
        for _ in range(n):
            j = int(rng() * n)
            s += abs(errs[j]) / max(1, actual[j])
        mapes.append(s / n * 100)
    return percentile(mapes, 2.5), percentile(mapes, 97.5)


def paired_test(abs_a, abs_b):
    """Paired t-test on |error| differences (normal approx for p, n≈145)."""
    d = [a - b for a, b in zip(abs_a, abs_b)]
    n = len(d)
    md = mean(d)
    sd = sample_std(d)
    if sd == 0:
        return {"t": 0.0, "p": 1.0}
    t = md / (sd / math.sqrt(n))
    p = 2 * (1 - norm_cdf(abs(t)))
    return {"t": t, "p": p}


def class_thresholds(train_days):
    """Tercile thresholds of actual waste — training period only (no leakage)."""
    tw = [d["traditional_waste"] for d in train_days]
    return [percentile(tw, 100 / 3), percentile(tw, 200 / 3)]


def waste_ratio(train_days):
    return mean([d["traditional_waste"] / d["demand"] for d in train_days])


def class_of(w, thresholds):
    if w <= thresholds[0]:
        return 0
    if w <= thresholds[1]:
        return 1
    return 2


def confusion_and_metrics(actual_cls, pred_cls):
    cm = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    for a, p in zip(actual_cls, pred_cls):
        cm[a][p] += 1
    per_class = []
    for c in range(3):
        tp = cm[c][c]
        col = sum(cm[r][c] for r in range(3))
        row = sum(cm[c])
        prec = tp / col if col else 0.0
        rec = tp / row if row else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class.append({"precision": prec, "recall": rec, "f1": f1, "support": row})
    n = len(actual_cls)
    acc = sum(cm[c][c] for c in range(3)) / n
    macro_f1 = mean([c["f1"] for c in per_class])
    total_cost = sum(cm[i][j] * COST_MATRIX[i][j] for i in range(3) for j in range(3))
    worst_cost = sum(max(COST_MATRIX[a]) for a in actual_cls)
    cwa = 1 - total_cost / worst_cost
    worst_cell = max(((cm[i][j] * COST_MATRIX[i][j], i, j)
                      for i in range(3) for j in range(3)), key=lambda x: x[0])
    return {"cm": cm, "per_class": per_class, "accuracy": acc, "macro_f1": macro_f1,
            "mean_cost": total_cost / n, "cost_weighted_accuracy": cwa,
            "worst_cell": {"cost": worst_cell[0], "actual": worst_cell[1], "pred": worst_cell[2]}}


def wace(errs):
    """Waste-Adjusted Cost of Error — asymmetric, consequence-priced (₹/day)."""
    n = len(errs)
    over = sum(e for e in errs if e > 0)
    under = sum(-e for e in errs if e < 0)
    over_kg_day = over * KG_PER_SERVING / n
    under_serv_day = under / n
    over_cost = over_kg_day * OVER_COST_PER_KG
    under_cost = under_serv_day * UNDER_COST
    return {
        "bias": mean(errs),
        "over_kg_day": over_kg_day,
        "under_serv_day": under_serv_day,
        "over_cost_day": over_cost,
        "under_cost_day": under_cost,
        "wace_day": over_cost + under_cost,
        "co2_kg_day": over_kg_day * CO2E_PER_KG,
        "water_l_day": over_kg_day * WATER_L_PER_KG,
    }
