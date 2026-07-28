"""Computation-cost measurement: wall-clock training/inference time
(median of repeats — medians resist OS jitter) and *measured* peak memory
via tracemalloc, alongside theoretical parameter counts.
"""
import time
import tracemalloc

from .rng import mulberry32, median
from .models import LinearRegression, RandomForest, LSTMSimulator

COMPLEXITY = {
    "lr":    {"train": "O(E · n · p)",            "predict": "O(p)",       "space": "O(p)"},
    "rf":    {"train": "O(T · 2^d · sqrt(p) · k · n)", "predict": "O(T · d)", "space": "O(T · 2^d)"},
    "lstm":  {"train": "O(n · h · f)  (calibration)",  "predict": "O(h·f + h)", "space": "O(h · f)"},
    "naive": {"train": "O(1)",                     "predict": "O(1)",       "space": "O(1)"},
}


def _fresh(key, r):
    if key == "lr":
        return LinearRegression()
    if key == "rf":
        return RandomForest(10, 6, mulberry32(500 + r))
    if key == "lstm":
        return LSTMSimulator(mulberry32(600 + r))
    return None


def _fit(key, model, X, y):
    if key == "lstm":
        model.calibrate(X, y)
    else:
        model.train(X, y)


def time_training(key, X, y, reps):
    if key == "naive":
        return 0.0005
    times = []
    for r in range(reps):
        model = _fresh(key, r)
        t0 = time.perf_counter()
        _fit(key, model, X, y)
        times.append((time.perf_counter() - t0) * 1000)
    return median(times)


def time_inference(key, models, test_days, feature_fn, n=2000):
    from .datagen import feature_vector
    rows = [feature_fn(d) for d in test_days]
    lag7s = [d["lag7"] for d in test_days]

    def one(i):
        j = i % len(rows)
        if key == "naive":
            return lag7s[j]
        if key == "lstm":
            return models["lstm"].predict(rows[j])
        return models[key].predict(rows[j])

    for i in range(50):          # warm-up
        one(i)
    t0 = time.perf_counter()
    for i in range(n):
        one(i)
    return (time.perf_counter() - t0) / n * 1e6   # µs / prediction


def measured_memory(key, X, y):
    """Peak allocated bytes during training, measured with tracemalloc."""
    if key == "naive":
        return 0
    tracemalloc.start()
    model = _fresh(key, 0)
    _fit(key, model, X, y)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def model_footprint(models):
    """Persistent parameter memory (float64 = 8 bytes)."""
    return {
        "lr": models["lr"].param_count() * 8,
        "rf": models["rf"].node_count() * 32,     # feature + threshold/value + 2 links
        "lstm": (models["lstm"].param_count() + 16) * 8,
        "naive": 8,
    }
