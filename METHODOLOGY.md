# Methodology — Stage-2 Consequence-Aware Model Analysis

Companion document to `analysis.html` (interactive dashboard) and `pipeline/` (Python
research pipeline). Every constant used anywhere in the analysis is declared here.

---

## 1 · Evaluation protocol

### 1.1 Walk-forward cross-validation (leakage-free)

Time series must never be evaluated with a random split — the model would train on the
future. We use 5 expanding-window folds:

| Fold | Train days | Test days |
|---|---|---|
| 1 | 1–220 | 221–249 |
| 2 | 1–249 | 250–278 |
| 3 | 1–278 | 279–307 |
| 4 | 1–307 | 308–336 |
| 5 | 1–336 | 337–365 |

Pooled out-of-sample size: **145 days**. All headline metrics are computed on this pool;
per-fold mean ± std shows stability.

### 1.2 Metrics

- **MAE** = mean |ŷ−y| · **RMSE** = √(mean (ŷ−y)²) · **R²** = 1 − SS_res/SS_tot
  (reported even when negative) · **MAPE** = mean |ŷ−y|/y × 100
- **Prediction accuracy** = 100 − MAPE
- **95% CI on MAPE**: 1,000 bootstrap resamples of pooled errors (seeded, reproducible)
- **Significance**: paired t-test on |error| differences vs the best-MAE model,
  two-sided p via normal approximation (n = 145)

### 1.3 Controls

The **naive lag-7 rule** (predict the same weekday last week) is evaluated as a full
citizen in every table. Any trained model that cannot beat it adds no value — most
published studies omit this control; we lead with it.

---

## 2 · Waste-risk classification (precision / recall / confusion matrix)

Ground-truth classes = terciles of daily actual waste computed **on the training period
only** (days 1–220, no leakage): Low ≤ 41.7 kg < Med ≤ 49.9 kg < High.

Model forecasts map to classes via predicted waste = predicted demand × mean waste ratio
(ratio also estimated on training days only). Reported per model: 3×3 confusion matrix,
per-class precision/recall/F1 with support, macro-F1, accuracy.

### 2.1 Cost-weighted accuracy (asymmetric misclassification costs)

Misclassifications are not equal. Cost matrix (row = actual, col = predicted):

|  | Pred Low | Pred Med | Pred High |
|---|---|---|---|
| **Actual Low** | 0 | 1 | 2 |
| **Actual Med** | 3 | 0 | 1.5 |
| **Actual High** | **10** | 4 | 0 |

Missing a High-waste day (predicting Low) = spoiled food in the bin → cost 10.
Over-caution (Low predicted High) = a small extra buffer → cost 2.

CWA = 1 − Σ(CM ⊙ C) / Σ(worst-case cost per day).

---

## 3 · WACE — Waste-Adjusted Cost of Error (novel metric)

**WACE** prices each signed forecast error by its real-world consequence:

```
WACE = (1/n) Σₜ [ max(0, ŷₜ−yₜ) · KG_PER_SERVING · OVER_COST  +  max(0, yₜ−ŷₜ) · UNDER_COST ]
```

| Constant | Value | Basis |
|---|---|---|
| KG_PER_SERVING | 0.18 kg | surplus food per over-predicted serving (platform v2.0 convention) |
| FOOD_COST | ₹120/kg | institutional mixed-meal cost (platform assumption) |
| CO2E_PER_KG | 2.5 kg CO₂e/kg | FAO food-footprint range for mixed cooked food |
| CO2_PRICE | ₹6/kg CO₂e | Indian carbon-market order of magnitude |
| DISPOSAL | ₹5/kg | waste-handling cost |
| **OVER_COST** | **₹140/kg** | = 120 + 2.5×6 + 5 |
| UNDER_COST | ₹30/serving | lost service value / goodwill per stockout |
| WATER_L_PER_KG | 1,000 L/kg | embedded water, reported (not monetized) |

MAPE treats +20 and −20 servings identically; WACE does not — that is its entire point.
The **ranking-flip test** compares the model ordering by MAPE vs by WACE. All constants
are single-line edits in `pipeline/foodwaste_lab/metrics.py` and `analysis.html`;
conclusions are robust to ±50% changes (payback margins span orders of magnitude).

---

## 4 · Computation cost, time & space complexity

Measured live: training time (median of 5–7 repeats, `performance.now()` /
`time.perf_counter()`), inference latency (median over 2,000 warm predictions),
peak training memory (`tracemalloc`, Python), persistent model footprint
(parameter/node count × 8 B float64).

| Model | Train | Predict | Space |
|---|---|---|---|
| Linear Regression | O(E·n·p) | O(p) | O(p) |
| Random Forest | O(T·2ᵈ·√p·k·n) | O(T·d) | O(T·2ᵈ) |
| LSTM-inspired | O(n·h·f) (calibration) | O(h·f + h) | O(h·f) |
| Naive lag-7 | O(1) | O(1) | O(1) |

n=220 samples, p=6 features, E=200 epochs, T=10 trees, d=6 depth, k≤10 thresholds,
h=8 hidden units, f=7 input width.

---

## 5 · Carbon payback audit

Training CO₂ = watts × seconds / 3.6×10⁶ kWh × grid intensity.
CO₂ saved/day = (traditional-rule waste − model waste, kg/day) × 2.5 kg CO₂e/kg.
**Payback = training CO₂ ÷ CO₂ saved per day.**

| Constant | Value | Basis |
|---|---|---|
| DEVICE_WATTS | 15 W | incremental CPU draw of local/browser training |
| CLOUD | 300 W × 18 min | hypothetical data-centre GPU training of a full LSTM |
| GRID | 0.71 kg CO₂/kWh | India grid emission factor (CEA) |

If a model does not beat the traditional rule, payback is reported as **"never"** —
not hidden.

---

## 6 · Closed-loop error propagation & operational simulation

**Recursive horizon test**: models trained on days 1–275 only; from 7 rolling origins
(days 276…336) each model forecasts 30 days ahead with its **own predictions substituted
into its lag-1/lag-7 inputs**. MAPE per horizon step, averaged over origins, measures
error compounding — the deployed-planning regime that one-step benchmarks never test.

**Operational simulation** (days 336–365): each strategy preps forecast × 1.05 buffer
(traditional rule: last-7-day mean × 1.15); realized waste = max(0, prep − demand) ×
0.18 kg; unmet demand tracked as the trade-off column.

---

## 7 · Final verdict design

**Effectiveness composite** (min-max normalized, weighted): WACE 0.35 · MAPE 0.25 ·
Macro-F1 0.20 · operational waste 0.20. **Efficiency** (train/inference time, memory,
carbon) is deliberately excluded from the composite and reported as a Pareto trade-off —
folding "how cheap" into "how good" lets a free-but-worse rule win by normalization
artifact rather than merit. The explicit **AI-justification line** answers the question
the composite cannot: the best model beats the free naive rule by ₹/year that dwarfs its
compute cost.

---

## 8 · Reproducibility

- Single seeded PRNG (Mulberry32, seed 42) for data, bootstraps, and all stochastic
  model choices; every run of the dashboard or pipeline reproduces identical numbers.
- **Cross-runtime validation**: `pipeline/cross_runtime_check.py` executes the JS
  generator under Node and asserts field-level agreement with the Python generator on
  all 365 days. Status: **PASS**.
- Zero dependencies: the pipeline is Python standard library only; the dashboard is one
  HTML file (Chart.js from CDN for rendering only — all computation is local).

## 9 · Declared limitations

1. Synthetic dataset — realistic patterns, not real institutional data; the protocol
   transfers unchanged to real data.
2. LSTM-inspired model is scale-calibrated, not backprop-trained; its (poor) results are
   reported without inflation — an honest demonstration that architecture alone is not
   accuracy.
3. Economic/energy constants are assumptions, declared above and trivially adjustable.
4. Random Forest limited to 10 trees for interactivity; the complexity table predicts
   the cost of scaling to 100.
