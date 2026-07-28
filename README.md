# FoodWaste AI Research Suite — Stage 2 of the AI-Based Food Waste Optimization Platform

**A full interactive research web platform**: not "which model is most accurate?"
but **"which model's errors cost the least — including the cost of running the model
itself?"** Frontend + Python backend + two independent implementations of the same
analysis, proven to agree.

---

## Quick start

**Double-click `START_WEBSITE.bat`** — it launches the Python server and opens
http://localhost:8000/ in your browser. That's the whole install.

(Or: `python serve.py`. Or open any page in `website/` directly as a file —
everything except the server-side widgets still works.)

## What's in here

```
research analysis/
├── START_WEBSITE.bat              ← one-click launcher (server + browser)
├── serve.py                       ← zero-dependency web server + research API
│                                     /api/run?seed=N  → re-runs the pipeline live
│                                     /api/report      → serves REPORT.md
├── website/                       ← the interactive research suite
│   ├── index.html                 ← landing page, live-trained headline stats,
│   │                                 server-side pipeline widget (any seed)
│   ├── analysis.html              ← Analysis Lab: the full Stage-2 evaluation
│   ├── wace-lab.html              ← WACE Sensitivity Lab: drag real-world prices,
│   │                                 live re-ranking, flip-point solver, tornado chart
│   ├── robustness.html            ← Multi-seed sweep: re-run all of CV in up to
│   │                                 30 synthetic universes; winner tally
│   ├── deploy-sim.html            ← Animated day-by-day kitchen deployment with
│   │                                 live ₹ / CO₂ / water / unmet counters
│   ├── engine.js                  ← shared research engine (same algorithms as Python)
│   └── site.css                   ← shared theme
├── analysis.html                  ← standalone Analysis Lab (no server needed)
├── README.md                      ← this file
├── METHODOLOGY.md                 ← every equation, constant, and design decision
├── pipeline/                      ← Python research pipeline (zero dependencies)
│   ├── run_analysis.py            ← run the full analysis: python run_analysis.py
│   ├── cross_runtime_check.py     ← proves JS and Python agree (needs node)
│   └── foodwaste_lab/             ← the package
│       ├── rng.py                 ← bit-exact Mulberry32 port + stats
│       ├── datagen.py             ← 365-day seeded dataset engine
│       ├── models.py              ← LR · Random Forest · LSTM-inspired · naive
│       ├── metrics.py             ← accuracy, bootstrap CI, t-tests, confusion, WACE
│       ├── benchmark.py           ← timing + tracemalloc memory measurement
│       ├── simulate.py            ← closed-loop propagation, ops sim, carbon audit
│       └── report.py              ← REPORT.md / metrics.json / dataset.csv writers
└── results/                       ← generated outputs (reproducible, seed 42)
    ├── REPORT.md                  ← full auto-generated analysis report
    ├── metrics.json               ← every number, machine-readable
    └── dataset.csv                ← the 365-day dataset
```

## The demo script for judges (5 minutes)

1. **Home page** — headline stats train live in the browser as the page loads.
2. **Analysis Lab** — walk the 8 tabs; every required metric with CIs and t-tests.
3. **WACE Lab** — drag the stockout penalty from ₹30 to ₹150 and watch the
   recommended model *change*; the flip-point solver names the exact price.
4. **Robustness** — run 20 universes live; watch Random Forest win the tally.
   This answers "is seed 42 cherry-picked?" before anyone asks it.
5. **Deployment Sim** — deploy RF for 60 days at 12 days/s; the cumulative-waste
   race against the traditional rule is the whole project in one animation.
6. **Backend widget** (home page) — type seed 7, hit run: the *Python* pipeline
   re-executes server-side in ~2 s and returns a new verdict. Different universe,
   same conclusion.

## Other ways to run

- **Standalone dashboard**: double-click `analysis.html` (no server needed).
- **Pipeline**: `cd pipeline && python run_analysis.py` (Python 3.9+, no packages).
- **Cross-runtime proof**: `python pipeline/cross_runtime_check.py` (needs Node.js).

## Required analysis coverage → where to find it

| Requirement | Dashboard tab | Report section |
|---|---|---|
| Model accuracy | 1 · Accuracy (walk-forward CV) | §1 |
| Model precision and recall | 2 · Precision/Recall/Confusion | §2 |
| Confusion matrix | 2 (per-model, cost-annotated) | §2 |
| Prediction accuracy | 1 (100 − MAPE column) | §1 |
| Model computation cost | 4 · Computation Cost | §4 |
| Time & space complexity | 4 (theory + measured, side by side) | §4 |
| Final comparative analysis | 7 · Final Verdict | §7 |

## What makes this analysis unique (the judge pitch)

1. **WACE — Waste-Adjusted Cost of Error.** A novel metric that prices forecast errors
   asymmetrically by real-world consequence (over-prediction → waste: food + CO₂ +
   disposal at ₹140/kg; under-prediction → stockouts at ₹30/serving), with an explicit
   ranking-flip test against MAPE. Standard research cannot distinguish a model that
   wastes food from one that under-serves; WACE exists to.
2. **Cost-weighted confusion matrices.** Missing a High-waste day costs 10×; over-caution
   costs 2×. Plain accuracy and cost-weighted accuracy are reported side by side.
3. **Carbon payback of the model itself.** Measured training energy vs CO₂ saved through
   waste avoided: browser-native models repay their training carbon in **microseconds**,
   vs ~5 minutes for the same architecture trained on a cloud GPU — a green-AI audit of
   a green-AI application that the food-waste literature does not perform.
4. **Closed-loop error propagation.** Models forecast 30 days recursively on their own
   predictions (digital-twin regime), exposing error compounding that one-step
   benchmarks are structurally blind to.
5. **Radical honesty as method.** A naive lag-7 control in every table, bootstrap CIs,
   paired significance tests, negative R² reported when it occurs (the LSTM-inspired
   model), "never" reported when a model doesn't pay back — and a verdict design that
   refuses to let a free-but-worse rule win by normalization artifact.
6. **Cross-runtime reproducibility proof.** The browser dashboard and the Python
   pipeline implement the same seeded algorithms; `cross_runtime_check.py` verifies
   field-level agreement on all 365 days. Reviewers can rerun everything, anywhere,
   and get the same numbers.

## Headline results (seed 42, reproducible)

- **Random Forest wins effectively everything**: pooled MAPE **7.17%** [CI 6.41–8.00],
  macro-F1 **0.594**, WACE **₹711/day**, operational waste **0.75 kg/day** (92.5% below
  the traditional prep rule) → effectiveness composite **100/100**.
- **The AI justifies itself vs the free rule**: Random Forest beats the naive lag-7
  baseline by **₹20,288/year** in error cost, at a compute cost of ~38 ms of training
  and ~10⁻⁴ g of CO₂ — payback in **≈420 µs** of operation.
- **Honest negative result**: the LSTM-inspired model (not backprop-trained) scores
  R² < 0 and macro-F1 0.30 — reported in full, demonstrating that sequence-style
  architecture without real training is worse than linear regression.
- Linear Regression is statistically indistinguishable from Random Forest on accuracy
  (p = 0.26) at 300× smaller memory — the Pareto view makes this trade-off explicit.

## Relationship to Stage 1

`analysis.html` consumes the exact same seeded 365-day data engine and model
implementations as Simulation Platform v2.0 (`index_standalone.html`), so every number
here is directly comparable with the platform's dashboards. The Python pipeline is the
"lab notebook" version of the same experiment for papers, supervisors, and reviewers.
