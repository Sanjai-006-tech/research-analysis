#!/usr/bin/env python3
"""Stage-2 research analysis pipeline — orchestrator.

Runs the complete consequence-aware model analysis and writes
  results/dataset.csv     the 365-day dataset (seed 42)
  results/metrics.json    every computed number, machine-readable
  results/REPORT.md       the full auto-generated analysis report

Usage:  python run_analysis.py [--seed 42] [--out ../results]
Zero dependencies — Python 3.9+ standard library only.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from foodwaste_lab.rng import mean, pstdev, mulberry32
from foodwaste_lab.datagen import generate_dataset, feature_vector, DATA_DAYS
from foodwaste_lab.models import LinearRegression, RandomForest, LSTMSimulator
from foodwaste_lab import metrics as M
from foodwaste_lab import benchmark as B
from foodwaste_lab import simulate as S
from foodwaste_lab.report import write_dataset_csv, write_metrics_json, write_report_md

MODEL_KEYS = ["lr", "rf", "lstm", "naive"]


def train_set(train_days, seed_base):
    X = [feature_vector(d) for d in train_days]
    y = [d["demand"] for d in train_days]
    lr = LinearRegression(); lr.train(X, y)
    rf = RandomForest(10, 6, mulberry32(1000 + seed_base)); rf.train(X, y)
    lstm = LSTMSimulator(mulberry32(2000 + seed_base)); lstm.calibrate(X, y)
    return {"lr": lr, "rf": rf, "lstm": lstm}


def predict_one(key, models, d):
    if key == "naive":
        return d["lag7"]
    if key == "lstm":
        return models["lstm"].predict(feature_vector(d))
    return models[key].predict(feature_vector(d))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent.parent / "results")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()

    def stage(name):
        print(f"[{time.perf_counter() - t_start:6.2f}s] {name}")

    R = {"seed": args.seed}

    # ── Stage 0: dataset ────────────────────────────────────────────────
    stage("Generating 365-day dataset (seeded, bit-identical to browser)")
    dataset = generate_dataset(args.seed)
    write_dataset_csv(out / "dataset.csv", dataset)

    # ── Stage 1: walk-forward CV ────────────────────────────────────────
    stage("Walk-forward cross-validation: 5 folds x 4 models")
    fold_starts = [220, 249, 278, 307, 336]
    R["fold_metrics"] = {k: [] for k in MODEL_KEYS}
    pooled_preds = {k: [] for k in MODEL_KEYS}
    pooled_actual, pooled_days = [], []
    for fi, start in enumerate(fold_starts):
        models = train_set(dataset[:start], fi)
        test_days = dataset[start:start + 29]
        y = [d["demand"] for d in test_days]
        for k in MODEL_KEYS:
            preds = [predict_one(k, models, d) for d in test_days]
            R["fold_metrics"][k].append(M.eval_preds(preds, y))
            pooled_preds[k].extend(preds)
        pooled_actual.extend(y)
        pooled_days.extend(test_days)

    R["pooled_eval"] = {k: M.eval_preds(pooled_preds[k], pooled_actual) for k in MODEL_KEYS}
    R["ci"] = {k: list(M.bootstrap_mape_ci(R["pooled_eval"][k]["errs"], pooled_actual))
               for k in MODEL_KEYS}
    R["best_by_mae"] = min(MODEL_KEYS, key=lambda k: R["pooled_eval"][k]["mae"])
    best_abs = [abs(e) for e in R["pooled_eval"][R["best_by_mae"]]["errs"]]
    R["sig"] = {k: (None if k == R["best_by_mae"] else
                    M.paired_test([abs(e) for e in R["pooled_eval"][k]["errs"]], best_abs))
                for k in MODEL_KEYS}

    # ── Stage 2: classification ─────────────────────────────────────────
    stage("Waste-risk classification: confusion matrices, P/R/F1, cost-weighted accuracy")
    train_ref = dataset[:220]
    R["thresholds"] = M.class_thresholds(train_ref)
    ratio = M.waste_ratio(train_ref)
    actual_cls = [M.class_of(d["traditional_waste"], R["thresholds"]) for d in pooled_days]
    R["cls"] = {}
    for k in MODEL_KEYS:
        pred_cls = [M.class_of(p * ratio, R["thresholds"]) for p in pooled_preds[k]]
        R["cls"][k] = M.confusion_and_metrics(actual_cls, pred_cls)
    R["best_by_f1"] = max(MODEL_KEYS, key=lambda k: R["cls"][k]["macro_f1"])

    # ── Stage 3: WACE ───────────────────────────────────────────────────
    stage("WACE asymmetric consequence costing")
    R["wace"] = {k: M.wace(R["pooled_eval"][k]["errs"]) for k in MODEL_KEYS}
    R["rank_mape"] = sorted(MODEL_KEYS, key=lambda k: R["pooled_eval"][k]["mape"])
    R["rank_wace"] = sorted(MODEL_KEYS, key=lambda k: R["wace"][k]["wace_day"])
    R["flip"] = R["rank_mape"][0] != R["rank_wace"][0]
    R["order_changed"] = R["rank_mape"] != R["rank_wace"]

    # ── Stage 4: computation benchmarks ─────────────────────────────────
    stage("Compute benchmarks: training/inference time, tracemalloc memory")
    bench_days = dataset[:220]
    X = [feature_vector(d) for d in bench_days]
    y = [d["demand"] for d in bench_days]
    R["train_ms"] = {"lr": B.time_training("lr", X, y, 7),
                     "rf": B.time_training("rf", X, y, 5),
                     "lstm": B.time_training("lstm", X, y, 7),
                     "naive": 0.0005}
    bench_models = train_set(bench_days, 99)
    test_days = dataset[220:]
    R["infer_us"] = {k: B.time_inference(k, bench_models, test_days, feature_vector)
                     for k in MODEL_KEYS}
    R["peak_mem"] = {k: B.measured_memory(k, X, y) for k in MODEL_KEYS}
    R["footprint"] = B.model_footprint(bench_models)
    R["params"] = {"lr": "7 (6w + b)",
                   "rf": f"{bench_models['rf'].node_count()} tree nodes",
                   "lstm": "265 weights + 16 state",
                   "naive": "0 (memory-free rule)"}
    R["complexity"] = B.COMPLEXITY

    # ── Stage 5: closed loop + operational sim ──────────────────────────
    stage("Closed-loop recursive simulation (7 origins x 30 days) + operational deployment")
    loop_models = train_set(dataset[:275], 77)
    R["horizon"] = S.recursive_horizon(loop_models, dataset,
                                       origins=[275, 285, 295, 305, 315, 325, 335])
    R["op"] = S.operational_sim(loop_models, dataset)

    # ── Stage 6: carbon audit ───────────────────────────────────────────
    stage("Carbon payback audit (model trains vs CO2 saved)")
    R["carbon"] = S.carbon_audit(R["train_ms"], R["op"])

    # ── Stage 7: multi-criteria verdict ─────────────────────────────────
    # Effectiveness composite (WACE / MAPE / F1 / operational waste) — the
    # mission metrics. Efficiency (time, memory, carbon) is reported as a
    # Pareto trade-off, NOT folded into the composite: mixing "how good"
    # with "how cheap" in one score lets a free-but-worse rule win by
    # default, which is a normalization artifact, not a finding.
    stage("Multi-criteria verdict")
    crit = {}
    for k in MODEL_KEYS:
        crit[k] = {"mape": R["pooled_eval"][k]["mape"], "wace": R["wace"][k]["wace_day"],
                   "f1": R["cls"][k]["macro_f1"], "op": R["op"][k]["waste_per_day"]}
    R["crit"] = crit
    R["efficiency"] = {}
    for k in MODEL_KEYS:
        carbon = 0.0 if k == "naive" else (
            R["carbon"][k]["payback_sec"] if R["carbon"][k]["payback_sec"] != float("inf") else 1e9)
        R["efficiency"][k] = {"train": max(0.0005, R["train_ms"][k]),
                              "infer": R["infer_us"][k], "mem": R["footprint"][k],
                              "carbon": carbon}
    weights = {"wace": 0.35, "mape": 0.25, "f1": 0.20, "op": 0.20}
    low_better = {"wace": True, "mape": True, "f1": False, "op": True}
    R["weights"] = weights
    R["composite"] = {}
    for k in MODEL_KEYS:
        score = 0.0
        for c, w in weights.items():
            vals = [crit[kk][c] for kk in MODEL_KEYS]
            lo, hi = min(vals), max(vals)
            s = 1.0 if hi == lo else (crit[k][c] - lo) / (hi - lo)
            score += w * ((1 - s) if low_better[c] else s)
        R["composite"][k] = score * 100
    R["best_overall"] = max(MODEL_KEYS, key=lambda k: R["composite"][k])
    # Is the AI worth running at all, vs the free naive rule?
    R["ai_justification_rs_year"] = (R["wace"]["naive"]["wace_day"]
                                     - R["wace"][R["rank_wace"][0]]["wace_day"]) * 365

    # ── Outputs ─────────────────────────────────────────────────────────
    stage("Writing results/")
    # strip raw error vectors from JSON to keep it compact but keep everything else
    slim = dict(R)
    slim["pooled_eval"] = {k: {kk: vv for kk, vv in v.items() if kk != "errs"}
                           for k, v in R["pooled_eval"].items()}
    slim["fold_metrics"] = {k: [{kk: vv for kk, vv in f.items() if kk != "errs"} for f in v]
                            for k, v in R["fold_metrics"].items()}
    write_metrics_json(out / "metrics.json", slim)
    write_report_md(out / "REPORT.md", R)

    # ── Console summary ─────────────────────────────────────────────────
    print()
    print("=" * 68)
    print("  STAGE-2 ANALYSIS COMPLETE".center(68))
    print("=" * 68)
    names = {"lr": "Linear Regression", "rf": "Random Forest",
             "lstm": "LSTM-Inspired", "naive": "Naive (lag-7)"}
    bm, bw = R["rank_mape"][0], R["rank_wace"][0]
    print(f"  Best by accuracy (MAPE) : {names[bm]}  ({R['pooled_eval'][bm]['mape']:.2f}%)")
    print(f"  Best by WACE (Rs/day)   : {names[bw]}  (Rs{R['wace'][bw]['wace_day']:.1f}/day)")
    print(f"  Ranking flip            : {'YES - winner changes when errors are priced' if R['flip'] else ('order reshuffles below #1' if R['order_changed'] else 'no')}")
    print(f"  Best macro-F1           : {names[R['best_by_f1']]}  ({R['cls'][R['best_by_f1']]['macro_f1']:.3f})")
    print(f"  Effectiveness composite : {names[R['best_overall']]}  ({R['composite'][R['best_overall']]:.1f}/100)")
    print(f"  AI worth it vs naive?   : Rs{R['ai_justification_rs_year']:,.0f}/year error-cost saved by best model")
    print(f"  Outputs                 : {out.resolve()}")
    print(f"  Total runtime           : {time.perf_counter() - t_start:.1f}s")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    sys.exit(main())
