/* ═══════════════════════════════════════════════════════════════════════
   FW — shared research engine for the FoodWaste AI Research Suite.
   Identical algorithms (and identical seeded PRNG) to analysis.html and
   the Python pipeline; cross-runtime agreement verified for all 365 days.
   ═══════════════════════════════════════════════════════════════════════ */
'use strict';
const FW = (function () {

  /* ── PRNG & stats ── */
  function mulberry32(seed) {
    return function () {
      seed |= 0; seed = seed + 0x6D2B79F5 | 0;
      let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }
  function gaussian(rng, mu, sd) {
    let u = 0, v = 0;
    while (u === 0) u = rng();
    while (v === 0) v = rng();
    return mu + sd * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  }
  const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
  const stdev = a => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length); };
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  function percentile(arr, p) {
    const s = [...arr].sort((a, b) => a - b);
    const i = (p / 100) * (s.length - 1), lo = Math.floor(i);
    return s[lo] + (i - lo) * ((s[lo + 1] !== undefined ? s[lo + 1] : s[lo]) - s[lo]);
  }

  /* ── dataset ── */
  const DATA_DAYS = 365, BASE_DEMAND = 320;
  const WEEKLY_MULT = [0.85, 0.90, 0.95, 1.00, 1.10, 1.30, 1.15];
  const MONTHLY_MULT = [1.05, 0.98, 0.92, 0.88, 0.85, 0.82, 0.84, 0.88, 0.92, 0.98, 1.08, 1.12];
  const HOLIDAYS = new Set([0, 25, 46, 74, 120, 150, 182, 210, 258, 300, 320, 345, 355, 364]);

  function generateDataset(seed) {
    const rng = mulberry32(seed);
    const data = [];
    const startDate = new Date(2025, 0, 1);
    for (let i = 0; i < DATA_DAYS; i++) {
      const date = new Date(startDate.getTime() + i * 86400000);
      const dow = date.getDay() === 0 ? 6 : date.getDay() - 1;
      const month = date.getMonth();
      const monthFrac = (i % 365) / 365;
      const baseSunny = 5 + 3 * Math.sin(2 * Math.PI * (monthFrac - 0.25));
      const weather = clamp(Math.round(baseSunny + gaussian(rng, 0, 1.2)), 0, 10);
      const holiday = HOLIDAYS.has(i) ? 1 : 0;
      const weatherMod = 0.82 + weather * 0.036;
      const holidayMod = holiday ? 1.35 : 1.0;
      const occupancy = clamp(Math.round(BASE_DEMAND * WEEKLY_MULT[dow] * (0.85 + rng() * 0.3)), 50, 600);
      const demand = Math.max(50, Math.round(
        BASE_DEMAND * WEEKLY_MULT[dow] * MONTHLY_MULT[month] * weatherMod * holidayMod + gaussian(rng, 0, 12)));
      const trWaste = Math.max(2, demand * (0.12 + rng() * 0.06));
      data.push({ day: i, dow, month, weather, holiday, occupancy, demand, traditionalWaste: +trWaste.toFixed(1) });
    }
    for (let i = 0; i < data.length; i++) {
      data[i].lag1 = i > 0 ? data[i - 1].demand : data[i].demand;
      data[i].lag7 = i >= 7 ? data[i - 7].demand : data[i].demand;
    }
    return data;
  }
  const fv = d => [d.dow, d.weather, d.occupancy / 600, d.holiday, d.lag1 / 500, d.lag7 / 500];

  /* ── models ── */
  class LinearRegression {
    constructor() { this.weights = null; this.bias = 0; }
    train(X, y) {
      const n = X.length, p = X[0].length;
      this.weights = new Array(p).fill(0); this.bias = mean(y);
      const lr = 0.01;
      for (let e = 0; e < 200; e++) {
        const gW = new Array(p).fill(0); let gB = 0;
        for (let i = 0; i < n; i++) {
          let pred = this.bias;
          for (let j = 0; j < p; j++) pred += this.weights[j] * X[i][j];
          const err = pred - y[i];
          for (let j = 0; j < p; j++) gW[j] += (2 / n) * err * X[i][j];
          gB += (2 / n) * err;
        }
        for (let j = 0; j < p; j++) this.weights[j] -= lr * gW[j];
        this.bias -= lr * gB;
      }
    }
    predict(x) { let v = this.bias; for (let j = 0; j < x.length; j++) v += this.weights[j] * x[j]; return v; }
  }

  class DecisionTree {
    constructor(maxDepth, rng) { this.maxDepth = maxDepth; this.rng = rng; this.tree = null; }
    _var(a) { if (!a.length) return 0; const m = mean(a); return a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length; }
    _bestSplit(X, y, featIdxs) {
      let bestGain = -Infinity, bestFeat = 0, bestThresh = 0;
      const parentVar = this._var(y);
      for (const fi of featIdxs) {
        const vals = [...new Set(X.map(r => r[fi]))].sort((a, b) => a - b);
        for (let ti = 0; ti < Math.min(vals.length - 1, 10); ti++) {
          const thresh = (vals[ti] + vals[Math.min(ti + 1, vals.length - 1)]) / 2;
          const lY = [], rY = [];
          for (let i = 0; i < X.length; i++) (X[i][fi] <= thresh ? lY : rY).push(y[i]);
          if (!lY.length || !rY.length) continue;
          const gain = parentVar - (lY.length * this._var(lY) + rY.length * this._var(rY)) / y.length;
          if (gain > bestGain) { bestGain = gain; bestFeat = fi; bestThresh = thresh; }
        }
      }
      return { feature: bestFeat, threshold: bestThresh, gain: bestGain };
    }
    _build(X, y, depth) {
      if (depth >= this.maxDepth || y.length < 5) return { value: mean(y) };
      const p = X[0].length, nf = Math.max(2, Math.floor(Math.sqrt(p)));
      const fi = [];
      while (fi.length < nf) { const f = Math.floor(this.rng() * p); if (!fi.includes(f)) fi.push(f); }
      const sp = this._bestSplit(X, y, fi);
      if (sp.gain <= 0) return { value: mean(y) };
      const lX = [], lY = [], rX = [], rY = [];
      for (let i = 0; i < X.length; i++) {
        if (X[i][sp.feature] <= sp.threshold) { lX.push(X[i]); lY.push(y[i]); } else { rX.push(X[i]); rY.push(y[i]); }
      }
      return { feature: sp.feature, threshold: sp.threshold, left: this._build(lX, lY, depth + 1), right: this._build(rX, rY, depth + 1) };
    }
    train(X, y) { this.tree = this._build(X, y, 0); }
    predict(x) {
      let n = this.tree;
      while (n.value === undefined) n = x[n.feature] <= n.threshold ? n.left : n.right;
      return n.value;
    }
  }

  class RandomForest {
    constructor(nTrees, maxDepth, rng) { this.nTrees = nTrees; this.maxDepth = maxDepth; this.rng = rng; this.trees = []; }
    train(X, y) {
      this.trees = [];
      const n = X.length;
      for (let t = 0; t < this.nTrees; t++) {
        const idxs = Array.from({ length: n }, () => Math.floor(this.rng() * n));
        const tree = new DecisionTree(this.maxDepth, this.rng);
        tree.train(idxs.map(i => X[i]), idxs.map(i => y[i]));
        this.trees.push(tree);
      }
    }
    predict(x) { return mean(this.trees.map(t => t.predict(x))); }
  }

  class LSTMSimulator {
    constructor(rng) {
      this.rng = rng;
      this.Wf = this._init(8, 7); this.bf = new Array(8).fill(-0.5);
      this.Wi = this._init(8, 7); this.bi = new Array(8).fill(0.1);
      this.Wc = this._init(8, 7); this.bc = new Array(8).fill(0);
      this.Wo = this._init(8, 7); this.bo = new Array(8).fill(0.1);
      this.Wy = this._init(1, 8); this.by = [0];
      this.h = new Array(8).fill(0); this.c = new Array(8).fill(0);
    }
    _init(r, c) { const w = []; for (let i = 0; i < r; i++) w.push(Array.from({ length: c }, () => (this.rng() - 0.5) * 0.5)); return w; }
    _sig(x) { return 1 / (1 + Math.exp(-clamp(x, -10, 10))); }
    _mv(W, v) { return W.map(row => row.reduce((s, w, i) => s + w * (v[i] || 0), 0)); }
    step(x) {
      const input = [this.h[0], ...x.slice(0, 6)];
      const f = this._mv(this.Wf, input).map((v, i) => this._sig(v + this.bf[i]));
      const ig = this._mv(this.Wi, input).map((v, i) => this._sig(v + this.bi[i]));
      const cand = this._mv(this.Wc, input).map((v, i) => Math.tanh(clamp(v + this.bc[i], -10, 10)));
      this.c = this.c.map((cv, i) => f[i] * cv + ig[i] * cand[i]);
      const o = this._mv(this.Wo, input).map((v, i) => this._sig(v + this.bo[i]));
      this.h = o.map((ov, i) => ov * Math.tanh(clamp(this.c[i], -10, 10)));
      return this._mv(this.Wy, this.h)[0] + this.by[0];
    }
    reset() { this.h.fill(0); this.c.fill(0); }
    calibrate(X, y) {
      this.reset();
      const preds = X.map(x => this.step(x));
      const pM = mean(preds), pS = stdev(preds) || 1;
      const yM = mean(y), yS = stdev(y) || 1;
      this.by[0] = yM - pM * (yS / pS);
      for (let i = 0; i < this.Wy[0].length; i++) this.Wy[0][i] *= (yS / pS);
    }
    predict(x) { this.reset(); return this.step(x); }
  }

  /* ── shared meta ── */
  const MODELS = [
    { key: 'lr', name: 'Linear Regression', color: '#3987e5' },
    { key: 'rf', name: 'Random Forest', color: '#c98500' },
    { key: 'lstm', name: 'LSTM-Inspired', color: '#2fae53' },
    { key: 'naive', name: 'Naive (lag-7)', color: '#9085e9' },
  ];
  const MK = Object.fromEntries(MODELS.map(m => [m.key, m]));
  const TRAD_COLOR = '#e66767';

  /* ── training & prediction ── */
  function trainSet(trainDays, seedBase) {
    const X = trainDays.map(fv), y = trainDays.map(d => d.demand);
    const lr = new LinearRegression(); lr.train(X, y);
    const rf = new RandomForest(10, 6, mulberry32(1000 + seedBase)); rf.train(X, y);
    const lstm = new LSTMSimulator(mulberry32(2000 + seedBase)); lstm.calibrate(X, y);
    return { lr, rf, lstm };
  }
  function predictOne(key, models, d) {
    if (key === 'naive') return d.lag7;
    if (key === 'lstm') return models.lstm.predict(fv(d));
    return models[key].predict(fv(d));
  }

  /* ── evaluation ── */
  function evalPreds(preds, y) {
    const errs = preds.map((p, i) => p - y[i]);
    const abs = errs.map(Math.abs);
    const mae = mean(abs);
    const rmse = Math.sqrt(mean(errs.map(e => e * e)));
    const ym = mean(y);
    const ssT = y.reduce((s, v) => s + (v - ym) ** 2, 0);
    const ssR = errs.reduce((s, e) => s + e * e, 0);
    return { mae, rmse, r2: 1 - ssR / ssT, mape: mean(y.map((v, i) => abs[i] / Math.max(1, v))) * 100, errs };
  }

  /* Walk-forward CV: 5 expanding folds, pooled out-of-sample = 145 days. */
  function runCV(dataset) {
    const foldStarts = [220, 249, 278, 307, 336];
    const pooledPreds = { lr: [], rf: [], lstm: [], naive: [] };
    const pooledActual = [], pooledDays = [];
    foldStarts.forEach((start, fi) => {
      const models = trainSet(dataset.slice(0, start), fi);
      const testDays = dataset.slice(start, Math.min(start + 29, DATA_DAYS));
      testDays.forEach(d => {
        for (const k of Object.keys(pooledPreds)) pooledPreds[k].push(predictOne(k, models, d));
        pooledActual.push(d.demand);
        pooledDays.push(d);
      });
    });
    const pooledEval = {};
    for (const k of Object.keys(pooledPreds)) pooledEval[k] = evalPreds(pooledPreds[k], pooledActual);
    return { pooledPreds, pooledActual, pooledDays, pooledEval };
  }

  /* ── WACE, fully parameterized for the sensitivity lab ── */
  const WACE_DEFAULTS = {
    kgPerServing: 0.18, foodCost: 120, co2ePerKg: 2.5, co2Price: 6,
    disposal: 5, underCost: 30, waterLPerKg: 1000,
  };
  function wace(errs, P) {
    P = Object.assign({}, WACE_DEFAULTS, P || {});
    const overPerKg = P.foodCost + P.co2ePerKg * P.co2Price + P.disposal;
    const n = errs.length;
    let over = 0, under = 0;
    errs.forEach(e => { if (e > 0) over += e; else under += -e; });
    const overKgDay = over * P.kgPerServing / n;
    const underServDay = under / n;
    return {
      bias: mean(errs),
      overKgDay, underServDay,
      overCostDay: overKgDay * overPerKg,
      underCostDay: underServDay * P.underCost,
      waceDay: overKgDay * overPerKg + underServDay * P.underCost,
      co2Day: overKgDay * P.co2ePerKg,
      waterDay: overKgDay * P.waterLPerKg,
      overPerKg,
    };
  }

  /* ── operational deployment simulation, parameterized ── */
  function opSim(models, dataset, opts) {
    const { start = 335, days = 30, buffer = 1.05, tradBuffer = 1.15,
            strategies = ['trad', 'lr', 'rf', 'lstm', 'naive'],
            kgPerServing = 0.18 } = opts || {};
    const op = {};
    strategies.forEach(s => { op[s] = { waste: 0, unmet: 0, cumWaste: [], cumUnmet: [], preps: [] }; });
    for (let i = 0; i < days; i++) {
      const t = start + i;
      const d = dataset[t];
      strategies.forEach(s => {
        let prep;
        if (s === 'trad') {
          const prev7 = dataset.slice(t - 7, t).map(x => x.demand);
          prep = mean(prev7) * tradBuffer;
        } else {
          prep = predictOne(s, models, d) * buffer;
        }
        const w = Math.max(0, prep - d.demand) * kgPerServing;
        op[s].waste += w;
        op[s].unmet += Math.max(0, d.demand - prep);
        op[s].cumWaste.push(+op[s].waste.toFixed(2));
        op[s].cumUnmet.push(Math.round(op[s].unmet));
        op[s].preps.push(Math.round(prep));
      });
    }
    strategies.forEach(s => { op[s].wastePerDay = op[s].waste / days; });
    return op;
  }

  /* ── nav helper: highlight current page + backend status badge ── */
  function initNav(active) {
    document.querySelectorAll('.site-nav .links a').forEach(a => {
      if (a.dataset.page === active) a.classList.add('active');
    });
    const badge = document.getElementById('nav-status');
    if (badge && typeof fetch === 'function') {
      fetch('/api/health').then(r => r.json()).then(() => {
        badge.textContent = '● backend online';
        badge.classList.add('online');
      }).catch(() => { badge.textContent = '○ static mode'; });
    }
  }

  return {
    mulberry32, gaussian, mean, stdev, clamp, percentile,
    generateDataset, fv, DATA_DAYS,
    LinearRegression, DecisionTree, RandomForest, LSTMSimulator,
    MODELS, MK, TRAD_COLOR,
    trainSet, predictOne, evalPreds, runCV,
    WACE_DEFAULTS, wace, opSim, initNav,
  };
})();
if (typeof module !== 'undefined' && module.exports) module.exports = FW;
