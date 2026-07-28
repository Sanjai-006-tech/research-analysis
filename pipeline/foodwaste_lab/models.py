"""The four forecasting models under analysis.

LinearRegression  — 6-feature gradient-descent OLS approximation (200 epochs)
DecisionTree/RandomForest — variance-reduction CART, bagging, sqrt-p feature subsets
LSTMSimulator     — LSTM-inspired gated recurrent cell, scale-calibrated
                    (NOT backprop-trained; reported honestly as such)
naive             — lag-7 rule: predict the same weekday last week

All stochastic choices draw from an injected Mulberry32 stream so every
run — and the browser dashboard — reproduces identical models.
"""
import math

from .rng import mean, pstdev, clamp


class LinearRegression:
    def __init__(self):
        self.weights = None
        self.bias = 0.0

    def train(self, X, y):
        n, p = len(X), len(X[0])
        self.weights = [0.0] * p
        self.bias = mean(y)
        lr = 0.01
        for _ in range(200):
            gw = [0.0] * p
            gb = 0.0
            for i in range(n):
                pred = self.bias
                for j in range(p):
                    pred += self.weights[j] * X[i][j]
                err = pred - y[i]
                for j in range(p):
                    gw[j] += (2 / n) * err * X[i][j]
                gb += (2 / n) * err
            for j in range(p):
                self.weights[j] -= lr * gw[j]
            self.bias -= lr * gb

    def predict(self, x):
        v = self.bias
        for j, xj in enumerate(x):
            v += self.weights[j] * xj
        return v

    def param_count(self):
        return len(self.weights) + 1


class DecisionTree:
    def __init__(self, max_depth, rng):
        self.max_depth = max_depth
        self.rng = rng
        self.tree = None

    @staticmethod
    def _var(a):
        if not a:
            return 0.0
        m = mean(a)
        return sum((v - m) ** 2 for v in a) / len(a)

    def _best_split(self, X, y, feat_idxs):
        best_gain, best_feat, best_thresh = -math.inf, 0, 0.0
        parent_var = self._var(y)
        for fi in feat_idxs:
            vals = sorted(set(row[fi] for row in X))
            for ti in range(min(len(vals) - 1, 10)):
                thresh = (vals[ti] + vals[min(ti + 1, len(vals) - 1)]) / 2
                ly, ry = [], []
                for i, row in enumerate(X):
                    (ly if row[fi] <= thresh else ry).append(y[i])
                if not ly or not ry:
                    continue
                gain = parent_var - (len(ly) * self._var(ly) + len(ry) * self._var(ry)) / len(y)
                if gain > best_gain:
                    best_gain, best_feat, best_thresh = gain, fi, thresh
        return best_feat, best_thresh, best_gain

    def _build(self, X, y, depth):
        if depth >= self.max_depth or len(y) < 5:
            return {"value": mean(y)}
        p = len(X[0])
        nf = max(2, int(math.floor(math.sqrt(p))))
        fi = []
        while len(fi) < nf:
            f = int(self.rng() * p)
            if f not in fi:
                fi.append(f)
        feat, thresh, gain = self._best_split(X, y, fi)
        if gain <= 0:
            return {"value": mean(y)}
        lX, lY, rX, rY = [], [], [], []
        for i, row in enumerate(X):
            if row[feat] <= thresh:
                lX.append(row); lY.append(y[i])
            else:
                rX.append(row); rY.append(y[i])
        return {"feature": feat, "threshold": thresh,
                "left": self._build(lX, lY, depth + 1),
                "right": self._build(rX, rY, depth + 1)}

    def train(self, X, y):
        self.tree = self._build(X, y, 0)

    def predict(self, x):
        node = self.tree
        while "value" not in node:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node["value"]

    def node_count(self):
        def cnt(n):
            if "value" in n:
                return 1
            return 1 + cnt(n["left"]) + cnt(n["right"])
        return cnt(self.tree)


class RandomForest:
    def __init__(self, n_trees, max_depth, rng):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.rng = rng
        self.trees = []

    def train(self, X, y):
        self.trees = []
        n = len(X)
        for _ in range(self.n_trees):
            idxs = [int(self.rng() * n) for _ in range(n)]
            tree = DecisionTree(self.max_depth, self.rng)
            tree.train([X[i] for i in idxs], [y[i] for i in idxs])
            self.trees.append(tree)

    def predict(self, x):
        return mean([t.predict(x) for t in self.trees])

    def node_count(self):
        return sum(t.node_count() for t in self.trees)


class LSTMSimulator:
    """LSTM-inspired gated cell. Output layer is rescaled to the target
    distribution (calibration), not trained by backpropagation."""

    def __init__(self, rng):
        self.rng = rng
        self.h_size = 8
        self.Wf = self._init(8, 7); self.bf = [-0.5] * 8
        self.Wi = self._init(8, 7); self.bi = [0.1] * 8
        self.Wc = self._init(8, 7); self.bc = [0.0] * 8
        self.Wo = self._init(8, 7); self.bo = [0.1] * 8
        self.Wy = self._init(1, 8); self.by = [0.0]
        self.h = [0.0] * 8
        self.c = [0.0] * 8

    def _init(self, r, c):
        return [[(self.rng() - 0.5) * 0.5 for _ in range(c)] for _ in range(r)]

    @staticmethod
    def _sig(x):
        return 1 / (1 + math.exp(-clamp(x, -10, 10)))

    @staticmethod
    def _tanh(x):
        return math.tanh(clamp(x, -10, 10))

    @staticmethod
    def _mv(W, v):
        return [sum(w * (v[i] if i < len(v) else 0.0) for i, w in enumerate(row)) for row in W]

    def step(self, x):
        inp = [self.h[0]] + list(x[:6])
        f = [self._sig(v + self.bf[i]) for i, v in enumerate(self._mv(self.Wf, inp))]
        ig = [self._sig(v + self.bi[i]) for i, v in enumerate(self._mv(self.Wi, inp))]
        cand = [self._tanh(v + self.bc[i]) for i, v in enumerate(self._mv(self.Wc, inp))]
        self.c = [f[i] * cv + ig[i] * cand[i] for i, cv in enumerate(self.c)]
        o = [self._sig(v + self.bo[i]) for i, v in enumerate(self._mv(self.Wo, inp))]
        self.h = [ov * self._tanh(self.c[i]) for i, ov in enumerate(o)]
        return self._mv(self.Wy, self.h)[0] + self.by[0]

    def reset(self):
        self.h = [0.0] * 8
        self.c = [0.0] * 8

    def calibrate(self, X, y):
        self.reset()
        preds = [self.step(x) for x in X]
        p_m, p_s = mean(preds), pstdev(preds) or 1.0
        y_m, y_s = mean(y), pstdev(y) or 1.0
        self.by[0] = y_m - p_m * (y_s / p_s)
        self.Wy[0] = [w * (y_s / p_s) for w in self.Wy[0]]

    def predict(self, x):
        self.reset()
        return self.step(x)

    def param_count(self):
        return 4 * (8 * 7 + 8) + 8 + 1
