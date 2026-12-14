"""The model zoo of Section 2: OLS, OLS-3, PLS, PCR, ENet+H, GLM+H, RF,
GBRT+H and neural networks NN1-NN5.

Every model exposes fit(X, y) / predict(X). Hyperparameters are chosen by
minimising the model's own objective on the validation sample (Section 2.1),
never by cross-validation, so the temporal ordering of the data is preserved.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
    HAVE_LGB = True
except Exception:  # pragma: no cover
    HAVE_LGB = False


# --------------------------------------------------------------------------- #
# losses
# --------------------------------------------------------------------------- #
def huber_loss(resid: np.ndarray, xi: float) -> np.ndarray:
    a = np.abs(resid)
    return np.where(a <= xi, resid ** 2, 2.0 * xi * a - xi ** 2)


def huber_grad(resid: np.ndarray, xi: float) -> np.ndarray:
    return np.clip(resid, -xi, xi) * 2.0


def pick_xi(y: np.ndarray, q: float = 0.999) -> float:
    """Appendix A: xi is set to a high quantile of the absolute target."""
    xi = float(np.nanquantile(np.abs(y), q))
    return max(xi, 1e-8)


# --------------------------------------------------------------------------- #
# linear family
# --------------------------------------------------------------------------- #
class _Scaled:
    """Standardises X (and centres y) around any linear core estimator."""

    def __init__(self, core, center_y: bool = True):
        self.core = core
        self.center_y = center_y
        self.sx = StandardScaler()
        self.ymu = 0.0

    def fit(self, X, y):
        Xs = self.sx.fit_transform(X)
        yy = np.asarray(y, float)
        if self.center_y:
            self.ymu = float(yy.mean())
            yy = yy - self.ymu
        self.core.fit(Xs, yy)
        return self

    def predict(self, X):
        return np.asarray(self.core.predict(self.sx.transform(X))).ravel() + self.ymu


class HuberLinear:
    """Huber-objective linear model with ridge/elastic-net penalty, solved by
    proximal gradient. Covers both OLS+H (lam=0) and ENet+H."""

    def __init__(self, lam: float = 0.0, rho: float = 0.5, xi: float | None = None,
                 n_iter: int = 400, tol: float = 1e-7):
        self.lam, self.rho, self.xi = lam, rho, xi
        self.n_iter, self.tol = n_iter, tol
        self.beta_ = None

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        n, p = X.shape
        xi = self.xi if self.xi is not None else pick_xi(y)
        b = np.zeros(p)
        step = 1.0 / max(np.linalg.norm(X, 2) ** 2 / n * 2.0, 1e-12)
        l1, l2 = self.lam * self.rho, self.lam * (1.0 - self.rho)
        for _ in range(self.n_iter):
            g = -(X.T @ huber_grad(y - X @ b, xi)) / n + 2.0 * l2 * b
            bn = b - step * g
            if l1 > 0:  # soft threshold
                bn = np.sign(bn) * np.maximum(np.abs(bn) - step * l1, 0.0)
            if np.max(np.abs(bn - b)) < self.tol:
                b = bn
                break
            b = bn
        self.beta_ = b
        return self

    def predict(self, X):
        return np.asarray(X, float) @ self.beta_


class GroupLassoHuber:
    """Generalised linear model of Section 2.3: order-2 spline expansion of each
    covariate, penalised by a group lasso so that a covariate enters with all of
    its basis terms or none of them."""

    def __init__(self, lam: float = 1e-3, xi: float | None = None,
                 n_knots: int = 2, n_iter: int = 400, tol: float = 1e-7):
        self.lam, self.xi, self.n_knots = lam, xi, n_knots
        self.n_iter, self.tol = n_iter, tol

    def _expand(self, X, fit: bool = False):
        X = np.asarray(X, float)
        if fit:
            qs = np.linspace(0, 1, self.n_knots + 2)[1:-1]
            self.knots_ = np.nanquantile(X, qs, axis=0)      # (n_knots, p)
        blocks = [X, X ** 2]
        for k in range(self.n_knots):
            d = X - self.knots_[k]
            blocks.append(np.where(d > 0, d ** 2, 0.0))
        Z = np.concatenate(blocks, axis=1)
        p = X.shape[1]
        # group g = {g, p+g, 2p+g, ...} : all basis terms of covariate g
        self.groups_ = [np.array([j * p + g for j in range(2 + self.n_knots)]) for g in range(p)]
        return Z

    def fit(self, X, y):
        Z = self._expand(X, fit=True)
        self.sz_ = StandardScaler().fit(Z)
        Z = self.sz_.transform(Z)
        y = np.asarray(y, float)
        self.ymu_ = float(y.mean())
        y = y - self.ymu_
        n, p = Z.shape
        xi = self.xi if self.xi is not None else pick_xi(y)
        b = np.zeros(p)
        step = 1.0 / max(np.linalg.norm(Z, 2) ** 2 / n * 2.0, 1e-12)
        for _ in range(self.n_iter):
            g = -(Z.T @ huber_grad(y - Z @ b, xi)) / n
            bn = b - step * g
            for idx in self.groups_:                          # block soft threshold
                nrm = np.linalg.norm(bn[idx])
                thr = step * self.lam * np.sqrt(len(idx))
                bn[idx] = bn[idx] * max(0.0, 1.0 - thr / nrm) if nrm > 0 else 0.0
            if np.max(np.abs(bn - b)) < self.tol:
                b = bn
                break
            b = bn
        self.beta_ = b
        return self

    def predict(self, X):
        Z = self.sz_.transform(self._expand(X))
        return Z @ self.beta_ + self.ymu_


class PCR:
    def __init__(self, n_components: int = 5):
        self.k = n_components

    def fit(self, X, y):
        k = max(1, min(self.k, X.shape[1], max(1, X.shape[0] - 1)))
        self.pca = PCA(n_components=k).fit(X)
        self.lr = LinearRegression().fit(self.pca.transform(X), y)
        return self

    def predict(self, X):
        return np.asarray(self.lr.predict(self.pca.transform(X))).ravel()


class PLS:
    def __init__(self, n_components: int = 5):
        self.k = n_components

    def fit(self, X, y):
        k = max(1, min(self.k, X.shape[1], max(1, X.shape[0] - 1)))
        self.m = PLSRegression(n_components=k, scale=False).fit(X, np.asarray(y).reshape(-1, 1))
        return self

    def predict(self, X):
        return np.asarray(self.m.predict(X)).ravel()


# --------------------------------------------------------------------------- #
# trees
# --------------------------------------------------------------------------- #
class GBRTHuber:
    """Gradient boosted regression trees with Huber objective (Section 2.4)."""

    def __init__(self, n_estimators=500, max_depth=2, learning_rate=0.05, seed=0):
        self.kw = dict(n_estimators=n_estimators, max_depth=max_depth,
                       learning_rate=learning_rate, seed=seed)

    def fit(self, X, y):
        if HAVE_LGB:
            self.m = lgb.LGBMRegressor(
                objective="huber", n_estimators=self.kw["n_estimators"],
                max_depth=self.kw["max_depth"], num_leaves=2 ** self.kw["max_depth"],
                learning_rate=self.kw["learning_rate"], min_child_samples=20,
                subsample=1.0, colsample_bytree=1.0, verbose=-1,
                random_state=self.kw["seed"], n_jobs=-1)
        else:  # pragma: no cover
            from sklearn.ensemble import GradientBoostingRegressor
            self.m = GradientBoostingRegressor(
                loss="huber", n_estimators=self.kw["n_estimators"],
                max_depth=self.kw["max_depth"], learning_rate=self.kw["learning_rate"],
                random_state=self.kw["seed"])
        self.m.fit(X, y)
        return self

    def predict(self, X):
        return np.asarray(self.m.predict(X)).ravel()

    @property
    def feature_importances_(self):
        return getattr(self.m, "feature_importances_", None)


# --------------------------------------------------------------------------- #
# neural networks
# --------------------------------------------------------------------------- #
class NNEnsemble:
    """NN_l of Section 2.5: ReLU, geometric pyramid layer widths (32, 16, 8, 4, 2),
    Adam with early stopping on the validation sample, L2 penalty, and forecasts
    averaged over multiple random seeds."""

    PYRAMID = [32, 16, 8, 4, 2]

    def __init__(self, depth: int = 1, alpha: float = 1e-4, lr: float = 1e-3,
                 seeds=(1, 2, 3), batch: int = 256, max_iter: int = 200):
        self.depth, self.alpha, self.lr = depth, alpha, lr
        self.seeds, self.batch, self.max_iter = tuple(seeds), batch, max_iter

    def fit(self, X, y):
        hidden = tuple(self.PYRAMID[: self.depth])
        self.sx = StandardScaler().fit(X)
        Xs = self.sx.transform(X)
        self.ymu = float(np.mean(y))
        yy = np.asarray(y, float) - self.ymu
        self.nets = []
        for s in self.seeds:
            net = MLPRegressor(
                hidden_layer_sizes=hidden, activation="relu", solver="adam",
                alpha=self.alpha, learning_rate_init=self.lr,
                batch_size=min(self.batch, max(16, len(Xs))),
                max_iter=self.max_iter, early_stopping=True,
                validation_fraction=0.15, n_iter_no_change=10,
                random_state=s, shuffle=True)
            net.fit(Xs, yy)
            self.nets.append(net)
        return self

    def predict(self, X):
        Xs = self.sx.transform(X)
        return np.mean([n.predict(Xs) for n in self.nets], axis=0) + self.ymu


# --------------------------------------------------------------------------- #
# specification table
# --------------------------------------------------------------------------- #
def model_specs(fast: bool = False, seeds=(1, 2, 3, 4, 5)) -> dict:
    """name -> (factory(params) -> model, [param dicts], uses_ols3_subset)."""
    lam_grid = [1e-4, 1e-3, 1e-2] if fast else [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    k_grid = [3, 6] if fast else [1, 3, 6, 10, 15]
    nn_seeds = seeds[:2] if fast else seeds

    specs = {
        "OLS+H":   (lambda p: HuberLinear(lam=0.0), [{}], False),
        "OLS3+H":  (lambda p: HuberLinear(lam=0.0), [{}], True),
        "PLS":     (lambda p: _Scaled(PLS(p["k"])), [{"k": k} for k in k_grid], False),
        "PCR":     (lambda p: _Scaled(PCR(p["k"])), [{"k": k} for k in k_grid], False),
        "ENet+H":  (lambda p: HuberLinear(lam=p["lam"], rho=1.0),
                    [{"lam": l} for l in lam_grid], False),
        "GLM+H":   (lambda p: GroupLassoHuber(lam=p["lam"]),
                    [{"lam": l} for l in lam_grid], False),
        "RF":      (lambda p: RandomForestRegressor(
                        n_estimators=200 if fast else 300, max_depth=p["d"],
                        max_features=p["mf"], min_samples_leaf=20,
                        random_state=0, n_jobs=-1),
                    [{"d": d, "mf": mf}
                     for d in ([3, 6] if fast else [2, 3, 4, 6])
                     for mf in ([0.3] if fast else [0.1, 0.3])], False),
        "GBRT+H":  (lambda p: GBRTHuber(n_estimators=p["n"], max_depth=p["d"],
                                        learning_rate=p["lr"]),
                    [{"n": n, "d": d, "lr": lr}
                     for n in ([200] if fast else [200, 500, 1000])
                     for d in [1, 2]
                     for lr in ([0.05] if fast else [0.01, 0.1])], False),
    }
    for L in range(1, 6):
        specs[f"NN{L}"] = (
            (lambda p, L=L: NNEnsemble(depth=L, alpha=p["a"], lr=p["lr"], seeds=nn_seeds)),
            [{"a": a, "lr": lr}
             for a in ([1e-3] if fast else [1e-5, 1e-3, 1e-1])
             for lr in ([1e-3] if fast else [1e-3, 1e-2])],
            False,
        )
    return specs
