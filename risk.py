"""Fixed-weight tail-loss experiment. Input: two CSVs of aligned adjusted closes."""

import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, vstack


def cvar(r, alpha=0.95):
    """Exact sample tail mean using fractional weight at the cutoff."""
    losses = -np.asarray(r)
    q = np.quantile(losses, alpha, method="inverted_cdf")
    return float(q + np.maximum(losses - q, 0).mean() / (1 - alpha))


def solve(x, alpha=0.95, cap=1.0):
    n, m = x.shape
    block = hstack([-csr_matrix(x), -np.ones((n, 1)), -eye(n)])
    A = vstack([block, csr_matrix(np.r_[-x.mean(0), np.zeros(1 + n)][None, :])])
    obj = np.r_[np.zeros(m), 1, np.full(n, 1 / (n * (1 - alpha)))]
    result = linprog(
        obj,
        A_ub=A,
        b_ub=np.r_[np.zeros(n), -0.0002],
        A_eq=np.r_[np.ones(m), np.zeros(n + 1)][None, :],
        b_eq=[1],
        bounds=[(0, cap)] * m + [(None, None)] + [(0, None)] * n,
        method="highs",
    )
    assert result.success, result.message
    w = result.x[:m]
    assert np.isclose(w.sum(), 1) and w.min() >= -1e-7 and w.max() <= cap + 1e-7
    assert (x @ w).mean() >= 0.0002 - 1e-7 and abs(
        result.fun - cvar(x @ w, alpha)
    ) < 1e-6
    return w


def run(root):
    def read(year):
        d = pd.read_csv(root / f"{year}.csv", index_col=0, parse_dates=True)
        assert (
            d.index.is_monotonic_increasing
            and d.index.is_unique
            and d.columns.is_unique
        )
        assert (d.index.year == year).all() and (d.dropna(axis=1) > 0).all().all()
        return d

    train = read(2025)
    universe = train.drop(columns="^GSPC").dropna(axis=1).columns
    x = train[universe].pct_change(fill_method=None).iloc[1:].values
    weights = {
        "minimum": solve(x),
        "cap_5pct": solve(x, cap=0.05),
        "equal": np.ones(x.shape[1]) / x.shape[1],
    }
    test = read(2026)
    assert test[universe].notna().all().all() and train.index.max() < test.index.min()
    y = test[universe].pct_change(fill_method=None).iloc[1:].values
    assert np.isfinite(y).all()
    series = {k: (x @ w, y @ w) for k, w in weights.items()}
    series["index"] = tuple(
        d["^GSPC"].pct_change(fill_method=None).iloc[1:].values for d in (train, test)
    )
    rec = {
        "requested": len(train.columns) - 1,
        "eligible": len(universe),
        "train": len(x),
        "test": len(y),
        "test_start": str(test.index[1].date()),
        "test_end": str(test.index[-1].date()),
        "variants": {},
    }
    for k, (a, b) in series.items():
        rec["variants"][k] = dict(
            train95=cvar(a),
            test95=cvar(b),
            test90=cvar(b, 0.90),
            test99=cvar(b, 0.99),
            daily_mean=float(b.mean()),
            holdings=int(np.sum(weights[k] > 1e-7)) if k in weights else None,
        )
    opt = series["minimum"][1]
    base = series["index"][1]
    rec["relative_reduction"] = 1 - cvar(opt) / cvar(base)
    rng = np.random.default_rng(451)
    # Circular moving-block bootstrap conditional on fitted weights, paired by day.
    diffs = []
    for _ in range(3000):
        idx = (
            (rng.integers(len(y), size=(int(np.ceil(len(y) / 5)), 1)) + np.arange(5))
            % len(y)
        ).ravel()[: len(y)]
        diffs.append(cvar(base[idx]) - cvar(opt[idx]))
    rec["index_minus_minimum_ci95"] = np.quantile(diffs, [0.025, 0.975]).tolist()
    Path("metrics.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
