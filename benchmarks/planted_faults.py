"""Plant known faults in updates to the scikit-learn digits data and see if rowblame finds them.

Each fault is tried in a plain update and in one that also brings something new and useful: a
scanner "F" that supplies the digit 9, which the old data lacks. The cheap baseline blames the
slice (or pair of slices) where the model trained on the old data has the highest average loss.
"""
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

from rowblame import blame, diff
from rowblame.core import _revert, _slices

PIX = [f"p{i}" for i in range(64)]
COLS = ["scanner", "month"]
FAULTS = ["wrong labels", "mirrored images", "two-column fault", "harmless"]


def features(df):
    return df[PIX].to_numpy() / 16


def fit(train):
    return LogisticRegression(max_iter=100, C=0.05).fit(features(train), train["y"])


def true_class_prob(model, df):
    """Probability of the right digit, floored at 1% (a digit the model never saw gets the floor)."""
    p = pd.DataFrame(model.predict_proba(features(df)), columns=model.classes_).reindex(columns=range(10), fill_value=0).to_numpy()
    return np.maximum(p[np.arange(len(df)), df["y"]], 0.01)


def trial(fault, novel, seed, metric):
    r = np.random.default_rng(seed)
    X, y = load_digits(return_X_y=True)
    order = r.permutation(len(X))
    df = pd.DataFrame(X[order], columns=PIX)
    df.insert(0, "id", range(len(df)))
    df["y"] = y[order]
    df["scanner"] = r.choice(list("ABCDE"), len(df))
    df["month"] = r.choice(["Jan", "Feb", "Mar", "Apr"], len(df))
    old, extra, test = df[:600].copy(), df[600:1300].copy(), df[1300:]
    if novel:
        old = old[old["y"] != 9]
        extra.loc[extra["y"] == 9, "scanner"] = "F"
    bad = r.choice(list("ABCDE"))
    truth = f"scanner = '{bad}'"
    if fault == "two-column fault":
        free = extra.index[extra["scanner"] != "F"]
        extra.loc[r.choice(free, 110, replace=False), ["scanner", "month"]] = [bad, "Jan"]
        hit = (extra["scanner"] == bad) & (extra["month"] == "Jan")
        truth = " and ".join(sorted(("month = 'Jan'", truth)))
    else:
        hit = extra["scanner"] == bad
    if fault == "mirrored images":
        extra.loc[hit, PIX] = extra.loc[hit, PIX].to_numpy().reshape(-1, 8, 8)[:, :, ::-1].reshape(-1, 64)
    elif fault != "harmless":
        extra.loc[hit, "y"] = (extra.loc[hit, "y"] + 1) % 10
    new = pd.concat([old, extra])

    def evaluate(train, _seed):
        m = fit(train)
        if metric == "accuracy":
            return m.score(features(test), test["y"])
        return float(np.log(true_class_prob(m, test)).mean())  # minus log loss, so higher is better

    def mean_score(d):
        return np.mean([evaluate(d.sample(frac=1, replace=True, random_state=s), s) for s in range(500, 510)])

    # What fixing the planted fault is really worth, measured directly.
    worth = 0.0 if fault == "harmless" else mean_score(_revert(old, new, "id", extra.loc[hit, "id"])) - mean_score(new)
    t = time.perf_counter()
    rep = blame(old, new, "id", evaluate, columns=COLS, random_state=seed)
    took = time.perf_counter() - t

    model, ch = fit(old), diff(old, new, "id")
    loss = pd.Series(-np.log(true_class_prob(model, extra)), index=extra["id"]).loc[ch.index].to_numpy()
    pool, _ = _slices(ch, COLS, 14)
    for a in [n for n in pool if n.startswith("month")]:
        for b in [n for n in pool if n.startswith("scanner")]:
            if (pool[a] & pool[b]).sum() >= 14:
                pool[f"{a} and {b}"] = pool[a] & pool[b]
    base = max(pool, key=lambda n: loss[pool[n]].mean())
    # A pair inside the faulty scanner points at the right scanner, so count it as a hit for both.
    right = lambda s: s is not None and (s == truth or (fault != "two-column fault" and s.endswith(truth)))
    if fault == "harmless":
        right = lambda s: False
    return dict(fault=fault, update="with new digit" if novel else "plain", rowblame=right(rep.slice), baseline=right(base),
                wrong_blame=rep.blamed and not right(rep.slice), exact=rep.slice == truth,
                worth=worth, change=rep.change, trainings=rep.trainings, seconds=took)


if __name__ == "__main__":
    metric = sys.argv[1] if len(sys.argv) > 1 else "log loss"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    jobs = [(f, nov, 50_000 + 1000 * i + s, metric) for i, f in enumerate(FAULTS) for nov in (False, True) for s in range(n)]
    res = pd.DataFrame(Parallel(n_jobs=22)(delayed(trial)(*j) for j in jobs))
    g = res.groupby(["fault", "update"], sort=False)
    print(g[["rowblame", "baseline", "wrong_blame", "exact"]].sum().assign(of=n).to_string())
    print(g[["change", "worth", "trainings", "seconds"]].mean().round(3).to_string())
    real = res[res["worth"] >= 0.01]
    print(f"faults worth at least 0.01: rowblame {real['rowblame'].sum()}/{len(real)}, baseline {real['baseline'].sum()}/{len(real)}")
