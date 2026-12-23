"""Blame a slice of a data update by reverting it and retraining.

1. Diff the two versions into added, removed and modified rows.
2. Describe the changed rows with simple slices, such as source = "vendor_b".
3. Revert each slice, retrain, and keep the ones that recover most of the lost score.
4. Confirm the winner with fresh seeds against reverting random changed rows of the same number.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

CHANGE, COLUMNS = "(change type)", "(changed columns)"


@dataclass
class Report:
    blamed: bool
    change: float  # score of the new data minus score of the old data
    change_ci: tuple[float, float]
    slice: str | None = None
    rows: np.ndarray | None = None  # keys of the changed rows in the slice
    gain: float | None = None  # score gained by reverting only this slice
    gain_ci: tuple[float, float] | None = None
    vs_random_ci: tuple[float, float] | None = None  # gain over reverting random changed rows
    update_hurts: bool = False  # the update as a whole lowers the score by at least min_gain
    shared: str = ""  # values that every changed row has in common
    trainings: int = 0

    def __str__(self):
        out = [f"whole update changed the score by {self.change:+.4f} (95% CI {self.change_ci[0]:+.4f} to {self.change_ci[1]:+.4f})"]
        if self.blamed:
            out += [f"harmful slice: {self.slice} ({len(self.rows)} changed rows)",
                    f"reverting it changes the score by {self.gain:+.4f} (95% CI {self.gain_ci[0]:+.4f} to {self.gain_ci[1]:+.4f})",
                    f"compared with reverting as many random changed rows: 95% CI {self.vs_random_ci[0]:+.4f} to {self.vs_random_ci[1]:+.4f}"]
        elif self.update_hurts:
            out.append("the update as a whole is harmful, and no single slice of it explains why")
            if self.shared:
                out.append(f"every changed row has: {self.shared}")
        else:
            out.append("nothing clearly harmful found")
        return "\n".join(out + [f"models trained: {self.trainings}"])


def diff(old: pd.DataFrame, new: pd.DataFrame, key: str) -> pd.DataFrame:
    """One row per changed key, with its attributes, change type and changed columns."""
    for name, df in (("old", old), ("new", new)):
        if key not in df:
            raise ValueError(f"{name} data has no column {key!r}")
        if df[key].duplicated().any():
            raise ValueError(f"{name} data has duplicate values in key column {key!r}")
    if set(old.columns) != set(new.columns):
        raise ValueError("old and new data must have the same columns")
    o, n = old.set_index(key), new.set_index(key)[[c for c in old.columns if c != key]]
    both = n.index.intersection(o.index)
    a, b = o.loc[both], n.loc[both]
    neq = pd.DataFrame({c: ((a[c] != b[c]) & ~(a[c].isna() & b[c].isna())).to_numpy(bool) for c in o.columns}, index=both)
    mod = both[neq.any(axis=1)]
    added, removed = n.index.difference(o.index, sort=False), o.index.difference(n.index, sort=False)
    out = pd.concat([n.loc[added].assign(**{CHANGE: "added", COLUMNS: ""}),
                     o.loc[removed].assign(**{CHANGE: "removed", COLUMNS: ""}),
                     n.loc[mod].assign(**{CHANGE: "modified", COLUMNS: [", ".join(neq.columns[r]) for r in neq.loc[mod].to_numpy()]})])
    return out.rename_axis(key)


def _revert(old, new, key, keys):
    """The new data with the changes to `keys` undone."""
    keys = pd.Index(keys)
    return pd.concat([new[~new[key].isin(keys)], old[old[key].isin(keys)]], ignore_index=True)


def _slices(changes, columns, min_rows, bins=4):
    """Return {name: row mask} and {name: column}, leaving out repeats and slices covering every change."""
    out, source = {}, {}
    for c in columns:
        s = changes[c]
        ordered = pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s)
        if ordered and not pd.api.types.is_bool_dtype(s) and s.nunique() > 12:
            cats = pd.qcut(s, bins, duplicates="drop")
            named = {f"{c} in {iv}": (cats == iv).to_numpy(bool) for iv in cats.cat.categories}
        elif s.nunique() <= 50:
            named = {f"{c} = {v!r}" if isinstance(v, str) else f"{c} = {v}": (s == v).to_numpy(bool) for v in s.dropna().unique()}
        else:
            warnings.warn(f"column {c!r} has {s.nunique()} text values, too many to slice on; skipped", stacklevel=3)
            continue
        if s.isna().any():
            named[f"{c} is missing"] = s.isna().to_numpy(bool)
        out.update(named)
        source.update(dict.fromkeys(named, c))
    seen, unique = set(), {}
    for name, m in out.items():
        if min_rows <= m.sum() < len(m) and m.tobytes() not in seen:
            seen.add(m.tobytes())
            unique[name] = m
    return unique, source


def _ci(x):
    x = np.asarray(x, float)
    half = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - half), float(x.mean() + half)


def blame(old, new, key, evaluate, columns=None, seeds=10, min_gain=0.01, min_rows=None, n_jobs=1, random_state=0) -> Report:
    """Find the slice of the old -> new update that hurts `evaluate`, even if the update helps overall.

    evaluate(train, seed) trains on `train` and returns a score on a FIXED test set, higher is better.
    Training data is bootstrapped per seed, so the intervals include training noise. They do not
    include test-set noise: set min_gain to the smallest score change you would act on.
    """
    changes = diff(old, new, key)
    if changes.empty:
        raise ValueError("old and new data are identical")
    if seeds < 3:
        raise ValueError("seeds must be at least 3")
    if columns is not None and (unknown := [c for c in columns if c not in old.columns or c == key]):
        raise ValueError(f"cannot slice on {unknown}: not in the data, or the key column")
    columns = [*(columns if columns is not None else [c for c in old.columns if c != key]), CHANGE, COLUMNS]
    min_rows = min_rows or max(5, len(changes) // 50)
    keys = changes.index.to_numpy()
    rng = np.random.default_rng(random_state)
    trained = 0

    def score(jobs):  # jobs: (dataset, seed)
        nonlocal trained
        trained += len(jobs)
        def one(df, seed):
            return float(evaluate(df.sample(frac=1, replace=True, random_state=seed).reset_index(drop=True), seed))
        got = np.array(Parallel(n_jobs=n_jobs)(delayed(one)(d, s) for d, s in jobs))
        if not np.isfinite(got).all():
            raise ValueError("evaluate returned a score that is not a finite number")
        return got

    def reverted(mask):
        return _revert(old, new, key, keys[mask])

    fresh = [10_000 + s for s in range(seeds)]  # never used while searching
    base = score([(d, s) for d in (old, new) for s in fresh]).reshape(2, -1)
    change, change_ci = float((base[1] - base[0]).mean()), _ci(base[1] - base[0])
    shared = ", ".join(f"{c} = {changes[c].iloc[0]!r}" for c in columns
                       if changes[c].notna().all() and changes[c].nunique() == 1 and str(changes[c].iloc[0]))

    def nothing():
        hurts = change <= -min_gain and change_ci[1] < 0
        return Report(False, change, change_ci, update_hurts=hurts, shared=shared, trainings=trained)

    def race(pool):
        """Successive halving: more seeds for fewer slices. Returns {name: mean score}."""
        totals, used = {n: [] for n in pool}, 0
        for n_seeds in (2, 3, 5):
            got = score([(reverted(pool[n]), used + s) for n in totals for s in range(n_seeds)]).reshape(len(totals), -1)
            for n, g in zip(totals, got):
                totals[n].extend(g)
            used += n_seeds
            keep = sorted(totals, key=lambda n: -np.mean(totals[n]))[:max(3, len(totals) // 3)]
            totals = {n: totals[n] for n in keep}
        return {n: float(np.mean(v)) for n, v in totals.items()}

    singles, column = _slices(changes, columns, min_rows)
    if not singles:
        return nothing()
    first = race(singles)
    pool = {n: singles[n] for n in first}
    for a in first:
        for b, m in singles.items():
            both = singles[a] & m
            if column[a] != column[b] and min_rows <= both.sum() < 0.9 * min(singles[a].sum(), m.sum()):
                pool.setdefault(" and ".join(sorted((a, b))), both)
    final = race(pool)
    # Prefer the smallest slice that gains nearly as much as the best one.
    start = float(score([(new, s) for s in range(10)]).mean())
    best = max(final.values())
    slack = 0.15 * max(best - start, 0)
    name = min((n for n in final if final[n] >= best - slack), key=lambda n: pool[n].sum())
    mask = pool[name]

    def random_mask():
        m = np.zeros(len(mask), bool)
        m[rng.choice(len(mask), mask.sum(), replace=False)] = True
        return m

    fixed = score([(reverted(mask), s) for s in fresh])
    control = score([(reverted(random_mask()), s) for s in fresh])
    gain, gain_ci, vs_random = float((fixed - base[1]).mean()), _ci(fixed - base[1]), _ci(fixed - control)
    if gain < min_gain or gain_ci[0] <= 0 or vs_random[0] <= 0:
        return nothing()
    return Report(True, change, change_ci, name, keys[mask], gain, gain_ci, vs_random,
                  change <= -min_gain and change_ci[1] < 0, shared, trained)
