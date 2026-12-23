import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from rowblame import blame, diff
from rowblame.core import CHANGE, COLUMNS, _revert


def make(n, seed, start=0):
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, 3))
    return pd.DataFrame({"id": np.arange(start, start + n), "a": x[:, 0], "b": x[:, 1], "c": x[:, 2],
                         "source": r.choice(["web", "app", "shop"], n), "y": (x[:, 0] + x[:, 1] + r.normal(0, .5, n) > 0).astype(int)})


TEST = make(1500, 99)


def evaluate(train, seed):
    f = ["a", "b", "c"]
    return LogisticRegression().fit(train[f], train["y"]).score(TEST[f], TEST["y"])


def test_diff_and_revert_round_trip():
    old = make(20, 0)
    new = old.iloc[2:].copy()
    new.loc[5, "a"] = 9.0
    new = pd.concat([new, make(3, 1, start=100)], ignore_index=True)
    d = diff(old, new, "id")
    assert d[CHANGE].value_counts().to_dict() == {"added": 3, "removed": 2, "modified": 1}
    assert d.loc[5, COLUMNS] == "a"
    back = _revert(old, new, "id", d.index).sort_values("id").reset_index(drop=True)
    pd.testing.assert_frame_equal(back, old)


def test_blames_the_corrupted_source():
    old, extra = make(400, 1), make(900, 2, start=1000)
    bad = extra["source"] == "shop"
    extra.loc[bad, "y"] = 1 - extra.loc[bad, "y"]
    r = blame(old, pd.concat([old, extra]), "id", evaluate, columns=["source"])
    assert r.blamed and r.slice == "source = 'shop'" and "shop" in str(r)
    assert set(r.rows) == set(extra.loc[bad, "id"]) and r.gain_ci[0] > 0


def test_finds_a_harmful_slice_inside_a_helpful_update():
    old, extra = make(12, 5), make(900, 2, start=1000)
    bad = extra["source"] == "shop"
    extra.loc[bad, "y"] = 1 - extra.loc[bad, "y"]
    r = blame(old, pd.concat([old, extra]), "id", evaluate, columns=["source"])
    assert r.change > 0 and r.slice == "source = 'shop'"


def test_harmless_update_is_not_blamed():
    old = make(400, 1)
    r = blame(old, pd.concat([old, make(400, 2, start=1000)]), "id", evaluate, columns=["source"])
    assert not r.blamed and r.slice is None


def test_bad_input():
    old = make(20, 0)
    with pytest.raises(ValueError, match="identical"):
        blame(old, old, "id", evaluate)
    with pytest.raises(ValueError, match="duplicate"):
        diff(old, pd.concat([old, old]), "id")
    with pytest.raises(ValueError, match="same columns"):
        diff(old, old.drop(columns="a"), "id")


def test_wholly_bad_update_is_reported_with_what_its_rows_share():
    old, extra = make(400, 1), make(900, 2, start=1000)
    extra["y"], extra["source"] = 1 - extra["y"], "shop"
    r = blame(old, pd.concat([old, extra]), "id", evaluate, columns=["source"])
    assert not r.blamed and r.update_hurts
    assert "harmful" in str(r) and "source = 'shop'" in str(r)


def log_loss_score(train, seed):
    f = ["a", "b", "c"]
    p = LogisticRegression().fit(train[f], train["y"]).predict_proba(TEST[f])
    return float(np.log(p[np.arange(len(TEST)), TEST["y"]]).mean())


def test_two_column_slice_with_spaces_in_the_names():
    old, extra = make(400, 1), make(1200, 2, start=1000)
    for d, s in ((old, 5), (extra, 6)):
        r = np.random.default_rng(s)
        d["vendor name"], d["vendor city"] = r.choice(["p", "q"], len(d)), r.choice(["k", "l"], len(d))
    bad = (extra["vendor name"] == "p") & (extra["vendor city"] == "k")
    extra.loc[bad, "y"] = 1 - extra.loc[bad, "y"]
    r = blame(old, pd.concat([old, extra]), "id", log_loss_score, columns=["vendor name", "vendor city"])
    assert r.slice == "vendor city = 'k' and vendor name = 'p'"


def test_dates_are_sliced_into_ranges():
    old, extra = make(400, 1), make(800, 2, start=1000)
    old["day"] = pd.Timestamp("2026-01-01")
    extra["day"] = pd.Timestamp("2026-02-01") + pd.to_timedelta(np.arange(800) % 80, "D")
    bad = extra["day"] >= "2026-04-02"  # the last quarter of the dates
    extra.loc[bad, "y"] = 1 - extra.loc[bad, "y"]
    r = blame(old, pd.concat([old, extra]), "id", log_loss_score, columns=["day"])
    assert r.blamed and set(r.rows) == set(extra.loc[bad, "id"])


def test_finds_a_modified_slice():
    old = make(900, 3)
    new = old.copy()
    new.loc[new["source"] == "app", "y"] = 1 - new.loc[new["source"] == "app", "y"]  # harmful
    new.loc[new["source"] == "web", "c"] += 0.01  # harmless
    r = blame(old, new, "id", log_loss_score, columns=["source"])
    assert r.blamed and set(r.rows) == set(old.loc[old["source"] == "app", "id"])


def test_clear_errors():
    old = make(60, 0)
    new = pd.concat([old, make(60, 1, start=100)])
    with pytest.raises(ValueError, match="cannot slice on"):
        blame(old, new, "id", evaluate, columns=["nope"])
    with pytest.raises(ValueError, match="finite"):
        blame(old, new, "id", lambda t, s: float("nan"), columns=["source"])
    with pytest.warns(UserWarning, match="too many"):
        old["note"], new["note"] = "n", [f"n{i}" for i in range(120)]
        blame(old, new, "id", evaluate, columns=["note"])
