"""
Statistical significance tests the reviewer asked for.

The concern: the paper compares 79.84% (ensemble) vs 80.39% (gradient boosting)
and 0.790 vs 0.797 F1. These are tiny differences. A reviewer will ask whether
they are statistically significant or just noise. This script answers that with:

1. McNemar's test on the paired predictions of each model pair on the test set.
   McNemar's is the correct test for comparing two classifiers on the same test
   set, because it works on the discordant pairs (cases where one model is right
   and the other wrong).

2. Bootstrap confidence intervals for F1, accuracy, precision, and recall of each
   model, by resampling the test set 2000 times with replacement.

Same seed, same official split, same preprocessing as run_experiments.py.
Writes statistical_tests.json.
"""

import json
import numpy as np
from pathlib import Path

from sklearn.ensemble import (
    RandomForestClassifier, IsolationForest, HistGradientBoostingClassifier)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

from nsl_kdd_loader import load_nsl_kdd

SEED = 42
np.random.seed(SEED)
N_BOOTSTRAP = 2000


def mcnemar_test(y_true, pred_a, pred_b):
    """McNemar's test on two classifiers' predictions over the same test set.

    Builds the 2x2 contingency table of correct/incorrect for the two models
    and reports the statistic with continuity correction plus an exact binomial
    p-value on the discordant pairs.
    """
    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)

    # Discordant pairs.
    a_right_b_wrong = int(np.sum(correct_a & ~correct_b))
    a_wrong_b_right = int(np.sum(~correct_a & correct_b))
    both_right = int(np.sum(correct_a & correct_b))
    both_wrong = int(np.sum(~correct_a & ~correct_b))

    n_discordant = a_right_b_wrong + a_wrong_b_right

    # McNemar statistic with continuity correction.
    if n_discordant == 0:
        stat = 0.0
        p_chi = 1.0
    else:
        stat = (abs(a_right_b_wrong - a_wrong_b_right) - 1.0) ** 2 / n_discordant
        # Chi-square with 1 df survival function.
        from math import erf, sqrt
        # Use exact binomial instead for the p-value, more robust for small n.
        p_chi = None

    # Exact binomial two-sided p-value on discordant pairs.
    # Under H0 each discordant pair is equally likely to favor a or b (p=0.5).
    from math import comb
    k = min(a_right_b_wrong, a_wrong_b_right)
    n = n_discordant
    if n == 0:
        p_exact = 1.0
    else:
        tail = sum(comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
        p_exact = min(1.0, 2.0 * tail)

    return {
        "both_correct": both_right,
        "both_wrong": both_wrong,
        "a_right_b_wrong": a_right_b_wrong,
        "a_wrong_b_right": a_wrong_b_right,
        "n_discordant": n_discordant,
        "mcnemar_statistic_cc": float(stat),
        "p_value_exact_binomial": float(p_exact),
    }


def bootstrap_ci(y_true, pred, n_boot=N_BOOTSTRAP, seed=SEED):
    """Percentile bootstrap 95% CIs for accuracy, precision, recall, F1."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    accs, precs, recs, f1s = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = pred[idx]
        # Guard against degenerate resamples with one class only.
        if yt.sum() == 0 or yt.sum() == n:
            continue
        accs.append(accuracy_score(yt, yp))
        precs.append(precision_score(yt, yp, zero_division=0))
        recs.append(recall_score(yt, yp, zero_division=0))
        f1s.append(f1_score(yt, yp, zero_division=0))

    def ci(vals):
        arr = np.array(vals)
        return {
            "mean": float(arr.mean()),
            "ci_lower_2.5": float(np.percentile(arr, 2.5)),
            "ci_upper_97.5": float(np.percentile(arr, 97.5)),
        }

    return {
        "accuracy": ci(accs),
        "precision": ci(precs),
        "recall": ci(recs),
        "f1": ci(f1s),
    }


def main():
    out = {"seed": SEED, "n_bootstrap": N_BOOTSTRAP}

    X_train_full, y_train_full, X_test, y_test, test_families, feat_names = \
        load_nsl_kdd()

    scaler = StandardScaler()
    X_train_full = scaler.fit_transform(X_train_full)
    X_test = scaler.transform(X_test)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2,
        random_state=SEED, stratify=y_train_full)

    rf = RandomForestClassifier(
        n_estimators=200, max_depth=30, n_jobs=-1,
        random_state=SEED, class_weight="balanced").fit(X_tr, y_tr)
    iso = IsolationForest(
        n_estimators=200, contamination=float(y_tr.mean()),
        random_state=SEED, n_jobs=-1).fit(X_tr)
    gb = HistGradientBoostingClassifier(
        max_iter=200, max_depth=6, learning_rate=0.1,
        random_state=SEED).fit(X_tr, y_tr)

    iso_tr = -iso.score_samples(X_tr)
    lo, hi = iso_tr.min(), iso_tr.max()
    iso_norm = lambda X: np.clip((-iso.score_samples(X) - lo) / (hi - lo), 0, 1)

    rf_te = rf.predict_proba(X_test)[:, 1]
    gb_te = gb.predict_proba(X_test)[:, 1]
    iso_te = iso_norm(X_test)

    # Hard predictions.
    rf_pred = (rf_te > 0.5).astype(int)
    gb_pred = (gb_te > 0.5).astype(int)
    w = {"rf": 0.5, "iso": 0.1, "gb": 0.4}
    ens_score = w["rf"] * rf_te + w["iso"] * iso_te + w["gb"] * gb_te
    ens_pred = (ens_score > 0.5).astype(int)

    # ---- McNemar's tests ----
    out["mcnemar"] = {
        "ensemble_vs_gradient_boosting": mcnemar_test(y_test, ens_pred, gb_pred),
        "ensemble_vs_random_forest": mcnemar_test(y_test, ens_pred, rf_pred),
        "gradient_boosting_vs_random_forest": mcnemar_test(y_test, gb_pred, rf_pred),
    }

    print("McNEMAR'S TESTS (paired, on test set):")
    for name, r in out["mcnemar"].items():
        print(f"  {name}:")
        print(f"    discordant pairs: {r['n_discordant']} "
              f"(A>B: {r['a_right_b_wrong']}, B>A: {r['a_wrong_b_right']})")
        print(f"    exact binomial p-value: {r['p_value_exact_binomial']:.4f}")

    # ---- Bootstrap CIs ----
    out["bootstrap_ci"] = {
        "ensemble": bootstrap_ci(y_test, ens_pred),
        "gradient_boosting": bootstrap_ci(y_test, gb_pred),
        "random_forest": bootstrap_ci(y_test, rf_pred),
    }

    print("\nBOOTSTRAP 95% CONFIDENCE INTERVALS (2000 resamples):")
    for model, m in out["bootstrap_ci"].items():
        print(f"  {model}:")
        for metric, c in m.items():
            print(f"    {metric:9s} {c['mean']:.4f} "
                  f"[{c['ci_lower_2.5']:.4f}, {c['ci_upper_97.5']:.4f}]")

    Path("statistical_tests.json").write_text(json.dumps(out, indent=2))
    print("\nWrote statistical_tests.json")


if __name__ == "__main__":
    main()
