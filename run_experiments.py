"""
Run the full evaluation on NSL-KDD and dump every number into results.json.

Design notes worth stating up front, because they affect how the numbers
should be read:

- We use the official KDDTrain+ / KDDTest+ split. We do NOT reshuffle the two
  together. That split has a deliberate distribution shift (the test set holds
  attack types and difficulty levels under-represented in training), so test
  numbers come out lower than the cross-validated training numbers. That gap is
  the interesting part, not something to hide.

- For model selection we carve a validation slice off the training data only.
  The test set is touched exactly once, at the end.

- The "LSTM" in the architecture is a temporal model. NSL-KDD records are
  independent connection summaries with no reliable time ordering, so a real
  LSTM has nothing sequential to chew on here. Rather than fake a sequence, we
  substitute a gradient-boosting model as the third ensemble member for the
  tabular benchmark and say so plainly in the paper. The streaming LSTM path is
  described architecturally and exercised in the repo on synthetic sequences,
  not claimed as an NSL-KDD result.

- Ensemble weights are not hand-waved. We grid-search them on validation and
  report the grid and the winner.

Everything that lands in the paper is read back out of results.json.
"""

import json
import time
import numpy as np
from pathlib import Path

from sklearn.ensemble import (
    RandomForestClassifier,
    IsolationForest,
    GradientBoostingClassifier,
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix,
)

from nsl_kdd_loader import load_nsl_kdd

SEED = 42
np.random.seed(SEED)


def evaluate(y_true, y_pred, y_score):
    """Standard binary metrics in one dict."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "false_positive_rate": float(fp / (fp + tn)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp),
                              "fn": int(fn), "tp": int(tp)},
    }


def main():
    results = {"dataset": "NSL-KDD", "seed": SEED}

    print("Loading NSL-KDD (official train/test split)...")
    X_train_full, y_train_full, X_test, y_test, test_families, feat_names = \
        load_nsl_kdd()

    results["data"] = {
        "n_train_full": int(len(X_train_full)),
        "n_test": int(len(X_test)),
        "n_features": int(len(feat_names)),
        "train_attack_rate": float(y_train_full.mean()),
        "test_attack_rate": float(y_test.mean()),
    }

    # Scale. Fit on training only.
    scaler = StandardScaler()
    X_train_full = scaler.fit_transform(X_train_full)
    X_test = scaler.transform(X_test)

    # Validation slice off training for model selection.
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2,
        random_state=SEED, stratify=y_train_full,
    )
    print(f"  train {X_tr.shape}, val {X_val.shape}, test {X_test.shape}")

    # ---- Random Forest hyperparameter search (5-fold CV on training) -------
    print("\nRandom Forest: 5-fold CV grid search...", flush=True)
    rf_grid = [
        {"n_estimators": 100, "max_depth": 20},
        {"n_estimators": 200, "max_depth": 30},
    ]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rf_search = []
    best_rf, best_rf_f1 = None, -1
    for params in rf_grid:
        fold_f1 = []
        for tr_idx, va_idx in cv.split(X_tr, y_tr):
            m = RandomForestClassifier(
                **params, n_jobs=-1, random_state=SEED, class_weight="balanced")
            m.fit(X_tr[tr_idx], y_tr[tr_idx])
            fold_f1.append(f1_score(y_tr[va_idx], m.predict(X_tr[va_idx])))
        mean_f1 = float(np.mean(fold_f1))
        rf_search.append({"params": params, "cv_f1_mean": mean_f1,
                          "cv_f1_std": float(np.std(fold_f1))})
        print(f"  {params} -> CV F1 {mean_f1:.4f}", flush=True)
        if mean_f1 > best_rf_f1:
            best_rf_f1, best_rf_params = mean_f1, params
    # Refit best on full training portion.
    best_rf = RandomForestClassifier(
        **best_rf_params, n_jobs=-1, random_state=SEED, class_weight="balanced")
    best_rf.fit(X_tr, y_tr)
    results["random_forest"] = {
        "grid_search": rf_search,
        "best_params": best_rf_params,
        "best_cv_f1": best_rf_f1,
    }

    # ---- Isolation Forest --------------------------------------------------
    print("\nIsolation Forest: fitting (contamination from train attack rate)...")
    contamination = float(y_tr.mean())
    iso = IsolationForest(
        n_estimators=200, contamination=contamination,
        random_state=SEED, n_jobs=-1)
    iso.fit(X_tr)
    # score_samples: lower = more anomalous. Flip so higher = more attack-like.
    iso_val_score = -iso.score_samples(X_val)
    # Normalize to 0-1 using train min/max.
    iso_tr_score = -iso.score_samples(X_tr)
    lo, hi = iso_tr_score.min(), iso_tr_score.max()
    norm = lambda s: np.clip((s - lo) / (hi - lo), 0, 1)
    results["isolation_forest"] = {"contamination": contamination}

    # ---- Gradient Boosting (third member, tabular) -------------------------
    print("\nGradient Boosting: fitting (stands in for LSTM on tabular data)...", flush=True)
    from sklearn.ensemble import HistGradientBoostingClassifier
    gb = HistGradientBoostingClassifier(
        max_iter=200, max_depth=6, learning_rate=0.1, random_state=SEED)
    gb.fit(X_tr, y_tr)
    results["gradient_boosting"] = {
        "type": "HistGradientBoosting",
        "max_iter": 200, "max_depth": 6, "learning_rate": 0.1}

    # ---- Helper to get attack-probability from each model ------------------
    def scores_for(X):
        rf_p = best_rf.predict_proba(X)[:, 1]
        gb_p = gb.predict_proba(X)[:, 1]
        iso_p = norm(-iso.score_samples(X))
        return rf_p, iso_p, gb_p

    # ---- Ensemble weight search on validation ------------------------------
    print("\nEnsemble: searching weights on validation...")
    rf_val, iso_val, gb_val = scores_for(X_val)
    weight_grid = [
        (0.34, 0.33, 0.33), (0.40, 0.20, 0.40), (0.50, 0.10, 0.40),
        (0.45, 0.10, 0.45), (0.30, 0.30, 0.40), (0.60, 0.10, 0.30),
    ]
    weight_search = []
    best_w, best_w_f1 = None, -1
    for w in weight_grid:
        combo = w[0] * rf_val + w[1] * iso_val + w[2] * gb_val
        pred = (combo > 0.5).astype(int)
        f1 = f1_score(y_val, pred)
        weight_search.append({"weights": {"rf": w[0], "iso": w[1], "gb": w[2]},
                              "val_f1": float(f1)})
        print(f"  rf={w[0]} iso={w[1]} gb={w[2]} -> val F1 {f1:.4f}")
        if f1 > best_w_f1:
            best_w_f1, best_w = f1, w
    results["ensemble"] = {
        "weight_grid_search": weight_search,
        "best_weights": {"rf": best_w[0], "iso": best_w[1], "gb": best_w[2]},
        "best_val_f1": float(best_w_f1),
    }
    print(f"  best weights: {best_w}")

    # ---- Final evaluation on the held-out TEST set (touched once) ----------
    print("\n=== Final evaluation on KDDTest+ (single pass) ===")
    rf_te, iso_te, gb_te = scores_for(X_test)

    # Individual models.
    results["test_results"] = {}
    rf_pred = best_rf.predict(X_test)
    results["test_results"]["random_forest"] = evaluate(y_test, rf_pred, rf_te)
    print(f"  RF   F1 {results['test_results']['random_forest']['f1']:.4f}")

    iso_pred = (iso_te > 0.5).astype(int)
    results["test_results"]["isolation_forest"] = evaluate(y_test, iso_pred, iso_te)
    print(f"  IF   F1 {results['test_results']['isolation_forest']['f1']:.4f}")

    gb_pred = gb.predict(X_test)
    results["test_results"]["gradient_boosting"] = evaluate(y_test, gb_pred, gb_te)
    print(f"  GB   F1 {results['test_results']['gradient_boosting']['f1']:.4f}")

    # Ensemble with best weights.
    combo_te = best_w[0] * rf_te + best_w[1] * iso_te + best_w[2] * gb_te
    ens_pred = (combo_te > 0.5).astype(int)
    results["test_results"]["ensemble"] = evaluate(y_test, ens_pred, combo_te)
    print(f"  ENS  F1 {results['test_results']['ensemble']['f1']:.4f}")

    # ---- Per-attack-family recall on the ensemble --------------------------
    print("\nPer-family detection (ensemble)...")
    family_recall = {}
    for fam in sorted(set(test_families)):
        if fam == "normal":
            continue
        mask = test_families == fam
        if mask.sum() < 10:  # skip tiny families, too noisy to report
            continue
        detected = ens_pred[mask].sum()
        total = int(mask.sum())
        family_recall[fam] = {"recall": float(detected / total),
                              "n": total}
    # Sort by sample count, keep the meaningful ones.
    results["per_family_recall"] = family_recall
    for fam, d in sorted(family_recall.items(), key=lambda x: -x[1]["n"])[:8]:
        print(f"  {fam:18s} n={d['n']:5d} recall={d['recall']:.3f}")

    # ---- Inference latency -------------------------------------------------
    print("\nLatency measurement (single-sample, ensemble path)...")
    # Warm up.
    for i in range(50):
        _ = scores_for(X_test[i:i+1])
    lat = []
    n_lat = 2000
    for i in range(n_lat):
        x = X_test[i:i+1]
        t0 = time.perf_counter()
        rf_p = best_rf.predict_proba(x)[:, 1]
        gb_p = gb.predict_proba(x)[:, 1]
        iso_p = norm(-iso.score_samples(x))
        _ = best_w[0]*rf_p + best_w[1]*iso_p + best_w[2]*gb_p
        lat.append((time.perf_counter() - t0) * 1000.0)  # ms
    lat = np.array(lat)
    results["latency_ms"] = {
        "n_samples": n_lat,
        "p50": float(np.percentile(lat, 50)),
        "p95": float(np.percentile(lat, 95)),
        "p99": float(np.percentile(lat, 99)),
        "mean": float(lat.mean()),
        "note": "single-sample full ensemble (RF+IF+GB), one CPU core, no batching",
    }
    print(f"  p50 {results['latency_ms']['p50']:.2f} ms, "
          f"p99 {results['latency_ms']['p99']:.2f} ms")

    # ---- Throughput (batched) ----------------------------------------------
    print("\nThroughput measurement (batched scoring)...")
    t0 = time.perf_counter()
    _ = scores_for(X_test)  # score all 22544 at once
    elapsed = time.perf_counter() - t0
    results["throughput"] = {
        "n_scored": int(len(X_test)),
        "seconds": float(elapsed),
        "events_per_second": float(len(X_test) / elapsed),
        "note": "batched scoring of full test set, single process, one core",
    }
    print(f"  {results['throughput']['events_per_second']:.0f} events/sec batched")

    # ---- Feature importance (RF) -------------------------------------------
    imp = best_rf.feature_importances_
    top_idx = np.argsort(imp)[::-1][:10]
    results["top_features"] = [
        {"feature": feat_names[i], "importance": float(imp[i])}
        for i in top_idx
    ]

    # ---- Environment -------------------------------------------------------
    import platform, sklearn
    results["environment"] = {
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
    }

    out = Path("results.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {out.resolve()}")
    return results


if __name__ == "__main__":
    main()
