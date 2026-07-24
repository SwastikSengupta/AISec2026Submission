"""
Two follow-up experiments the reviewer asked for:

1. Ablation. Take the full three-model ensemble and knock out one member at a
   time, re-normalizing the remaining weights, and measure test F1. This shows
   how much each member actually contributes on the held-out set, not on the
   training distribution where everything looks fine.

2. Isolation Forest post-mortem. Instead of saying "it failed because the
   attacks look normal," show it. For a missed-completely R2L family
   (guess_passwd) and a caught-perfectly DoS family (neptune), compare their
   feature distributions against normal traffic, and report where each sits in
   the Isolation Forest anomaly-score distribution relative to normal. If the
   missed family overlaps normal traffic in both feature space and anomaly
   score, that is the mechanism, demonstrated rather than asserted.

Same seed, same official split, same preprocessing as run_experiments.py.
Writes ablation_results.json.
"""

import json
import numpy as np
from pathlib import Path

from sklearn.ensemble import (
    RandomForestClassifier, IsolationForest, HistGradientBoostingClassifier)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score

from nsl_kdd_loader import load_nsl_kdd

SEED = 42
np.random.seed(SEED)


def metrics(y, pred):
    return {
        "precision": float(precision_score(y, pred)),
        "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)),
    }


def main():
    out = {"seed": SEED}

    X_train_full, y_train_full, X_test, y_test, test_families, feat_names = \
        load_nsl_kdd()

    scaler = StandardScaler()
    X_train_full = scaler.fit_transform(X_train_full)
    X_test = scaler.transform(X_test)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2,
        random_state=SEED, stratify=y_train_full)

    # Train the three members with the same configs used in the main run.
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

    # ---- 1. Ablation -------------------------------------------------------
    # Full weights from the main run.
    w = {"rf": 0.5, "iso": 0.1, "gb": 0.4}
    scores = {"rf": rf_te, "iso": iso_te, "gb": gb_te}

    def ensemble_f1(active_weights):
        total = sum(active_weights.values())
        combo = sum((wt / total) * scores[k] for k, wt in active_weights.items())
        pred = (combo > 0.5).astype(int)
        return metrics(y_test, pred)

    ablation = {}
    ablation["full (RF+IF+GB)"] = ensemble_f1(w)
    ablation["drop IF (RF+GB)"] = ensemble_f1({"rf": w["rf"], "gb": w["gb"]})
    ablation["drop GB (RF+IF)"] = ensemble_f1({"rf": w["rf"], "iso": w["iso"]})
    ablation["drop RF (IF+GB)"] = ensemble_f1({"iso": w["iso"], "gb": w["gb"]})
    # Single members for completeness.
    ablation["RF only"] = metrics(y_test, (rf_te > 0.5).astype(int))
    ablation["GB only"] = metrics(y_test, (gb_te > 0.5).astype(int))
    ablation["IF only"] = metrics(y_test, (iso_te > 0.5).astype(int))
    out["ablation"] = ablation

    print("ABLATION (test set):")
    for name, m in ablation.items():
        print(f"  {name:18s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")

    # ---- 2. Isolation Forest post-mortem -----------------------------------
    # Anomaly score by group: normal, neptune (caught), guess_passwd (missed).
    iso_score_test = iso_norm(X_test)
    groups = {}
    for name, fam in [("normal", "normal"), ("neptune", "neptune"),
                      ("guess_passwd", "guess_passwd")]:
        mask = (test_families == fam)
        s = iso_score_test[mask]
        groups[name] = {
            "n": int(mask.sum()),
            "anomaly_score_mean": float(s.mean()),
            "anomaly_score_median": float(np.median(s)),
            "anomaly_score_std": float(s.std()),
            "pct_above_0.5": float((s > 0.5).mean()),
        }
    out["iso_anomaly_score_by_group"] = groups

    print("\nISOLATION FOREST anomaly-score distribution by group:")
    for name, g in groups.items():
        print(f"  {name:14s} n={g['n']:5d} mean={g['anomaly_score_mean']:.3f} "
              f"median={g['anomaly_score_median']:.3f} "
              f">0.5={g['pct_above_0.5']:.1%}")

    # Feature-space overlap: compare a few top features across the three groups.
    # Use the raw (pre-scaled) values would be nicer, but we only kept scaled.
    # Scaled means are still interpretable as standard deviations from train mean.
    key_feats = ["src_bytes", "dst_bytes", "count", "logged_in",
                 "same_srv_rate", "dst_host_srv_count"]
    idx = {f: feat_names.index(f) for f in key_feats if f in feat_names}
    feat_compare = {}
    for name, fam in [("normal", "normal"), ("neptune", "neptune"),
                      ("guess_passwd", "guess_passwd")]:
        mask = (test_families == fam)
        feat_compare[name] = {
            f: float(X_test[mask, i].mean()) for f, i in idx.items()}
    out["feature_means_scaled_by_group"] = feat_compare

    print("\nFEATURE MEANS (standardized) by group:")
    header = "  " + "group".ljust(14) + "".join(f.rjust(20) for f in idx)
    print(header)
    for name, fm in feat_compare.items():
        row = "  " + name.ljust(14) + "".join(f"{fm[f]:20.3f}" for f in idx)
        print(row)

    # Distance from normal centroid in the key-feature subspace.
    normal_centroid = np.array([feat_compare["normal"][f] for f in idx])
    dists = {}
    for name in ["neptune", "guess_passwd"]:
        v = np.array([feat_compare[name][f] for f in idx])
        dists[name] = float(np.linalg.norm(v - normal_centroid))
    out["distance_from_normal_centroid"] = dists
    print("\nEuclidean distance from normal centroid (key-feature subspace):")
    for name, d in dists.items():
        print(f"  {name:14s} {d:.3f}")

    Path("ablation_results.json").write_text(json.dumps(out, indent=2))
    print("\nWrote ablation_results.json")


if __name__ == "__main__":
    main()
