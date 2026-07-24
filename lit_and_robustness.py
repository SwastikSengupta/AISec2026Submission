"""
Literature analysis (nonparametric) and seed-robustness sweep.

The literature table holds reported NSL-KDD accuracies that were each traced to
a source and verified during this review. Protocol is classified only where the
source states it: 'official' means trained on KDDTrain+ and tested on the
held-out KDDTest+; 'reshuffled' means pooled, merged, randomly re-split, or
otherwise not evaluated on the held-out KDDTest+; 'unstated' means the split
treatment could not be confirmed and is reported separately rather than guessed.

Statistics on the protocol comparison are nonparametric (Mann-Whitney U, Cliff's
delta, rank-biserial), which suit small unequal groups better than Cohen's d.

The robustness sweep retrains the full pipeline across several random seeds and
checks that the two load-bearing findings hold: the cross-validation-to-test
collapse, and gradient boosting matching or beating the three-model ensemble.
"""

import csv, json
from pathlib import Path
import numpy as np
from scipy import stats as sps
from sklearn.ensemble import (
    RandomForestClassifier, IsolationForest, HistGradientBoostingClassifier)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from nsl_kdd_loader import load_nsl_kdd

# ----------------------------------------------------------------------
# Verified literature table. Each row: (study, year, model, acc%, protocol, source)
# ----------------------------------------------------------------------
LIT = [
    # ----- official split (held-out KDDTest+) -----
    ("Tavallaee et al.", 2009, "NB Tree", 82.02, "official", "Tavallaee 2009; via arXiv:1901.10933"),
    ("Tavallaee et al.", 2009, "Random Tree", 81.59, "official", "Tavallaee 2009; via arXiv:1901.10933"),
    ("Tavallaee et al.", 2009, "J48", 81.05, "official", "Tavallaee 2009; via arXiv:1901.10933"),
    ("Tavallaee et al.", 2009, "Random Forest", 80.67, "official", "Tavallaee 2009; via arXiv:1901.10933"),
    ("Tavallaee et al.", 2009, "MLP", 77.41, "official", "Tavallaee 2009; via arXiv:1901.10933"),
    ("Bajaj & Arora", 2013, "Feature-selection + classifier", 82.32, "official", "via arXiv:1901.10933 [8]"),
    ("Ibrahim et al.", 2013, "SOM-ANN (binary)", 75.49, "official", "via arXiv:1901.10933 [9]"),
    ("Ingre & Yadav", 2015, "ANN (binary)", 79.90, "official", "via arXiv:1901.10933 [10]"),
    ("Ingre & Yadav", 2015, "ANN (multiclass)", 81.20, "official", "via arXiv:1901.10933 [10]"),
    ("Yin et al.", 2017, "RNN-IDS (binary)", 83.28, "official", "arXiv:1808.05633"),
    ("Pervez & Farid", 2014, "SVM ensemble (preproc.)", 84.84, "official", "via arXiv:1901.10933 [15]"),
    ("Illy et al.", 2019, "Voting ensemble", 83.83, "official", "arXiv:1901.10933 (KDDTest+)"),
    ("Tang et al.", 2016, "DNN (6 feat)", 75.75, "official", "arXiv:1808.05633; PMC8233218"),
    ("Shone et al.", 2018, "NDAE (5-class)", 85.42, "official", "arXiv:1808.05633 (training-data caveat)"),
    ("Zhang et al.", 2020, "Autoencoder-DNN", 79.74, "official", "arXiv:2306.06366"),
    ("Wang et al.", 2022, "Industrial IDS", 84.25, "official", "Sci.Rep. s41598-026-38317-w (KDDTest+)"),
    ("Gao et al.", 2020, "DNN baseline", 88.34, "official", "arXiv:2010.07803 Table XI (22,544 records)"),
    ("Devarakonda et al.", 2022, "Random Forest", 83.33, "official", "Sci.Rep. s41598-026-38317-w"),
    ("Devarakonda et al.", 2022, "Decision Tree", 82.02, "official", "Sci.Rep. s41598-026-38317-w"),
    ("Devarakonda et al.", 2022, "MLP", 81.20, "official", "Sci.Rep. s41598-026-38317-w"),
    ("Devarakonda et al.", 2022, "Stacked AE", 78.21, "official", "Sci.Rep. s41598-026-38317-w"),
    ("Sapre et al.", 2019, "ANN", 78.51, "official", "arXiv:1912.13204 Table VI"),
    ("Sapre et al.", 2019, "Random Forest", 74.41, "official", "arXiv:1912.13204 Table VI"),
    ("Sapre et al.", 2019, "Naive Bayes", 61.08, "official", "arXiv:1912.13204 Table VI"),
    ("Choudhary & Kesswani", 2020, "DNN (1 layer, binary)", 80.10, "official", "via ResearchGate 371117572"),
    ("Choudhary & Kesswani", 2020, "DNN (5 layer, multiclass)", 78.50, "official", "via ResearchGate 371117572"),
    ("Yang et al.", 2019, "ICVAE-DNN", 85.97, "official", "via ResearchGate 371117572"),
    ("Javaid et al.", 2016, "Self-taught learning (2-class)", 88.39, "official", "STL on NSL-KDD KDDTest+"),
    ("Javaid et al.", 2016, "Self-taught learning (5-class)", 79.10, "official", "STL on NSL-KDD KDDTest+"),
    ("Rueda et al. (ref)", 2025, "Denoising autoencoder", 88.00, "official", "Electrica; via ResearchGate 346228795"),
    ("Rueda et al.", 2025, "Enhanced LSTM", 93.00, "official", "Electrica (KDDTest+ instances)"),
    ("XGBoost study", 2021, "XGBoost (KDDTest+.arff)", 88.64, "official", "via ResearchGate 347056081"),
    ("This work", 2026, "Random Forest", 77.12, "official", "this paper"),
    ("This work", 2026, "Gradient Boosting", 80.39, "official", "this paper"),
    ("This work", 2026, "Ensemble (RF+IF+GB)", 79.84, "official", "this paper"),
    # ----- reshuffled / custom / non-held-out -----
    ("Issa et al.", 2022, "CNN-LSTM", 99.02, "reshuffled", "Sci.Rep. s41598-024-79001-1 (no held-out split)"),
    ("NIDS-DL", 2022, "CNN", 98.63, "reshuffled", "arXiv:2208.02094 (12-feature, non-held-out)"),
    ("NIDS-DL", 2022, "DNN", 98.53, "reshuffled", "arXiv:2208.02094"),
    ("NIDS-DL", 2022, "RNN", 98.13, "reshuffled", "arXiv:2208.02094"),
    ("NIDS-DL", 2022, "LSTM", 98.04, "reshuffled", "arXiv:2208.02094"),
    ("NIDS-DL", 2022, "GRU", 97.78, "reshuffled", "arXiv:2208.02094"),
    ("Maddu & Rao", 2023, "DL-SDN", 98.88, "reshuffled", "via Sci.Rep. comprehensive eval"),
    ("Dzisi et al.", 2023, "RNN-LSTM (70/30 custom)", 89.63, "reshuffled", "Sci.Rep. s41598-024-79001-1"),
    ("Abu Al-Haija et al.", 2021, "Ensemble Boosted Trees", 99.10, "reshuffled", "ScienceDirect S1546221824000134 (custom 67313/9711)"),
    ("Acharya et al.", 2023, "CNN-LSTM (AMI)", 99.79, "reshuffled", "ASTESJ 090107 (cross-layer)"),
    ("Acharya et al.", 2023, "CNN-BiLSTM (merged train+test)", 99.83, "reshuffled", "ASTESJ 090107 (explicit merge)"),
    ("Salih et al.", 2024, "Shallow model (4 features)", 98.92, "reshuffled", "PMC10807775 (non-held-out)"),
    ("LS-SVM study", 2025, "LS-SVM (exhaustive feat-sel)", 99.30, "reshuffled", "Sci.Rep. s41598-025-95621-7"),
    ("WASET study", 2024, "SVM", 98.97, "reshuffled", "WASET IJCEACIE 2024 (custom split)"),
    ("WASET study", 2024, "Random Forest", 99.83, "reshuffled", "WASET IJCEACIE 2024 (custom split)"),
    ("Multi-dataset IDS", 2023, "XGBoost (combined)", 99.91, "reshuffled", "arXiv:2312.01941 (combined datasets)"),
    ("Multi-dataset IDS", 2023, "Random Forest (combined)", 99.93, "reshuffled", "arXiv:2312.01941 (combined datasets)"),
    ("Dhaliwal et al.", 2018, "XGBoost", 98.70, "reshuffled", "via arXiv:2312.01941"),
    ("Meta-model (Agri 4.0)", 2024, "XGBoost+RF+DT stack", 96.37, "reshuffled", "via ResearchGate 340687919"),
    ("Preprints 202407", 2024, "ANN", 89.54, "reshuffled", "Preprints.org 202407.0029"),
    ("Preprints 202407", 2024, "SVM (RBF)", 94.70, "reshuffled", "Preprints.org 202407.0029"),
    ("Preprints 202407", 2024, "RNN", 91.80, "reshuffled", "Preprints.org 202407.0029"),
    ("Truong et al.", 2022, "BiGAN one-class", 91.12, "official", "arXiv:2202.01332 Table 5 (KDDTest+)"),
    ("CMC enhanced-RF study", 2024, "Enhanced Random Forest", 78.47, "official", "CMC v78n2 55548 (KDDTest+; train 99.72)"),
    ("Ieracitano et al.", 2020, "Autoencoder", 84.21, "official", "via arXiv:2202.01332 Table 6"),
    ("Yin et al.", 2017, "RNN-IDS (multiclass)", 81.29, "official", "arXiv:1808.05633"),
    ("Bin et al.", 2023, "ADFCNN-BiLSTM", 98.27, "reshuffled", "Sci.Rep. s41598-026-38317-w (NSL-KDD)"),
    # ----- unstated protocol (accuracy verified, split not disclosed) -----
    ("Tang et al.", 2018, "GRU-RNN", 89.00, "unstated", "eprints.whiterose 141101 / arXiv:1803.06818"),
    ("XAI-IDS", 2026, "CNN", 99.00, "unstated", "arXiv:2602.13271"),
    ("XAI-IDS", 2026, "LSTM", 99.00, "unstated", "arXiv:2602.13271"),
    ("Schroeder et al. (DRL-GAN)", 2023, "DRL (proposed)", 89.51, "unstated", "arXiv:2301.03368 Table V"),
    ("Schroeder et al. (DRL-GAN)", 2023, "Logistic Regression", 87.00, "unstated", "arXiv:2301.03368 Table V"),
    ("Schroeder et al. (DRL-GAN)", 2023, "Decision Tree", 84.07, "unstated", "arXiv:2301.03368 Table V"),
    ("Schroeder et al. (DRL-GAN)", 2023, "MLP", 80.54, "unstated", "arXiv:2301.03368 Table V"),
    ("Peafowl-FS study", 2024, "Decision Tree + FS", 84.82, "unstated", "IJCNC 16(1); arXiv:2402.02052"),
    ("Peafowl-FS study", 2024, "Neural Network + FS", 82.24, "unstated", "IJCNC 16(1); arXiv:2402.02052"),
    ("Peafowl-FS study", 2024, "KNN + FS", 80.38, "unstated", "IJCNC 16(1); arXiv:2402.02052"),
]

with open("lit_review_verified.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["study", "year", "model", "accuracy_pct", "protocol", "source"])
    w.writerows(LIT)

off = np.array([r[3] for r in LIT if r[4] == "official"])
res = np.array([r[3] for r in LIT if r[4] == "reshuffled"])
uns = np.array([r[3] for r in LIT if r[4] == "unstated"])

def cliffs_delta(x, y):
    gt = sum(1 for a in x for b in y if a > b)
    lt = sum(1 for a in x for b in y if a < b)
    return (gt - lt) / (len(x) * len(y))

u_stat, u_p = sps.mannwhitneyu(off, res, alternative="two-sided")
delta = cliffs_delta(off, res)                      # negative: official < reshuffled
rank_biserial = 1 - (2 * u_stat) / (len(off) * len(res))
labels = np.array([0]*len(off) + [1]*len(res))
vals = np.concatenate([off, res])
rpb, rpb_p = sps.pointbiserialr(labels, vals)
tab = np.array([[int((off>=90).sum()), int((off<90).sum())],
                [int((res>=90).sum()), int((res<90).sum())]])
odds, fisher_p = sps.fisher_exact(tab)
# chi-square of independence on protocol x accuracy-band (3 bands)
def band(a): return 0 if a < 85 else (1 if a < 95 else 2)
import collections
cats = ["official", "reshuffled"]
ct = np.zeros((2,3), int)
for r in LIT:
    if r[4] in cats:
        ct[cats.index(r[4]), band(r[3])] += 1
chi2, chi_p, dof, _ = sps.chi2_contingency(ct)

lit_stats = {
    "n_total_verified": len(LIT),
    "n_official": len(off), "n_reshuffled": len(res), "n_unstated": len(uns),
    "official": {"mean": float(off.mean()), "median": float(np.median(off)),
                 "sd": float(off.std(ddof=1)), "min": float(off.min()), "max": float(off.max())},
    "reshuffled": {"mean": float(res.mean()), "median": float(np.median(res)),
                   "sd": float(res.std(ddof=1)), "min": float(res.min()), "max": float(res.max())},
    "unstated_mean": float(uns.mean()) if len(uns) else None,
    "mann_whitney_U": float(u_stat), "mann_whitney_p": float(u_p),
    "cliffs_delta": float(delta), "rank_biserial_r": float(rank_biserial),
    "point_biserial_r": float(rpb), "point_biserial_p": float(rpb_p),
    "fisher_2x2_[[off>=90,off<90],[res>=90,res<90]]": tab.tolist(),
    "fisher_p": float(fisher_p),
    "chi2_independence_3band": {"chi2": float(chi2), "p": float(chi_p), "dof": int(dof),
                                "table_off_res_x_[<85,85-95,>=95]": ct.tolist()},
}

print("LITERATURE (verified):")
print(f"  total verified results: {len(LIT)}  (official {len(off)}, reshuffled {len(res)}, unstated {len(uns)})")
print(f"  official   mean={off.mean():.2f} median={np.median(off):.2f} sd={off.std(ddof=1):.2f} range[{off.min():.2f},{off.max():.2f}]")
print(f"  reshuffled mean={res.mean():.2f} median={np.median(res):.2f} sd={res.std(ddof=1):.2f} range[{res.min():.2f},{res.max():.2f}]")
print(f"  Mann-Whitney U={u_stat:.1f} p={u_p:.3e}")
print(f"  Cliff's delta={delta:.3f}   rank-biserial r={rank_biserial:.3f}")
print(f"  point-biserial r={rpb:.3f} (p={rpb_p:.3e})")
print(f"  Fisher exact p={fisher_p:.3e}  table={tab.tolist()}")
print(f"  chi-square (3 bands) chi2={chi2:.2f} p={chi_p:.3e} dof={dof}")

# ----------------------------------------------------------------------
# Seed-robustness sweep
# ----------------------------------------------------------------------
print("\nSEED ROBUSTNESS (full pipeline retrained per seed):")
Xtr_full0, ytr_full0, Xte, yte, fam_te, feat = load_nsl_kdd()
scaler = StandardScaler().fit(Xtr_full0)
Xtr_full0 = scaler.transform(Xtr_full0); Xte = scaler.transform(Xte)

seeds = [0, 1, 7, 21, 42, 99, 2024]
rows = []
for s in seeds:
    Xtr, Xval, ytr, yval = train_test_split(
        Xtr_full0, ytr_full0, test_size=0.2, random_state=s, stratify=ytr_full0)
    rf = RandomForestClassifier(n_estimators=200, max_depth=30, n_jobs=-1,
                                random_state=s, class_weight="balanced").fit(Xtr, ytr)
    iso = IsolationForest(n_estimators=200, contamination=float(ytr.mean()),
                          random_state=s, n_jobs=-1).fit(Xtr)
    gb = HistGradientBoostingClassifier(max_iter=200, max_depth=6, learning_rate=0.1,
                                        random_state=s).fit(Xtr, ytr)
    itr = -iso.score_samples(Xtr); lo, hi = itr.min(), itr.max()
    inorm = lambda X: np.clip((-iso.score_samples(X)-lo)/(hi-lo), 0, 1)
    def preds(X):
        rfp, gbp, isp = rf.predict_proba(X)[:,1], gb.predict_proba(X)[:,1], inorm(X)
        ens = 0.5*rfp + 0.1*isp + 0.4*gbp
        return (ens>0.5).astype(int), (gbp>0.5).astype(int)
    ens_val, _ = preds(Xval)
    ens_te, gb_te = preds(Xte)
    f1_val = f1_score(yval, ens_val)         # in-distribution
    f1_ens = f1_score(yte, ens_te)           # held-out
    f1_gb = f1_score(yte, gb_te)
    # McNemar direction ensemble vs gb on test
    ca, cb = (ens_te==yte), (gb_te==yte)
    n01 = int(np.sum(ca&~cb)); n10 = int(np.sum(~ca&cb))
    rows.append((s, f1_val, f1_ens, f1_gb, n01, n10))
    print(f"  seed {s:4d}: val F1={f1_val:.3f}  test F1 ens={f1_ens:.3f} gb={f1_gb:.3f}  "
          f"(ens>gb where gb wrong: {n01} vs gb>ens: {n10})")

val_f1 = np.array([r[1] for r in rows]); ens_f1 = np.array([r[2] for r in rows]); gb_f1 = np.array([r[3] for r in rows])
gb_geq = sum(1 for r in rows if r[3] >= r[2])
robust = {
    "seeds": seeds,
    "val_f1_mean": float(val_f1.mean()), "val_f1_sd": float(val_f1.std(ddof=1)),
    "test_ens_f1_mean": float(ens_f1.mean()), "test_ens_f1_sd": float(ens_f1.std(ddof=1)),
    "test_gb_f1_mean": float(gb_f1.mean()), "test_gb_f1_sd": float(gb_f1.std(ddof=1)),
    "gap_mean": float((val_f1 - ens_f1).mean()),
    "seeds_where_gb_geq_ensemble": gb_geq, "n_seeds": len(seeds),
    "per_seed": [{"seed": r[0], "val_f1": r[1], "test_ens_f1": r[2],
                  "test_gb_f1": r[3], "ens_only_correct": r[4], "gb_only_correct": r[5]} for r in rows],
}
print(f"\n  across {len(seeds)} seeds: in-dist val F1 {val_f1.mean():.3f}+-{val_f1.std(ddof=1):.3f}, "
      f"held-out ens F1 {ens_f1.mean():.3f}+-{ens_f1.std(ddof=1):.3f}, gb F1 {gb_f1.mean():.3f}+-{gb_f1.std(ddof=1):.3f}")
print(f"  GB >= ensemble in {gb_geq}/{len(seeds)} seeds; mean CV-to-test gap = {(val_f1-ens_f1).mean():.3f}")

Path("lit_and_robustness.json").write_text(json.dumps({"literature": lit_stats, "robustness": robust}, indent=2))
print("\nWrote lit_review_verified.csv and lit_and_robustness.json")
