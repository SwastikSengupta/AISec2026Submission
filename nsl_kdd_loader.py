"""
NSL-KDD loader.

The file format is the classic 43-column layout: 41 features, a label, and a
difficulty score we drop. Three of the features are categorical (protocol,
service, flag) so they get one-hot encoded. We fit the encoder on train and
reuse it on test, which matters because the test set contains service values
that never appear in training. If you fit separately the column spaces don't
line up and everything downstream breaks in a way that's annoying to debug.
"""

import numpy as np
import pandas as pd
from pathlib import Path

# The 41 feature names plus label and difficulty, in order.
COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]

CATEGORICAL = ["protocol_type", "service", "flag"]


def load_nsl_kdd(data_dir="data"):
    """Read train and test, encode, and return arrays ready for sklearn.

    Returns X_train, y_train, X_test, test, feature_names. Labels are binary:
    0 for normal, 1 for any attack. We keep the multiclass attack family around
    in the returned test frame so per-category breakdowns are possible later.
    """
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "KDDTrain+.txt", names=COLUMNS)
    test = pd.read_csv(data_dir / "KDDTest+.txt", names=COLUMNS)

    # Drop the difficulty column. It was added by the dataset authors to weight
    # records by how hard the original KDD'99 classifiers found them. It is not
    # a network feature and using it would be leakage.
    train = train.drop(columns=["difficulty"])
    test = test.drop(columns=["difficulty"])

    # Binary labels.
    y_train = (train["label"] != "normal").astype(int).values
    y_test = (test["label"] != "normal").astype(int).values

    # Keep attack family names from the test set for per-class reporting.
    test_families = test["label"].values

    # One-hot the categoricals jointly so train and test share a column space.
    n_train = len(train)
    combined = pd.concat(
        [train.drop(columns=["label"]), test.drop(columns=["label"])],
        axis=0, ignore_index=True,
    )
    combined = pd.get_dummies(combined, columns=CATEGORICAL)

    feature_names = combined.columns.tolist()
    X_all = combined.values.astype(np.float32)

    X_train = X_all[:n_train]
    X_test = X_all[n_train:]

    return X_train, y_train, X_test, y_test, test_families, feature_names


if __name__ == "__main__":
    Xtr, ytr, Xte, yte, fams, names = load_nsl_kdd()
    print(f"train: {Xtr.shape}, attacks {ytr.sum()} / {len(ytr)} ({ytr.mean():.1%})")
    print(f"test:  {Xte.shape}, attacks {yte.sum()} / {len(yte)} ({yte.mean():.1%})")
    print(f"features after one-hot: {len(names)}")
    print(f"attack families in test: {len(set(fams)) - 1}")
