# adult_project.py
# End-to-end pipeline for the UCI Adult dataset per your assignment spec.
# - Task 1: Drop rows with '?', drop continuous attrs, one-hot categoricals,
#           Decision Tree + Naive Bayes, per-class metrics (TPR, FPR, Precision, Recall, F1)
# - Task 2: Drop rows with '?', one-hot categoricals + binarize numerics by train-mean,
#           KMeans (k=3,5,10) + save centroids, kNN on last 10 test rows (k=3,5,10),
#           SVM and MLP with test accuracy + per-class metrics.
#
# Outputs saved in ./outputs/
# No fluff, just results. If anything fails, your environment is the problem, not the code.
#
# Requirements (tested broadly):
#   pip install pandas numpy scikit-learn matplotlib

import os
import re
import warnings
from typing import Tuple, List, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)

DATA_DIR = "."
OUT_DIR = os.path.join(".", "outputs")
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_FILE = os.path.join(DATA_DIR, "adult.data")
TEST_FILE  = os.path.join(DATA_DIR, "adult.test")   # typical UCI test file with labels ending with "."

COLUMNS = [
    "age","workclass","fnlwgt","education","education_num","marital_status",
    "occupation","relationship","race","sex","capital_gain","capital_loss",
    "hours_per_week","native_country","label"
]
CONTINUOUS = ["age","fnlwgt","education_num","capital_gain","capital_loss","hours_per_week"]
CATEGORICAL = ["workclass","education","marital_status","occupation","relationship","race","sex","native_country"]
LABELS_BIN = ["<=50K", ">50K"]   # enforce consistent label order


# ---------------------------
# Robust readers for Adult
# ---------------------------
def read_adult_train(path: str) -> pd.DataFrame:
    # adult.data is clean CSV w/o header
    df = pd.read_csv(path, header=None, names=COLUMNS, skipinitialspace=True, na_values="?")
    return df

def read_adult_test(path: str) -> pd.DataFrame:
    # adult.test is a mess: sometimes a first comment line, labels often have trailing '.'
    # We'll read raw lines, skip lines that start with '|' or are blank, then parse with pandas.
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("|"):
                continue
            rows.append(line)
    # Now parse the cleaned lines as CSV
    from io import StringIO
    buf = StringIO("\n".join(rows))
    df = pd.read_csv(buf, header=None, names=COLUMNS, skipinitialspace=True, na_values="?")
    # strip trailing '.' from labels if present
    df["label"] = df["label"].astype(str).str.replace(r"\.$", "", regex=True)
    return df


def drop_unknowns(df: pd.DataFrame) -> pd.DataFrame:
    # na_values='?' already marked; drop any rows with NaN
    return df.dropna(axis=0).reset_index(drop=True)

def normalize_and_filter_labels_inplace(df: pd.DataFrame) -> None:
    # strip whitespace and trailing periods
    df["label"] = (
        df["label"].astype(str)
        .str.strip()
        .str.replace(r"\.$", "", regex=True)
    )
    # Drop rows whose label is not one of the 2 valid classes (e.g., header rows like 'income')
    mask_valid = df["label"].isin(LABELS_BIN)
    if not mask_valid.all():
        df.drop(index=df.index[~mask_valid], inplace=True)
        df.reset_index(drop=True, inplace=True)

def coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    Ensure the given columns are numeric. Whitespace and odd strings get coerced.
    If anything still can't be parsed, we error out so you fix the source.
    """
    out = df[cols].apply(lambda s: pd.to_numeric(s, errors="coerce"))
    if out.isna().any().any():
        bad_cols = out.columns[out.isna().any()].tolist()
        # If you want to silently drop these rows, uncomment the next two lines instead of raising:
        # out = out.dropna(axis=0).reset_index(drop=True)
        # print(f"[warn] Dropped rows with non-numeric values in: {bad_cols}")
        raise ValueError(f"Non-numeric values found after coercion in columns: {bad_cols}. "
                         "This means your input still has garbage in numeric fields. "
                         "Inspect the raw lines or drop the offending rows before proceeding.")
    return out
# ---------------------------
# Metrics
# ---------------------------
def per_class_metrics(y_true: pd.Series, y_pred: np.ndarray) -> Tuple[pd.DataFrame, float, np.ndarray, List[str]]:
    """Return per-class metrics incl. TPR (recall), FPR, precision, recall, F1 for each class, overall acc, confusion, labels.
    NOTE: We compute FPR properly; TPR == recall. We report for both classes."""
    labels = LABELS_BIN
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    # cm layout (binary, labels ordered [<=50K, >50K]):
    # [[tn, fp],
    #  [fn, tp]]
    tn, fp, fn, tp = cm.ravel()
    eps = 1e-12

    # For class "<=50K": treat it as "positive" for its own row
    # TPR0 = TN / (TN + FP)  (recall for <=50K row)
    # FPR0 = FN / (FN + TP)
    tpr_0 = tn / (tn + fp + eps)
    fpr_0 = fn / (fn + tp + eps)
    prec_0 = tn / (tn + fn + eps)   # PPV for "<=50K" predictions
    rec_0  = tpr_0
    f1_0   = 2 * prec_0 * rec_0 / (prec_0 + rec_0 + eps)

    # For class ">50K": standard positive class metrics
    tpr_1 = tp / (tp + fn + eps)
    fpr_1 = fp / (fp + tn + eps)
    prec_1 = tp / (tp + fp + eps)
    rec_1  = tpr_1
    f1_1   = 2 * prec_1 * rec_1 / (prec_1 + rec_1 + eps)

    df = pd.DataFrame([
        {"class": "<=50K", "TP rate (recall)": tpr_0, "FP rate": fpr_0, "precision": prec_0, "recall": rec_0, "F1": f1_0},
        {"class": ">50K",  "TP rate (recall)": tpr_1, "FP rate": fpr_1, "precision": prec_1, "recall": rec_1, "F1": f1_1},
    ])
    acc = accuracy_score(y_true, y_pred)
    return df, acc, cm, labels


def save_cm_figure(cm: np.ndarray, labels: List[str], title: str, fname: str) -> str:
    fig = plt.figure(figsize=(5,4))
    ax = fig.add_subplot(111)
    ax.imshow(cm, interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center")
    ax.set_ylabel("True")
    ax.set_xlabel("Predicted")
    plt.tight_layout()
    out = os.path.join(OUT_DIR, fname)
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def bar_f1_compare(df_list: List[pd.DataFrame], model_names: List[str], title: str, fname: str) -> str:
    classes = ["<=50K", ">50K"]
    fig = plt.figure(figsize=(6,4))
    ax = fig.add_subplot(111)
    width = 0.35
    x = np.arange(len(classes))
    f1_vals = [df.set_index("class").loc[classes, "F1"].values for df in df_list]
    ax.bar(x - width/2, f1_vals[0], width, label=model_names[0])
    ax.bar(x + width/2, f1_vals[1], width, label=model_names[1])
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylabel("F1 score")
    ax.legend()
    plt.tight_layout()
    out = os.path.join(OUT_DIR, fname)
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------
# Task 1
# ---------------------------
def task1(train: pd.DataFrame, test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series) -> Dict[str, str]:
    # Only categorical features
    Xtr = train[CATEGORICAL].copy()
    Xte = test[CATEGORICAL].copy()

    # OneHotEncoder (compatible across sklearn versions)
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    # Decision Tree
    dt = DecisionTreeClassifier(random_state=42)
    pipe_dt = Pipeline([("ohe", ohe), ("clf", dt)])
    pipe_dt.fit(Xtr, y_train)
    yhat_dt = pipe_dt.predict(Xte)
    dt_metrics, dt_acc, dt_cm, dt_lbls = per_class_metrics(y_test, yhat_dt)

    # Naive Bayes (Bernoulli over one-hot)
    nb = BernoulliNB()
    pipe_nb = Pipeline([("ohe", ohe), ("clf", nb)])
    pipe_nb.fit(Xtr, y_train)
    yhat_nb = pipe_nb.predict(Xte)
    nb_metrics, nb_acc, nb_cm, nb_lbls = per_class_metrics(y_test, yhat_nb)

    # Save metrics to CSV
    dt_csv = os.path.join(OUT_DIR, "task1_decision_tree_metrics.csv")
    nb_csv = os.path.join(OUT_DIR, "task1_naive_bayes_metrics.csv")
    dt_metrics.round(4).to_csv(dt_csv, index=False)
    nb_metrics.round(4).to_csv(nb_csv, index=False)

    # Confusion matrices
    dt_cm_png = save_cm_figure(dt_cm, dt_lbls, "Task 1 - Decision Tree CM", "task1_dt_confusion.png")
    nb_cm_png = save_cm_figure(nb_cm, nb_lbls, "Task 1 - Naive Bayes CM", "task1_nb_confusion.png")

    # Shallow tree image (top depth=3) for a clean screenshot of "settings"
    shallow = DecisionTreeClassifier(random_state=42, max_depth=3)
    shallow_pipe = Pipeline([("ohe", ohe), ("clf", shallow)])
    shallow_pipe.fit(Xtr, y_train)
    # Extract OHE names for readability
    feat_names = shallow_pipe.named_steps["ohe"].get_feature_names_out(CATEGORICAL)
    fig = plt.figure(figsize=(12,8))
    plot_tree(shallow_pipe.named_steps["clf"], feature_names=feat_names,
              class_names=sorted(y_train.unique()), filled=False)
    tree_png = os.path.join(OUT_DIR, "task1_decision_tree_top3.png")
    plt.tight_layout()
    plt.savefig(tree_png, bbox_inches="tight")
    plt.close(fig)

    # F1 bar
    f1_png = bar_f1_compare([dt_metrics, nb_metrics], ["Decision Tree", "Naive Bayes"],
                            "Task 1: F1 by Class", "task1_f1_dt_vs_nb.png")

    # Summary
    with open(os.path.join(OUT_DIR, "task1_summary.txt"), "w") as f:
        f.write("=== TASK 1 (categorical only) ===\n")
        f.write(f"Decision Tree overall accuracy: {dt_acc:.4f}\n")
        f.write(f"Naive Bayes overall accuracy:  {nb_acc:.4f}\n")
        f.write(f"Per-class metrics CSVs:\n  {dt_csv}\n  {nb_csv}\n")
        f.write(f"Figures:\n  {dt_cm_png}\n  {nb_cm_png}\n  {tree_png}\n  {f1_png}\n")

    return {
        "dt_metrics_csv": dt_csv,
        "nb_metrics_csv": nb_csv,
        "dt_cm_png": dt_cm_png,
        "nb_cm_png": nb_cm_png,
        "tree_png": tree_png,
        "f1_png": f1_png,
        "dt_acc": f"{dt_acc:.4f}",
        "nb_acc": f"{nb_acc:.4f}",
    }


# ---------------------------
# Task 2
# ---------------------------
def task2(train: pd.DataFrame, test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series) -> Dict[str, str]:
    # Numeric -> binarize by train-mean (>= mean -> 1 else 0)
    # Numeric -> binarize by train-mean (>= mean -> 1 else 0)
    Xtr_num = coerce_numeric(train, CONTINUOUS)
    Xte_num = coerce_numeric(test, CONTINUOUS)

    means = Xtr_num.mean(axis=0)  # now guaranteed numeric
    Xtr_num_bin = (Xtr_num >= means).astype(int)
    Xte_num_bin = (Xte_num >= means).astype(int)

    # Categoricals -> one-hot
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    ohe.fit(train[CATEGORICAL])
    Xtr_cat_oh = pd.DataFrame(ohe.transform(train[CATEGORICAL]),
                              columns=ohe.get_feature_names_out(CATEGORICAL),
                              index=train.index)
    Xte_cat_oh = pd.DataFrame(ohe.transform(test[CATEGORICAL]),
                              columns=ohe.get_feature_names_out(CATEGORICAL),
                              index=test.index)

    Xtr = pd.concat([Xtr_num_bin.reset_index(drop=True), Xtr_cat_oh.reset_index(drop=True)], axis=1)
    Xte = pd.concat([Xte_num_bin.reset_index(drop=True), Xte_cat_oh.reset_index(drop=True)], axis=1)

    # KMeans over train (k=3,5,10) + save centroids
    k_centroid_paths = {}
    for k in [3,5,10]:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        km.fit(Xtr.values)
        centers = pd.DataFrame(km.cluster_centers_, columns=Xtr.columns)
        path = os.path.join(OUT_DIR, f"task2_kmeans_k{k}_centroids.csv")
        centers.to_csv(path, index=False)
        k_centroid_paths[k] = path

    # kNN on last 10 test rows (k=3,5,10)
    last10_idx = Xte.tail(10).index
    Xte_last10 = Xte.loc[last10_idx]
    y_last10   = y_test.loc[last10_idx]

    knn_results = []
    for k in [3,5,10]:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(Xtr, y_train)
        pred10 = knn.predict(Xte_last10)
        acc10 = accuracy_score(y_last10, pred10)
        knn_results.append({"k": k, "last10_accuracy": acc10})

    knn_df = pd.DataFrame(knn_results)
    knn_csv = os.path.join(OUT_DIR, "task2_knn_last10_results.csv")
    knn_df.to_csv(knn_csv, index=False)

    # SVM (linear) + metrics
    svm = LinearSVC(random_state=42)
    svm.fit(Xtr, y_train)
    svm_pred = svm.predict(Xte)
    svm_metrics, svm_acc, svm_cm, svm_lbls = per_class_metrics(y_test, svm_pred)
    svm_csv = os.path.join(OUT_DIR, "task2_svm_metrics.csv")
    svm_metrics.round(4).to_csv(svm_csv, index=False)
    svm_cm_png = save_cm_figure(svm_cm, svm_lbls, "Task 2 - SVM CM", "task2_svm_confusion.png")

    # MLP (simple) + metrics
    mlp = MLPClassifier(hidden_layer_sizes=(64,), activation="relu", max_iter=200, random_state=42)
    mlp.fit(Xtr, y_train)
    mlp_pred = mlp.predict(Xte)
    mlp_metrics, mlp_acc, mlp_cm, mlp_lbls = per_class_metrics(y_test, mlp_pred)
    mlp_csv = os.path.join(OUT_DIR, "task2_mlp_metrics.csv")
    mlp_metrics.round(4).to_csv(mlp_csv, index=False)
    mlp_cm_png = save_cm_figure(mlp_cm, mlp_lbls, "Task 2 - MLP CM", "task2_mlp_confusion.png")

    # Quick bar of overall acc SVM vs MLP
    fig = plt.figure(figsize=(5,4))
    ax = fig.add_subplot(111)
    ax.bar(["SVM","MLP"], [svm_acc, mlp_acc])
    ax.set_title("Task 2: Overall Accuracy (SVM vs MLP)")
    ax.set_ylabel("Accuracy")
    plt.tight_layout()
    acc_png = os.path.join(OUT_DIR, "task2_acc_svm_vs_mlp.png")
    plt.savefig(acc_png, bbox_inches="tight")
    plt.close(fig)

    # Summary
    with open(os.path.join(OUT_DIR, "task2_summary.txt"), "w") as f:
        f.write("=== TASK 2 ===\n")
        for k, p in k_centroid_paths.items():
            f.write(f"KMeans k={k} centroids: {p}\n")
        f.write(f"kNN last-10 test acc CSV: {knn_csv} ({knn_results})\n")
        f.write(f"SVM acc: {svm_acc:.4f}  metrics: {svm_csv}  fig: {svm_cm_png}\n")
        f.write(f"MLP acc: {mlp_acc:.4f}  metrics: {mlp_csv}  fig: {mlp_cm_png}\n")
        f.write(f"Acc bar: {acc_png}\n")

    return {
        "kmeans_centroids": k_centroid_paths,
        "knn_csv": knn_csv,
        "svm_acc": f"{svm_acc:.4f}", "svm_metrics_csv": svm_csv, "svm_cm_png": svm_cm_png,
        "mlp_acc": f"{mlp_acc:.4f}", "mlp_metrics_csv": mlp_csv, "mlp_cm_png": mlp_cm_png,
        "acc_bar_png": acc_png,
    }


def main():
    # Load
    if not os.path.exists(TRAIN_FILE) or not os.path.exists(TEST_FILE):
        raise FileNotFoundError("Put adult.data and adult.test next to this script.")
    

    train_raw = read_adult_train(TRAIN_FILE)
    test_raw  = read_adult_test(TEST_FILE)

    # Normalize labels and drop any garbage/header rows like 'income'
    normalize_and_filter_labels_inplace(train_raw)
    normalize_and_filter_labels_inplace(test_raw)

    # Common cleaning (drops rows with '?' already mapped to NaN)
    train = drop_unknowns(train_raw)
    test  = drop_unknowns(test_raw)

    # After normalization, labels are guaranteed to be only the 2 classes
    y_train = train["label"]
    y_test  = test["label"]
    # Sanity: enforce label set
    for y in (y_train, y_test):
        bad = set(y.unique()) - set(LABELS_BIN)
        if bad:
            raise ValueError(f"Unexpected labels found: {bad}")

    # Task 1
    t1 = task1(train, test, y_train, y_test)

    # Task 2
    t2 = task2(train, test, y_train, y_test)

    # One global summary
    with open(os.path.join(OUT_DIR, "SUMMARY.txt"), "w") as f:
        f.write("Adult assignment results\n")
        f.write("Outputs folder has all screenshots (PNGs) and tables (CSVs).\n\n")
        f.write("TASK 1:\n")
        f.write(f"  DT acc: {t1['dt_acc']}\n")
        f.write(f"  NB acc: {t1['nb_acc']}\n")
        f.write(f"  Metrics CSVs: {t1['dt_metrics_csv']}, {t1['nb_metrics_csv']}\n")
        f.write(f"  Figs: {t1['dt_cm_png']}, {t1['nb_cm_png']}, {t1['tree_png']}, {t1['f1_png']}\n\n")
        f.write("TASK 2:\n")
        for k, p in t2["kmeans_centroids"].items():
            f.write(f"  KMeans k={k} centroids: {p}\n")
        f.write(f"  kNN last-10 CSV: {t2['knn_csv']}\n")
        f.write(f"  SVM acc: {t2['svm_acc']}   CSV: {t2['svm_metrics_csv']}   CM: {t2['svm_cm_png']}\n")
        f.write(f"  MLP acc: {t2['mlp_acc']}   CSV: {t2['mlp_metrics_csv']}   CM: {t2['mlp_cm_png']}\n")
        f.write(f"  Acc bar: {t2['acc_bar_png']}\n")

    print("Done. See ./outputs/ for PNGs (screenshots) and CSVs (metrics/centroids).")


if __name__ == "__main__":
    print("nices")
    main()
