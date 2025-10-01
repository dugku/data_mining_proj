# Adult Dataset Practice Project — Comprehensive Report



> **Goal**: end-to-end preprocessing, supervised classification (DT, NB, SVM, MLP), and unsupervised learning (KMeans) on the UCI Adult dataset, following the exact course spec.

## 0. Assignment Mapping (Checklist)


-  Removed `?` rows from **train** and **test**.
-  **Task 1**: Dropped continuous features; one-hot encoded categoricals; trained **Decision Tree** and **Naive Bayes**; reported per-class **TP rate, FP rate, precision, recall, F1**.
-  **Task 2**: One-hot on categoricals + **binarized numerics by train mean**; ran **KMeans (k=3,5,10)** and reported centroids; **kNN (k=3,5,10)** on the **last 10** test rows; **SVM** and **MLP** classifiers with per-class metrics.
-  Included **2–4 screenshots** (figures) of settings/output.
-  Included **major code excerpts**.


## 1. Data & Preprocessing


**Dataset**: UCI Adult (Census Income). Target labels: `<=50K`, `>50K`.

**Cleaning** (both tasks):  
- Dropped any row that contained `?` in **any** column.  
- Standardized labels (e.g., `>50K.` → `>50K`).  
- Removed stray header-like rows if present (e.g., labels literally "`income`").

**Encodings**:  
- **Task 1**: Removed continuous attributes `age, fnlwgt, education_num, capital_gain, capital_loss, hours_per_week`. One-hot encoded: `workclass, education, marital_status, occupation, relationship, race, sex, native_country`.
- **Task 2**: One-hot encoded the same categoricals. For each numeric attribute, converted to **binary** via **train mean** threshold: `1` if value ≥ mean else `0`.



## 2. Evaluation Metrics (By Class)

For each class $c$ with TP, FP, TN, FN defined relative to $c$:
- **TP rate (Recall)**: $\mathrm{TPR}_c = \frac{\mathrm{TP}_c}{\mathrm{TP}_c + \mathrm{FN}_c}$
- **FP rate**: $\mathrm{FPR}_c = \frac{\mathrm{FP}_c}{\mathrm{FP}_c + \mathrm{TN}_c}$
- **Precision**: $\mathrm{Prec}_c = \frac{\mathrm{TP}_c}{\mathrm{TP}_c + \mathrm{FP}_c}$
- **F1**: $\mathrm{F1}_c = \frac{2\,\mathrm{Prec}_c\,\mathrm{Rec}_c}{\mathrm{Prec}_c + \mathrm{Rec}_c}$

We also report **macro-averages** (simple average across the two classes).

## 3. Task 1 — Categorical-Only Models

**Pipelines**: one-hot encoder → (DecisionTreeClassifier | BernoulliNB).

### 3.1 Decision Tree — Per-Class Metrics

| class   |   TP rate (recall) |   FP rate |   precision |   recall |     F1 |
|:--------|-------------------:|----------:|------------:|---------:|-------:|
| <=50K   |             0.8942 |    0.4403 |      0.8618 |   0.8942 | 0.8777 |
| >50K    |             0.5597 |    0.1058 |      0.6328 |   0.5597 | 0.594  |

**Macro-Avg** — Precision: 0.7473, Recall: 0.7269, F1: 0.7359

### 3.2 Naive Bayes (BernoulliNB) — Per-Class Metrics

| class   |   TP rate (recall) |   FP rate |   precision |   recall |     F1 |
|:--------|-------------------:|----------:|------------:|---------:|-------:|
| <=50K   |             0.7395 |    0.2073 |      0.9163 |   0.7395 | 0.8185 |
| >50K    |             0.7927 |    0.2605 |      0.4978 |   0.7927 | 0.6116 |

**Macro-Avg** — Precision: 0.7070, Recall: 0.7661, F1: 0.7150

![Task 1 F1 comparison — DT vs NB](fig_task1_f1_dt_vs_nb.png)

## 4. Task 2 — Mixed Features (OHE + Binary Numerics)


**Transforms**: one-hot (categoricals) + binary numerics (≥ train mean).  
**Models**: KMeans (k=3,5,10), kNN (k=3,5,10, last 10 test rows), Linear SVM, 1×64 ReLU MLP.


### 4.1 KMeans Centroids (previews)

**Centroids k=3 (first 10 features)**

|   age |   fnlwgt |   education_num |   capital_gain |   capital_loss |   hours_per_week |   workclass_Federal-gov |   workclass_Local-gov |   workclass_Private |   workclass_Self-emp-inc |
|------:|---------:|----------------:|---------------:|---------------:|-----------------:|------------------------:|----------------------:|--------------------:|-------------------------:|
| 0.42  |    0.421 |           0.312 |          0.054 |          0.034 |            0.17  |                   0.032 |                 0.084 |               0.781 |                    0.013 |
| 0.279 |    0.478 |           0.274 |          0.054 |          0.035 |            0.285 |                   0.027 |                 0.049 |               0.788 |                    0.024 |
| 0.61  |    0.425 |           0.375 |          0.121 |          0.065 |            0.423 |                   0.034 |                 0.068 |               0.675 |                    0.06  |

**Centroids k=5 (first 10 features)**

|   age |   fnlwgt |   education_num |   capital_gain |   capital_loss |   hours_per_week |   workclass_Federal-gov |   workclass_Local-gov |   workclass_Private |   workclass_Self-emp-inc |
|------:|---------:|----------------:|---------------:|---------------:|-----------------:|------------------------:|----------------------:|--------------------:|-------------------------:|
| 0.588 |    0.431 |           0     |          0.093 |          0.051 |            0.369 |                   0.028 |                 0.058 |               0.711 |                    0.047 |
| 0.132 |    0.444 |           0.334 |          0.036 |          0.028 |            0.145 |                   0.025 |                 0.061 |               0.837 |                    0.007 |
| 0.651 |    0.402 |           0.295 |          0.068 |          0.039 |            0.188 |                   0.037 |                 0.104 |               0.735 |                    0.018 |
| 0.269 |    0.481 |           0.267 |          0.051 |          0.034 |            0.281 |                   0.026 |                 0.048 |               0.794 |                    0.023 |
| 0.651 |    0.414 |           1     |          0.171 |          0.088 |            0.515 |                   0.044 |                 0.086 |               0.613 |                    0.083 |

**Centroids k=10 (first 10 features)**

|   age |   fnlwgt |   education_num |   capital_gain |   capital_loss |   hours_per_week |   workclass_Federal-gov |   workclass_Local-gov |   workclass_Private |   workclass_Self-emp-inc |
|------:|---------:|----------------:|---------------:|---------------:|-----------------:|------------------------:|----------------------:|--------------------:|-------------------------:|
| 0.604 |    0.433 |          -0     |          0.094 |          0.051 |            0.391 |                   0.033 |                 0.063 |               0.691 |                    0.055 |
| 0.073 |    0.486 |           0.124 |          0.023 |          0.022 |            0.147 |                   0.014 |                 0.039 |               0.864 |                    0.012 |
| 0.653 |    0.415 |           1     |          0.171 |          0.089 |            0.524 |                   0.043 |                 0.089 |               0.606 |                    0.085 |
| 0.518 |    0.393 |           0.396 |          0.124 |          0.06  |            0.189 |                   0.029 |                 0.107 |               0.701 |                    0.029 |
| 0.368 |    0.482 |           0.015 |          0.051 |          0.039 |            0.338 |                   0.026 |                 0.035 |               0.799 |                    0.027 |
| 0.599 |    0.426 |           0.233 |          0.048 |          0.028 |            0.185 |                   0.041 |                 0.096 |               0.751 |                    0.014 |
| 0.378 |    0.451 |           1     |          0.098 |          0.052 |            0.416 |                   0.048 |                 0.119 |               0.646 |                    0.03  |
| 0.54  |    0.409 |           0.107 |          0.037 |          0.028 |            0.158 |                   0.031 |                 0.052 |               0.836 |                    0.006 |
| 0.538 |    0.427 |           0.077 |          0.091 |          0.053 |            0.301 |                   0.016 |                 0.039 |               0.773 |                    0.025 |
| 0.052 |    0.449 |           0.19  |          0.018 |          0.022 |            0.051 |                   0.013 |                 0.044 |               0.884 |                    0.008 |

![KMeans (k=3) heatmap — first 25 features](fig_task2_kmeans_k3_heatmap.png)

### 4.2 kNN — Accuracy on Last 10 Test Rows

|   k |   last10_accuracy |
|----:|------------------:|
|   3 |               0.8 |
|   5 |               0.9 |
|  10 |               0.9 |

![kNN last-10 accuracy vs k](fig_task2_knn_last10.png)

### 4.3 Linear SVM & MLP — Per-Class Metrics

**SVM (hinge loss, linear kernel)**

| class   |   TP rate (recall) |   FP rate |   precision |   recall |     F1 |
|:--------|-------------------:|----------:|------------:|---------:|-------:|
| <=50K   |             0.9287 |    0.4195 |      0.8718 |   0.9287 | 0.8993 |
| >50K    |             0.5805 |    0.0713 |      0.7262 |   0.5805 | 0.6452 |

**Macro-Avg** — Precision: 0.7990, Recall: 0.7546, F1: 0.7722

**MLP (1 hidden layer × 64, ReLU, max_iter=200)**

| class   |   TP rate (recall) |   FP rate |   precision |   recall |     F1 |
|:--------|-------------------:|----------:|------------:|---------:|-------:|
| <=50K   |             0.8873 |    0.3857 |      0.876  |   0.8873 | 0.8816 |
| >50K    |             0.6143 |    0.1127 |      0.6397 |   0.6143 | 0.6268 |

**Macro-Avg** — Precision: 0.7579, Recall: 0.7508, F1: 0.7542

![Task 2 F1 comparison — SVM vs MLP](fig_task2_f1_svm_vs_mlp.png)

## 5. Interpretation & Discussion


- **Imbalance**: `<=50K` dominates; most models achieve higher recall on this class. Precision/recall trade-offs for `>50K` depend on thresholds and regularization.
- **DT vs NB**: Trees can capture interactions among one-hot categories but overfit without constraints. NB is bias‑heavy but robust on high‑dimensional one‑hot; who wins depends on depth/alpha and feature sparsity.
- **SVM vs MLP**: With binary numerics + one‑hots, a **linear decision boundary** often works well (SVM). A small MLP may match/exceed with enough epochs but risks overfitting without regularization.
- **KMeans**: Centroid values in {0,1}-like features reflect feature prevalence. Interpreting clusters meaningfully requires mapping columns back to original categories (not shown here).
- **kNN**: Last‑10 test probe is tiny; a few mislabeled/ambiguous points swing accuracy. Use it as a consistency check, not as a headline metric.


## 6. Major Code Excerpts

### 6.1 Task 1 (DT/NB)

```python
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import BernoulliNB

ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
pipe_dt = Pipeline([("ohe", ohe), ("clf", DecisionTreeClassifier(random_state=42))])
pipe_nb = Pipeline([("ohe", ohe), ("clf", BernoulliNB())])
```

### 6.2 Task 2 (KMeans, kNN, SVM, MLP)

```python
# Numeric binarization by train-set mean
means = Xtr_num.mean(axis=0)
Xtr_num_bin = (Xtr_num >= means).astype(int)
Xte_num_bin = (Xte_num >= means).astype(int)

# Models
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier

km = KMeans(n_clusters=k, n_init=10, random_state=42)
knn = KNeighborsClassifier(n_neighbors=k)
svm = LinearSVC(random_state=42)
mlp = MLPClassifier(hidden_layer_sizes=(64,), activation="relu", max_iter=200, random_state=42)
```

## 7. Reproducibility & Environment


- Python: `3.11.8`  
- numpy: `1.24.0` • pandas: `1.5.3` • matplotlib: `3.6.3` • scikit-learn: `1.1.3`  
- Random seeds: `random_state=42` used where applicable (DecisionTree, KMeans, SVM, MLP).
- To rebuild results: run the provided script (`adult_project.py`) with `adult.data` / `adult.test` in the same folder, then re-run this report builder.
