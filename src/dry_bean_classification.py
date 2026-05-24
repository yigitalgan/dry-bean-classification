# %% [markdown]
# # Dry Bean Classification
#
# Classical machine learning comparison on the UCI Dry Bean Dataset.
#

# %%
""" import necessary libraries """
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from IPython.display import display
except ImportError:
    display = print

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, classification_report
)

# %%
"""Load dataset.

The dataset is intentionally not included in this repository. Download the Dry Bean Dataset
from the UCI Machine Learning Repository and place `Dry_Bean_Dataset.xlsx` under `data/`.
You may also set the DRY_BEAN_DATASET environment variable to a custom file path.
"""

candidate_paths = [
    os.environ.get("DRY_BEAN_DATASET"),
    os.path.join("data", "Dry_Bean_Dataset.xlsx"),
    "Dry_Bean_Dataset.xlsx",
]

dataset_path = next((path for path in candidate_paths if path and os.path.exists(path)), None)
if dataset_path is None:
    raise FileNotFoundError(
        "Dry_Bean_Dataset.xlsx was not found. Place it at data/Dry_Bean_Dataset.xlsx "
        "or set the DRY_BEAN_DATASET environment variable."
    )

print("Dataset path:", dataset_path)
df = pd.read_excel(dataset_path)

print("Shape:", df.shape)
display(df.head())

# %% [markdown]
# ## 1. Pre-processing and Data Understanding
# 
# In this section we:
# 1. Inspect the dataset schema (columns, dtypes, shape).
# 2. Check for missing values and duplicates.
# 3. Separate features (**X**) and target label (**y = Class**).
# 4. Encode class labels into integers using `LabelEncoder` (needed for scikit-learn models).
# 
# **Scaling decision:** Distance-based models such as **kNN** and margin-based models such as **SVM** are sensitive to feature scale.
# We therefore standardize features with `StandardScaler` **fitted only on the training set** to avoid data leakage.
# Random Forest is tree-based and does **not** require scaling.

# %%
# Basic data inspection
print("Columns:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values per column:")
print(df.isnull().sum())

num_duplicates = df.duplicated().sum()
print("\nNumber of duplicate rows:", num_duplicates)

if num_duplicates > 0:
    df = df.drop_duplicates().reset_index(drop=True)
    print("Duplicates removed. New shape:", df.shape)

# Class distribution (full output)
print("\nClass distribution:")
print(df["Class"].value_counts().to_string())

print("\nNumber of classes:", df["Class"].nunique())
print("Class labels:", sorted(df["Class"].unique()))

# Feature / target split
X = df.drop("Class", axis=1)
y = df["Class"]

# Encode target labels
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("\nEncoded class mapping:")
for i, cls in enumerate(label_encoder.classes_):
    print(f"{i}: {cls}")

# %% [markdown]
# ### Notes / Rationale (write-up)
# 
# - **Missing values:** If there are no missing values, we do not need imputation.
# - **Duplicates:** If duplicates exist, removing them prevents the model from memorizing repeated rows.
# - **Label encoding:** Converts class names (strings) to integer IDs. We keep the mapping for interpretation and plotting.
# - **Leakage avoidance:** Any transformation that learns from data (e.g., scaling) must be **fit on train only** and then applied to validation/test.

# %% [markdown]
# ## 2. Dataset Split (70/10/20)
# 
# We split the dataset into:
# - **Train (70%)**: used to fit model parameters
# - **Validation (10%)**: used to choose hyperparameters (e.g., k in kNN, C/gamma in SVM)
# - **Test (20%)**: used once for the final unbiased evaluation
# 
# We use `stratify` to preserve class proportions across the splits.

# %%
# Train / Validation / Test split (70 / 10 / 20)

# First split: test = 20%
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

# Second split: from remaining 80%, take 12.5% as validation => total 10%
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=0.125,
    random_state=42,
    stratify=y_temp
)

print("Train:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)

total = len(df)
print("\nRatios:")
print("Train:", len(X_train)/total)
print("Val  :", len(X_val)/total)
print("Test :", len(X_test)/total)

# Scaling (for kNN / SVM / Naive Bayes if desired)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # fit only on train
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print("\nScaling completed.")

# %% [markdown]
# ## 3. Classification Methods and Evaluation
# 
# For each model:
# 1. Tune hyperparameters on the **validation** set (where applicable).
# 2. Retrain the best configuration on the **training** set.
# 3. Evaluate on the **test** set and report:
#    - Accuracy
#    - Macro Precision, Macro Recall, Macro F1
#    - Confusion Matrix

# %% [markdown]
# ### 3.1 k-Nearest Neighbors (kNN)
# 
# kNN is a distance-based classifier. It predicts a label by majority vote among the *k* nearest training samples.
# 
# **Hyperparameter tuned:** `k` (number of neighbors)  
# **Why scaling matters:** Distances are computed in feature space; unscaled features can dominate the distance.

# %%
# kNN: hyperparameter tuning on validation set

def evaluate_classification(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0)
    }

k_values = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19]
knn_val_results = []

for k in k_values:
    knn_model = KNeighborsClassifier(n_neighbors=k, weights="uniform")
    knn_model.fit(X_train_scaled, y_train)

    y_val_pred = knn_model.predict(X_val_scaled)
    metrics = evaluate_classification(y_val, y_val_pred)

    knn_val_results.append({"k": k, **metrics})

knn_val_df = pd.DataFrame(knn_val_results).sort_values(by="f1_macro", ascending=False)
display(knn_val_df)

best_k = int(knn_val_df.iloc[0]["k"])
print("Best k (validation f1_macro):", best_k)

# Final kNN model on test set
best_knn = KNeighborsClassifier(n_neighbors=best_k, weights="uniform")
best_knn.fit(X_train_scaled, y_train)
y_test_pred_knn = best_knn.predict(X_test_scaled)

knn_test_metrics = evaluate_classification(y_test, y_test_pred_knn)
print("\nkNN Test Metrics:")
for metric_name, value in knn_test_metrics.items():
    print(f"{metric_name}: {value:.4f}")

print("\nClassification Report (kNN - Test):")
print(classification_report(y_test, y_test_pred_knn, target_names=label_encoder.classes_, zero_division=0))

# Confusion Matrix
cm_knn = confusion_matrix(y_test, y_test_pred_knn)
fig, ax = plt.subplots(figsize=(8, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm_knn, display_labels=label_encoder.classes_)
disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
plt.title(f"kNN (k={best_k}) - Test Confusion Matrix")
plt.show()

# Validation tuning plot
plt.figure(figsize=(8,4))
plot_df = knn_val_df.sort_values("k")
plt.plot(plot_df["k"], plot_df["f1_macro"], marker="o")
plt.xlabel("k")
plt.ylabel("Validation F1-macro")
plt.title("kNN Validation Tuning")
plt.grid(True)
plt.show()

# %% [markdown]
# **Analysis (k-NN uniform):**
# - After standardization, the feature space becomes more balanced, making Euclidean distance a reasonable similarity measure.
# - Performance typically peaks at a moderate k: small k may overfit to noise/outliers, while large k may smooth the boundary too much.
# - The confusion matrix (off-diagonal entries) indicates which bean types have overlapping morphology-based features and are therefore harder to separate with a local distance rule.

# %% [markdown]
# ### 3.2 Naive Bayes (GaussianNB)
# 
# Gaussian Naive Bayes assumes each feature follows a Gaussian distribution **conditioned on the class** and that features are conditionally independent.
# 
# It is fast and often a strong baseline on tabular data. We report both validation and test performance.

# %%
# Naive Bayes (GaussianNB)

nb_model = GaussianNB()
nb_model.fit(X_train_scaled, y_train)  # scaled data can be used

# Validation performance
y_val_pred_nb = nb_model.predict(X_val_scaled)
nb_val_metrics = evaluate_classification(y_val, y_val_pred_nb)

print("Naive Bayes Validation Metrics:")
for metric_name, value in nb_val_metrics.items():
    print(f"{metric_name}: {value:.4f}")

# Test performance
y_test_pred_nb = nb_model.predict(X_test_scaled)
nb_test_metrics = evaluate_classification(y_test, y_test_pred_nb)

print("\nNaive Bayes Test Metrics:")
for metric_name, value in nb_test_metrics.items():
    print(f"{metric_name}: {value:.4f}")

print("\nClassification Report (Naive Bayes - Test):")
print(classification_report(y_test, y_test_pred_nb, target_names=label_encoder.classes_, zero_division=0))

# Confusion Matrix
cm_nb = confusion_matrix(y_test, y_test_pred_nb)
fig, ax = plt.subplots(figsize=(8, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm_nb, display_labels=label_encoder.classes_)
disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
plt.title("Naive Bayes - Test Confusion Matrix")
plt.show()

# %% [markdown]
# **Analysis:** Naive Bayes is fast and interpretable but the independence assumption is often violated. Features like `Area` and `ConvexArea` are heavily correlated, which can degrade NB performance compared to distance-based or ensemble methods.

# %% [markdown]
# ### 3.3 Weighted kNN (Distance-Weighted)
# 
# Weighted kNN is similar to kNN but gives **higher weight to closer neighbors** (using `weights="distance"`).
# 
# **Hyperparameter tuned:** `k`  
# This variant can improve performance when the nearest neighbors are significantly more informative than farther ones.

# %%
# Weighted kNN (distance-weighted)

wknn_val_results = []

for k in k_values:
    wknn_model = KNeighborsClassifier(n_neighbors=k, weights="distance")
    wknn_model.fit(X_train_scaled, y_train)

    y_val_pred_wknn = wknn_model.predict(X_val_scaled)
    metrics = evaluate_classification(y_val, y_val_pred_wknn)

    wknn_val_results.append({"k": k, **metrics})

wknn_val_df = pd.DataFrame(wknn_val_results).sort_values(by="f1_macro", ascending=False)
display(wknn_val_df)

best_k_w = int(wknn_val_df.iloc[0]["k"])
print("Best k for weighted-kNN:", best_k_w)

# Final weighted-kNN on test
best_wknn = KNeighborsClassifier(n_neighbors=best_k_w, weights="distance")
best_wknn.fit(X_train_scaled, y_train)
y_test_pred_wknn = best_wknn.predict(X_test_scaled)

wknn_test_metrics = evaluate_classification(y_test, y_test_pred_wknn)
print("\nWeighted-kNN Test Metrics:")
for metric_name, value in wknn_test_metrics.items():
    print(f"{metric_name}: {value:.4f}")

# Confusion matrix
cm_wknn = confusion_matrix(y_test, y_test_pred_wknn)
fig, ax = plt.subplots(figsize=(8, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm_wknn, display_labels=label_encoder.classes_)
disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
plt.title(f"Weighted-kNN (k={best_k_w}) - Test Confusion Matrix")
plt.show()

# %% [markdown]
# **Analysis (Weighted k-NN):**
# - Distance weighting often improves (or matches) uniform k-NN because the closest samples dominate the vote, which can help in dense regions and near decision boundaries.
# - If classes are highly overlapping, weighting alone may not fully eliminate confusions; it mainly helps when “true” neighbours are very close but the neighbourhood also contains mixed classes.

# %% [markdown]
# ### 3.4 Random Forest
# 
# Random Forest is an ensemble of decision trees trained on bootstrap samples with random feature selection.
# It typically performs well on tabular data and is robust to feature scaling.
# 
# **Hyperparameters tuned:** `n_estimators` (number of trees), `max_depth` (tree depth)

# %%
# Random Forest - validation tuning

rf_results = []

for n_trees in [50, 100, 200]:
    for depth in [None, 10, 20, 30]:
        rf_model = RandomForestClassifier(
            n_estimators=n_trees,
            max_depth=depth,
            random_state=42,
            n_jobs=-1
        )
        rf_model.fit(X_train, y_train)  # no scaling required for RF

        y_val_pred_rf = rf_model.predict(X_val)
        metrics = evaluate_classification(y_val, y_val_pred_rf)

        rf_results.append({
            "n_estimators": n_trees,
            "max_depth": depth,
            **metrics
        })

rf_val_df = pd.DataFrame(rf_results).sort_values(by="f1_macro", ascending=False)
display(rf_val_df)

best_rf = rf_val_df.iloc[0]
print("Best RF params:")
print(best_rf)

final_rf = RandomForestClassifier(
    n_estimators=int(best_rf["n_estimators"]),
    max_depth=None if pd.isna(best_rf["max_depth"]) else int(best_rf["max_depth"]),
    random_state=42,
    n_jobs=-1
)
final_rf.fit(X_train, y_train)
y_test_pred_rf = final_rf.predict(X_test)

rf_test_metrics = evaluate_classification(y_test, y_test_pred_rf)
print("\nRandom Forest Test Metrics:")
for metric_name, value in rf_test_metrics.items():
    print(f"{metric_name}: {value:.4f}")

# --- Random Forest Confusion Matrix (Test) ---
cm_rf = confusion_matrix(y_test, y_test_pred_rf)

fig, ax = plt.subplots(figsize=(8, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm_rf, display_labels=label_encoder.classes_)
disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
plt.title("Random Forest - Test Confusion Matrix")
plt.show()

# %% [markdown]
# **Analysis:** Random Forest is robust against overfitting due to bagging and random feature selection. Unlimited depth trees can memorise the training data but the ensemble effect averages out individual errors. More trees improve stability at the cost of compute time.

# %% [markdown]
# ### 3.5 Support Vector Machine (SVM)
# 
# SVM learns a decision boundary with maximum margin. We try:
# - **Linear kernel** (fast, good when data is roughly linearly separable)
# - **RBF kernel** (non-linear, can capture complex boundaries)
# 
# **Hyperparameters tuned:** `C` (regularization), and for RBF `gamma` (kernel width).  
# SVM is scale-sensitive; therefore we use standardized features.

# %%
# SVM - validation tuning

svm_results = []

for kernel in ["linear", "rbf"]:
    for C in [0.1, 1, 10]:
        if kernel == "linear":
            svm_model = SVC(kernel=kernel, C=C, random_state=42)
            svm_model.fit(X_train_scaled, y_train)

            y_val_pred_svm = svm_model.predict(X_val_scaled)
            metrics = evaluate_classification(y_val, y_val_pred_svm)

            svm_results.append({
                "kernel": kernel, "C": C, "gamma": None, **metrics
            })
        else:
            for gamma in ["scale", 0.01, 0.1, 1]:
                svm_model = SVC(kernel=kernel, C=C, gamma=gamma, random_state=42)
                svm_model.fit(X_train_scaled, y_train)

                y_val_pred_svm = svm_model.predict(X_val_scaled)
                metrics = evaluate_classification(y_val, y_val_pred_svm)

                svm_results.append({
                    "kernel": kernel, "C": C, "gamma": gamma, **metrics
                })

svm_val_df = pd.DataFrame(svm_results).sort_values(by="f1_macro", ascending=False)
display(svm_val_df)

best_svm = svm_val_df.iloc[0]
print("Best SVM params:")
print(best_svm)

# Final SVM test
if best_svm["kernel"] == "linear":
    final_svm = SVC(kernel="linear", C=best_svm["C"], random_state=42)
else:
    final_svm = SVC(kernel="rbf", C=best_svm["C"], gamma=best_svm["gamma"], random_state=42)

final_svm.fit(X_train_scaled, y_train)
y_test_pred_svm = final_svm.predict(X_test_scaled)

svm_test_metrics = evaluate_classification(y_test, y_test_pred_svm)
print("\nSVM Test Metrics:")
for metric_name, value in svm_test_metrics.items():
    print(f"{metric_name}: {value:.4f}")

# --- SVM Confusion Matrix (Test) ---
cm_svm = confusion_matrix(y_test, y_test_pred_svm)

fig, ax = plt.subplots(figsize=(8, 8))
disp = ConfusionMatrixDisplay(confusion_matrix=cm_svm, display_labels=label_encoder.classes_)
disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
plt.title("SVM - Test Confusion Matrix")
plt.show()

# %% [markdown]
# **Analysis:** SVM with RBF kernel can capture non-linear boundaries and tends to generalise well after hyperparameter tuning. The regularisation parameter C controls the trade-off between margin width and training error. Linear SVM is faster but may under-fit complex distributions. Polynomial kernels can capture higher-order interactions.

# %% [markdown]
# ## 4. Final Comparison and Conclusions
# 
# The table above compares models on the **test set**.  
# For model selection, we primarily consider **macro F1-score** because it is more informative than accuracy when class-wise performance matters.
# 
# In your report, briefly discuss:
# - SVM has the highest F1 score
# - But random forest and kNN algorithms are also really close.

# %%
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def test_metrics(model, X_test, y_test):
    y_pred = model.predict(X_test)
    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision(macro)": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "Recall(macro)": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "F1(macro)": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }

# %%
results = []

results.append({"Model":"kNN", **test_metrics(best_knn, X_test_scaled, y_test)})
results.append({"Model":"Weighted-kNN", **test_metrics(best_wknn, X_test_scaled, y_test)})
results.append({"Model":"Naive Bayes", **test_metrics(nb_model, X_test_scaled, y_test)})
results.append({"Model":"Random Forest", **test_metrics(final_rf, X_test, y_test)})  # RF uses unscaled features (tree-based)
results.append({"Model":"SVM", **test_metrics(final_svm, X_test_scaled, y_test)})

results_df = pd.DataFrame(results).sort_values("F1(macro)", ascending=False)
display(results_df)

# %% [markdown]
# ### (Optional) k-Fold Cross-Validation on Train+Validation
# 
# As an additional robustness check, we can estimate performance using **k-fold cross-validation** on the combined train+validation set.
# This does **not** use the test set, so it remains a fair diagnostic.
# 
# We report **macro F1** across folds (mean ± std).  

# %%
# Combine train and validation for cross-validation
X_trainval_scaled = np.vstack([X_train_scaled, X_val_scaled])
y_trainval = np.concatenate([y_train, y_val])

# For Random Forest, use unscaled features
X_trainval = pd.concat([X_train, X_val], axis=0)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_results = []

# kNN (best_k)
knn_cv = KNeighborsClassifier(n_neighbors=best_k, weights="uniform")
scores = cross_val_score(knn_cv, X_trainval_scaled, y_trainval, cv=cv, scoring="f1_macro")
cv_results.append({"Model": f"kNN (k={best_k})", "CV_F1_macro_mean": scores.mean(), "CV_F1_macro_std": scores.std()})

# Weighted kNN (best_k_w)
wknn_cv = KNeighborsClassifier(n_neighbors=best_k_w, weights="distance")
scores = cross_val_score(wknn_cv, X_trainval_scaled, y_trainval, cv=cv, scoring="f1_macro")
cv_results.append({"Model": f"Weighted-kNN (k={best_k_w})", "CV_F1_macro_mean": scores.mean(), "CV_F1_macro_std": scores.std()})

# Naive Bayes
nb_cv = GaussianNB()
scores = cross_val_score(nb_cv, X_trainval_scaled, y_trainval, cv=cv, scoring="f1_macro")
cv_results.append({"Model": "Naive Bayes", "CV_F1_macro_mean": scores.mean(), "CV_F1_macro_std": scores.std()})

# Random Forest
rf_cv = RandomForestClassifier(
    n_estimators=int(best_rf["n_estimators"]),
    max_depth=None if pd.isna(best_rf["max_depth"]) else int(best_rf["max_depth"]),
    random_state=42,
    n_jobs=-1
)
scores = cross_val_score(rf_cv, X_trainval, y_trainval, cv=cv, scoring="f1_macro")
cv_results.append({"Model": "Random Forest", "CV_F1_macro_mean": scores.mean(), "CV_F1_macro_std": scores.std()})

# SVM (best_svm)
if best_svm["kernel"] == "linear":
    svm_cv = SVC(kernel="linear", C=float(best_svm["C"]), random_state=42)
else:
    svm_cv = SVC(kernel="rbf", C=float(best_svm["C"]), gamma=best_svm["gamma"], random_state=42)

scores = cross_val_score(svm_cv, X_trainval_scaled, y_trainval, cv=cv, scoring="f1_macro")
cv_results.append({"Model": "SVM", "CV_F1_macro_mean": scores.mean(), "CV_F1_macro_std": scores.std()})

cv_df = pd.DataFrame(cv_results).sort_values("CV_F1_macro_mean", ascending=False)
display(cv_df)


