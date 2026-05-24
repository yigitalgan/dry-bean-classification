# Dry Bean Classification

A supervised machine learning project for classifying dry bean varieties using tabular morphological features. The project compares multiple Scikit-Learn classifiers, performs train/validation/test splitting, tunes key hyperparameters, and evaluates final models with standard multiclass classification metrics.

## Project Overview

The task is to classify dry beans into seven categories using the UCI Dry Bean Dataset. The dataset contains numerical shape descriptors extracted from bean images, such as area, perimeter, axis lengths, eccentricity, convex area, roundness, compactness, and shape factors.

Implemented models:

- k-Nearest Neighbors (kNN)
- Distance-weighted kNN
- Gaussian Naive Bayes
- Random Forest
- Support Vector Machine (SVM)

The workflow includes preprocessing, stratified splitting, hyperparameter selection on a validation set, final test evaluation, confusion matrices, and k-fold cross-validation.

## Dataset

This repository does **not** include the dataset.

Download the Dry Bean Dataset from the UCI Machine Learning Repository and place the Excel file here:

```text
data/Dry_Bean_Dataset.xlsx
```

The code also supports placing the file in the project root as:

```text
Dry_Bean_Dataset.xlsx
```

## Project Structure

```text
dry-bean-classification/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── .gitkeep
├── notebooks/
│   └── dry_bean_classification.ipynb
├── src/
│   └── dry_bean_classification.py
└── docs/
    ├── assignment-summary.md
    ├── cleanup-notes.md
    ├── cv-bullets.md
    └── github-upload-checklist.md
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

### Option 1: Jupyter Notebook

```bash
jupyter notebook notebooks/dry_bean_classification.ipynb
```

### Option 2: Python Script

```bash
python src/dry_bean_classification.py
```

The script expects the dataset at `data/Dry_Bean_Dataset.xlsx` by default. You can also pass a custom dataset path using an environment variable:

macOS / Linux:

```bash
DRY_BEAN_DATASET=/path/to/Dry_Bean_Dataset.xlsx python src/dry_bean_classification.py
```

Windows PowerShell:

```powershell
$env:DRY_BEAN_DATASET="C:\path\to\Dry_Bean_Dataset.xlsx"
python src/dry_bean_classification.py
```

## Methodology

1. Inspect dataset schema, missing values, duplicate rows, and class distribution.
2. Encode class labels with `LabelEncoder`.
3. Use stratified splitting:
   - 70% training
   - 10% validation
   - 20% testing
4. Standardize features where appropriate, especially for kNN and SVM.
5. Tune hyperparameters on the validation set:
   - kNN: number of neighbors
   - Weighted kNN: number of neighbors with distance weighting
   - Random Forest: number of trees and maximum depth
   - SVM: kernel, C, and gamma
6. Evaluate final models on the test set.
7. Report accuracy, macro precision, macro recall, macro F1-score, classification reports, confusion matrices, and k-fold cross-validation results.

## Notes

- The original assignment PDF is not included in this repository.
- The dataset is not included because the assignment explicitly requested not to submit it.
- Notebook outputs were cleared for privacy and reproducibility. Run the notebook locally after downloading the dataset to regenerate all outputs.
