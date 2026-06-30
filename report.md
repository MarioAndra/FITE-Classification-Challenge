# Experiment 3: Model Training & Results

## Overview

This report covers the training and evaluation of three gradient boosting classifiers on the FITE classification challenge dataset. All models were trained under identical conditions using 5-fold StratifiedKFold cross-validation with class imbalance handling.

## Dataset

- **Train**: 3200 samples, 21 numerical features (f1–f21), 3 target classes
- **Test**: 3200 samples (no target labels)
- **Class distribution**: class3 = 2916 (91.12%), class2 = 191 (5.97%), class1 = 93 (2.91%) — severely imbalanced
- **Preprocessing**: ID column removed, no missing values, no constant features, no scaling (tree-based models)

## Models & Training

All models used 1000 iterations, learning rate 0.05, early stopping (50 rounds), and class imbalance handling.

### 1. CatBoost (Section 3)

- **Params**: `loss_function=MultiClass`, `eval_metric=TotalF1`, `depth=8`, `l2_leaf_reg=3`, `auto_class_weights=Balanced`
- **CV Results**:
  - Accuracy: 0.9919 ± 0.0040
  - Macro F1: 0.9737 ± 0.0118
- **OOF Per-class F1**: class1 = 0.98, class2 = 0.95, class3 = 1.00

### 2. LightGBM (Section 5)

- **Params**: `objective=multiclass`, `num_leaves=31`, `class_weight=balanced`
- **CV Results**:
  - Accuracy: 0.9969 ± 0.0017
  - Macro F1: 0.9864 ± 0.0064
- **OOF Per-class F1**: class1 = 0.98, class2 = 0.98, class3 = 1.00

### 3. XGBoost (Section 6)

- **Params**: `objective=multi:softmax`, `eval_metric=mlogloss`, `max_depth=6`, sample weights with `compute_sample_weight(class_weight='balanced')`
- **CV Results**:
  - Accuracy: 0.9953 ± 0.0033
  - Macro F1: 0.9837 ± 0.0109
- **OOF Per-class F1**: class1 = 0.98, class2 = 0.97, class3 = 1.00

## Results Summary

| Model    | Accuracy       | Macro F1       |
|----------|---------------|----------------|
| CatBoost | 0.9919 ± 0.0040 | 0.9737 ± 0.0118 |
| LightGBM | 0.9969 ± 0.0017 | 0.9864 ± 0.0064 |
| XGBoost  | 0.9953 ± 0.0033 | 0.9837 ± 0.0109 |

All three models significantly outperform the naive majority-class baseline (91.12% accuracy), proving they learn all three classes rather than defaulting to the majority class.

## Best Model

LightGBM achieved the highest CV Macro F1 (0.9864) with the lowest variance (±0.0064), making it the best-performing model. Its final submission file (`submission_lightgbm.csv`) was selected for Kaggle submission.
