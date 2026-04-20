# Fraud Order Detection

Detecting fraudulent orders in an e-commerce supply chain using XGBoost and class-imbalance handling techniques (SMOTE). The project compares three modelling strategies and optimises the decision threshold for real-world deployment.

## Problem Statement
Fraud orders (`SUSPECTED_FRAUD` status) represent only **2.2%** of all orders — a severe class imbalance. A naive model ignoring this will achieve high accuracy by predicting "not fraud" every time while missing almost all actual fraud. This project addresses the imbalance head-on using SMOTE and threshold optimisation.

## Dataset
- **Source:** DataCo Supply Chain Dataset
- **Size:** 180,519 orders → 176,457 legitimate, 4,062 suspected fraud
- **Fraud rate:** ~2.2%

## Approach
1. **Baseline model** — XGBoost on raw imbalanced data (high accuracy, poor recall)
2. **50-50 SMOTE** — oversample minority class to full balance → maximises fraud recall
3. **30% SMOTE** — partial resampling → better precision/recall trade-off
4. **Threshold optimisation** — find the decision threshold that maximises F1 score
5. **Feature importance** — identify which features most strongly predict fraud

## Key Results
| Model | Fraud Recall | Fraud Precision | F1 | ROC-AUC |
|-------|-------------|-----------------|-----|---------|
| Imbalanced XGBoost | Low | 53% | Low | High |
| 50-50 SMOTE | High | Moderate | Good | High |
| 30% SMOTE | Balanced | Balanced | Good | High |
| **SMOTE + Optimal Threshold** | **Best balance** | **Best balance** | **Best** | High |

**Top fraud predictors:** Days for shipping (real vs scheduled), Benefit per order, Late delivery risk.

## Business Insight
- Use **50-50 SMOTE** when fraud prevention is top priority (financial transactions)
- Use **30% SMOTE + threshold tuning** when false positives have high customer cost

## Tech Stack
`Python` · `XGBoost` · `imbalanced-learn (SMOTE)` · `scikit-learn` · `pandas` · `seaborn` · `matplotlib`

## Files
| File | Description |
|------|-------------|
| `fraud_order_detection.ipynb` | Full analysis — EDA, 3 models, threshold optimisation, feature importance |
| `DataCoSupplyChainDataset.csv` | Source dataset |

## How to Run
```bash
pip install pandas numpy xgboost imbalanced-learn scikit-learn seaborn matplotlib
jupyter notebook fraud_order_detection.ipynb
```

> **Dataset Note:** `DataCoSupplyChainDataset.csv` (92MB) exceeds GitHub's file size limit and is excluded from this repo.
> Download it from Kaggle: [DataCo Smart Supply Chain](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis)
> Place the CSV in the root of this folder before running the notebook.
