# E-Commerce User Analytics & ML

An end-to-end machine learning project that analyzes December 2019 e-commerce event data (~67M events, 4.5M users) to predict purchase behavior and segment customers.

## Overview

Two core tasks:

1. **Purchase Prediction (Classification)** — predict whether a user will make a purchase in days 21–31 based on their activity in days 1–20
2. **Customer Segmentation (Clustering)** — group users into behavioral segments using RFM (Recency, Frequency, Monetary) features

## Tech Stack

- **Python 3.13**
- **pandas, numpy, pyarrow** — data processing and Parquet I/O
- **scikit-learn** — ML models, cross-validation, scaling, metrics
- **Jupyter Notebook** — interactive development

## Project Structure

```
dm_proj/
├── Samplecsv.py                              # Sample 10k rows from raw CSV
├── preprocessing.ipynb                        # Clean raw data → 136 Parquet chunks
├── feature_engineering_classification.ipynb   # Build classification features
├── feature_engineering_clustering.ipynb       # Build clustering features
├── classification.ipynb                       # Balanced dataset classification
├── classification_balance.ipynb               # Tuned balanced classification
├── classification_imbalance.ipynb             # Imbalanced (early-window) classification
├── clustering.ipynb                           # Customer segmentation
├── clean_chunks/                              # 136 cleaned Parquet files (~3.3 GB)
└── data/
    ├── december_preview.csv                   # 10k-row sample
    ├── user_features.parquet                  # Features for all 4.5M users
    └── user_features_early.parquet            # Early-window features (3.1M users)
```

## Setup

```bash
# Activate the virtual environment
source env/bin/activate

# Launch Jupyter
jupyter notebook
```

> **Required:** Place the raw dataset `2019-Dec.csv.gz` in the project root before running `preprocessing.ipynb`.

## Notebook Pipeline

Run notebooks in order:

| Step | Notebook | Description |
|------|----------|-------------|
| 1 | `preprocessing.ipynb` | Chunk raw CSV (500k rows/chunk), clean, save as Parquet |
| 2a | `feature_engineering_classification.ipynb` | Extract per-user features with early/future time splits |
| 2b | `feature_engineering_clustering.ipynb` | Extract RFM features for clustering |
| 3a | `classification.ipynb` | Train 6 classifiers on balanced data |
| 3b | `classification_balance.ipynb` | Tuned balanced classification |
| 3c | `classification_imbalance.ipynb` | Train on early-window imbalanced data |
| 4 | `clustering.ipynb` | K-Means, DBSCAN, Hierarchical clustering |

## Features

10 engineered features per user:

| Feature | Description |
|---------|-------------|
| `recency` | Days since last activity |
| `frequency` | Total event count |
| `monetary_value` | Total amount spent |
| `view_count` | Number of product views |
| `cart_count` | Number of cart adds |
| `purchase_count` | Number of purchases |
| `category_diversity` | Unique product categories |
| `brand_diversity` | Unique brands interacted with |
| `avg_view_price` | Average price of viewed items |
| `avg_purchase_price` | Average price of purchased items |

## Models

**Classification:**
- Decision Tree, K-Nearest Neighbors, Naive Bayes, Linear SVM, Random Forest, Gradient Boosted Trees
- Evaluated with 5-fold stratified cross-validation
- Metrics: Accuracy, Precision, Recall, F1-score, ROC-AUC

**Clustering:**
- K-Means, DBSCAN, Hierarchical Clustering
- Evaluated with Silhouette Score and Davies-Bouldin Index

## Results Summary

**Balanced classification** — Best: Linear SVM (~99.9% accuracy, 1.0 AUC)

**Imbalanced (early-window) classification** — Best: Gradient Boosted Trees (~95% accuracy, 79.4% AUC, highly skewed ~95/5 class split)

**Clustering** — RFM-based segments capturing distinct buyer personas (high-value frequent buyers, browsers, one-time purchasers, etc.)

## Dataset

- **Source:** [eCommerce behavior data — Kaggle](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store)
- **Month:** December 2019
- **Events:** ~67.4M (view 93.5%, cart 4.9%, purchase 1.7%)
- **Users:** ~4.5M unique
