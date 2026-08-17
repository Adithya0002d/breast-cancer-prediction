# Breast Cancer Diagnosis Prediction

A binary classification project that predicts whether a breast tumor is
**malignant** or **benign** using cell nuclei measurements from the
Wisconsin Breast Cancer dataset (built into scikit-learn — no external
download required, fully reproducible).

## Overview

- Loads and explores the dataset (30 numeric features, 569 samples)
- Trains and compares two models: **Logistic Regression** and **Random Forest**
- Evaluates with accuracy, precision, recall, and F1 score
- Picks the best-performing model automatically
- Generates a confusion matrix (and feature importance plot, if Random Forest wins)

## Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Logistic Regression | 0.982 | 0.986 | 0.986 | 0.986 |
| Random Forest | 0.956 | 0.959 | 0.972 | 0.966 |

Logistic Regression performed best on this dataset after feature scaling.

## Tech Stack

- Python 3
- scikit-learn
- pandas / numpy
- matplotlib / seaborn

## Project Structure

```
breast-cancer-prediction/
├── model.py            # main training and evaluation script
├── requirements.txt    # dependencies
├── README.md
└── confusion_matrix.png (generated after running)
```

## How to Run

```bash
git clone https://github.com/<your-username>/breast-cancer-prediction.git
cd breast-cancer-prediction
pip install -r requirements.txt
python model.py
```

## What This Demonstrates

- End-to-end supervised ML workflow: load → split → scale → train → evaluate
- Comparing multiple algorithms objectively using consistent metrics
- Clean, modular, readable code (no notebook clutter)
- Data visualization for model interpretability

## Future Improvements

- Add cross-validation and hyperparameter tuning (GridSearchCV)
- Try additional models (SVM, XGBoost)
- Deploy as a simple API using Flask/FastAPI
