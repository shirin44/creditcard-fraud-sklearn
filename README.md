# creditcard-fraud-sklearn

This repository contains a small, beginner-friendly pipeline to experiment with the "Credit Card Fraud Detection" dataset (Kaggle) using Scikit-Learn. It includes data loading, basic preprocessing, training of two classifiers (SVM and Decision Tree), evaluation, and a tiny CLI to run the pipeline end-to-end.

Objectives
- Perform basic data preprocessing in Python
- Model a binary classification task using Scikit-Learn
- Train Support Vector Machine and Decision Tree models
- Run inference and assess model quality using metrics like precision, recall and ROC AUC

Introduction

This project is a hands-on lab to build a model that predicts whether a credit card transaction is fraudulent (1) or not (0). The original Kaggle dataset is highly imbalanced (frauds are rare). The pipeline here is intentionally simple so you can extend it as you learn.

Structure

- `requirements.txt` - Python dependencies
- `README.md` - this file
- `src/` - small library for data loading, preprocessing, training and evaluation
  - `src/data.py` - load the Kaggle CSV from `data/creditcard.csv` or generate synthetic data for quick runs
  - `src/preprocess.py` - scaling and train/test split
  - `src/models.py` - training functions for SVM and Decision Tree
  - `src/evaluate.py` - evaluation helpers
- `scripts/run_pipeline.py` - CLI to run an end-to-end pipeline and save models to `models/`
- `tests/` - small pytest that runs a smoke pipeline on synthetic data
- `data/` (gitignored) - where you can put `creditcard.csv` downloaded from Kaggle
- `models/` (gitignored) - trained model artifacts

Quickstart (without Kaggle credentials)

1. Create a virtual environment and install dependencies (using system python):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Run the baseline training using the real CSV placed at `data/creditcard.csv` (or use `--synthetic`):

```bash
python -m src.train_baselines --data data/creditcard.csv
# or for a fast synthetic run:
python -m src.train_baselines --synthetic
```

This will train an SVM and a Decision Tree on a generated imbalanced dataset, print evaluation metrics, and write models to `models/`.

Using the real Kaggle dataset

1. Sign in to Kaggle and create an API token (`kaggle.json`).
2. Install the Kaggle CLI and place the token in `~/.kaggle/kaggle.json` or follow Kaggle's instructions.
3. From the repository root, run:

```bash
mkdir -p data
kaggle datasets download -d mlg-ulb/creditcardfraud -f creditcard.csv -p data --unzip
```

4. Run the pipeline with the real CSV:

```bash
python scripts/run_pipeline.py --data data/creditcard.csv
```

Next steps / ideas

- Add cross-validation and hyperparameter search (GridSearchCV / RandomizedSearchCV)
- Try sampling strategies for the class imbalance (SMOTE, undersampling)
- Add logging, model versioning, and an experiment tracking tool (MLflow)

License & Notes

The Kaggle dataset has its own license — follow Kaggle's terms. The code in this repository is MIT-style permissive for learning and demo purposes.

Happy hacking!
# creditcard-fraud-sklearn