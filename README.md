# Retail Basket Prediction and Recommendations

## Project aim

This machine learning project uses 7,869 historical retail receipts to study how the items already in a basket can help predict or recommend an additional purchase. The experiments compare basket-aware models with simple baselines on later receipts, using only the information that would be visible at recommendation time.

- **Task 2.1 — Purchase prediction.** Estimate whether a customer who has selected Crazy Schnitzel will also buy Crazy Sauce.
- **Task 2.2 — Sauce recommendation.** Rank eight sauces using the rest of the basket and compare the recommendations with popularity-based rankings.
- **Task 3 — Upsell ranking.** Hide a purchased drink, sauce, or side dish and evaluate where it ranks among eligible products absent from the visible basket.

The [English report](docs/raport_practica_ml.pdf) documents the methods and findings. The [LaTeX source](docs/raport_practica_ml.tex) is also included.

## Setup

Run these commands in PowerShell from the project root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the experiments

The input datasets are included in the repository.

| Task | Command |
| --- | --- |
| Task 2.1 — Crazy Sauce purchase prediction | `.\.venv\Scripts\python.exe scripts/task_2_1_logistic_regression.py` |
| Task 2.2 — Sauce recommendation | `.\.venv\Scripts\python.exe scripts/task_2_2_sauce_recommender.py` |
| Task 3 — Upsell ranking | `.\.venv\Scripts\python.exe scripts/task_3_upsell_ranking.py` |

Each experiment holds out approximately the last 20% of eligible receipts, with the cutoff at the start of a day. Model fitting, feature scaling, and popularity estimates use only earlier receipts. The summary CSVs record the cutoff date and the number of receipts in each split.

- **Task 2.1** saves [classification metrics](results/task_2_1_metrics.csv), [model coefficients](results/task_2_1_logistic_coefficients.csv), a [confusion matrix](docs/figures/task_2_1_confusion_matrix.jpg), and [ROC curves](docs/figures/task_2_1_roc_curve.jpg).
- **Task 2.2** saves [ranking metrics](results/task_2_2_ranking_metrics.csv) for receipts with at least one purchased sauce and [average precision by sauce](results/task_2_2_sauce_metrics.csv) across all test receipts.
- **Task 3** saves [ranking metrics](results/task_3_ranking_metrics.csv) and a [Hit@K comparison chart](results/task_3_hit_at_k_bar.png). Evaluation hides each distinct eligible product in turn. Candidates come from the training catalog and exclude products already visible in the basket.

## Regenerate the datasets

The first script reads the [raw transactions](data/raw/transactions.csv) and writes the [categorized transactions](data/intermediate/categorized_transactions.csv). The next two scripts extract labels from complete receipts, then remove sauces and packaging before calculating basket features. Task 3 builds its baskets and candidate catalog directly from the categorized transactions.

```powershell
.\.venv\Scripts\python.exe scripts/preprocessing/categorize_transactions.py
.\.venv\Scripts\python.exe scripts/preprocessing/build_crazy_schnitzel_features.py
.\.venv\Scripts\python.exe scripts/preprocessing/build_receipt_features.py
```

## Build the report

With a LaTeX distribution installed, run the following from the project root.

```powershell
Set-Location docs
pdflatex -interaction=nonstopmode -halt-on-error raport_practica_ml.tex
pdflatex -interaction=nonstopmode -halt-on-error raport_practica_ml.tex
```

## Run the tests

The tests verify that sauces are removed before feature aggregation and that receipts from the cutoff day go into the test set.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
