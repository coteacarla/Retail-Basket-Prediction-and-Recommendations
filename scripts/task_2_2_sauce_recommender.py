import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from preprocessing.receipt_data import (
    PROJECT_ROOT, SAUCE_COLUMNS, chronological_split, training_feature_columns,
)
from task_2_1_logistic_regression import forward_pass, train_logistic_regression


def popularity_scores(train, test, label_columns):
    prior = train[label_columns].mean().to_numpy()
    grouped = train.groupby("main_dish_key")[label_columns].agg(["sum", "size"])
    counts = grouped.xs("sum", axis=1, level=1).reindex(test["main_dish_key"]).fillna(0)
    sizes = grouped[(label_columns[0], "size")].reindex(test["main_dish_key"]).fillna(0)
    strength = 20
    by_main = (counts.to_numpy() + strength * prior) / (sizes.to_numpy()[:, None] + strength)
    return np.broadcast_to(prior, by_main.shape), by_main


def logistic_scores(train, test, label_columns):
    columns = training_feature_columns(
        train, ["id_bon", "receipt_time", "main_dish_key", *label_columns],
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[columns])
    X_test = scaler.transform(test[columns])
    scores = []
    for label in label_columns:
        target = train[label].to_numpy()
        if np.unique(target).size < 2:
            scores.append(np.full(len(test), target.mean()))
            continue
        weights, bias, _ = train_logistic_regression(
            X_train, target, n_iterations=1000, regularization=0.005 * len(train),
            early_stopping_patience=25, verbose=False,
        )
        scores.append(forward_pass(X_test, weights, bias))
    return np.column_stack(scores)


def ranking_metrics(labels, scores):
    has_sauce = labels.any(axis=1)
    ranking = np.argsort(-scores[has_sauce], axis=1, kind="stable")
    hits = np.take_along_axis(labels[has_sauce], ranking, axis=1)
    result = {
        f"hit_at_{k}": hits[:, :k].any(axis=1).mean() for k in (1, 3, 5)
    }
    result["mrr"] = np.mean(1 / (hits.argmax(axis=1) + 1))
    return result


def main():
    data = pd.read_csv(
        PROJECT_ROOT / "data/processed/task_2_2_receipt_features.csv",
        parse_dates=["receipt_time"],
    )
    train, test, cutoff = chronological_split(data)
    columns = list(SAUCE_COLUMNS.values())
    labels = test[columns].to_numpy()
    print(f"Task 2.2: cutoff {cutoff}; train {len(train)}, test {len(test)}")

    global_scores, by_main = popularity_scores(train, test, columns)
    models = {
        "Global popularity": global_scores,
        "Popularity by main dish": by_main,
        "Custom logistic": logistic_scores(train, test, columns),
    }
    results = []
    per_sauce = []
    for model, scores in models.items():
        by_sauce = []
        for i, sauce in enumerate(SAUCE_COLUMNS):
            ap = average_precision_score(labels[:, i], scores[:, i]) if labels[:, i].any() else np.nan
            by_sauce.append(ap)
            per_sauce.append({
                "model": model, "sauce": sauce, "test_positives": labels[:, i].sum(),
                "average_precision": ap,
            })
        results.append({
            "model": model, "test_start": cutoff, "train_receipts": len(train),
            "test_receipts": len(test), "sauce_positive_receipts": labels.any(axis=1).sum(),
            **ranking_metrics(labels, scores), "macro_average_precision": np.nanmean(by_sauce),
        })

    metrics = pd.DataFrame(results)
    metrics.to_csv(PROJECT_ROOT / "results/task_2_2_ranking_metrics.csv", index=False)
    pd.DataFrame(per_sauce).to_csv(PROJECT_ROOT / "results/task_2_2_sauce_metrics.csv", index=False)
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
