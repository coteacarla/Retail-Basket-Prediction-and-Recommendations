from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier

from preprocessing.receipt_data import PROJECT_ROOT, SAUCES, chronological_split, load_transactions


ELIGIBLE_CATEGORIES = {"drink", "sauce", "side_dish"}
K_VALUES = (1, 3, 5)


def receipt_data():
    transactions = load_transactions()
    eligible = (
        transactions["product_category"].isin(ELIGIBLE_CATEGORIES)
        | transactions["retail_product_name"].isin(SAUCES)
    )
    transactions["eligible"] = eligible
    rows = []
    for receipt_id, receipt in transactions.groupby("id_bon", sort=False):
        targets = set(receipt.loc[receipt["eligible"], "retail_product_name"])
        if not targets:
            continue
        visible = set(receipt.loc[receipt["product_category"] != "packaging", "retail_product_name"])
        rows.append({
            "id_bon": receipt_id, "receipt_time": receipt["data_bon"].min(),
            "products": visible, "targets": targets,
        })
    return pd.DataFrame(rows), transactions


def make_examples(receipts):
    """Hide a distinct SKU once per receipt for a recommendation of a new SKU."""
    features, baskets, targets = [], [], []
    for receipt in receipts.itertuples(index=False):
        timestamp = receipt.receipt_time
        for target in sorted(receipt.targets):
            basket = receipt.products - {target}
            features.append({
                **{f"item:{product}": 1 for product in basket},
                f"weekday:{timestamp.day_of_week}": 1,
                f"period:{timestamp.hour // 4}": 1,
            })
            baskets.append(basket)
            targets.append(target)
    return features, baskets, np.array(targets)


def class_probabilities(model, X, class_count):
    scores = np.zeros((len(X), class_count))
    scores[:, model.classes_] = model.predict_proba(X)
    return scores


def knn_scores(X_train, y_train, X_test, class_count, k=15):
    train = X_train.astype(np.float32)
    test = X_test.astype(np.float32)
    scores = np.zeros((len(test), class_count))
    train_size = train.sum(axis=1)
    for start in range(0, len(test), 128):
        chunk = test[start:start + 128]
        intersection = chunk @ train.T
        union = chunk.sum(axis=1)[:, None] + train_size - intersection
        similarity = intersection / np.maximum(union, 1)
        neighbors = np.argsort(-similarity, axis=1, kind="stable")[:, :k]
        weights = np.take_along_axis(similarity, neighbors, axis=1) ** 3
        np.add.at(
            scores[start:start + len(chunk)],
            (np.arange(len(chunk))[:, None], y_train[neighbors]), weights,
        )
    totals = scores.sum(axis=1, keepdims=True)
    return np.divide(scores, totals, out=scores, where=totals > 0)


def adaboost_scores(X_train, y_train, X_test, class_count, rounds=50):
    """Combine SAMME votes from depth-three trees fitted with round-specific weights."""
    weights = np.full(len(y_train), 1 / len(y_train))
    votes = np.zeros((len(X_test), class_count))
    if class_count == 1:
        votes[:, 0] = 1
        return votes, 0
    fitted = 0
    for _ in range(rounds):
        tree = DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42)
        tree.fit(X_train, y_train, sample_weight=weights)
        incorrect = tree.predict(X_train) != y_train
        error = weights @ incorrect
        if error >= 1 - 1 / class_count:
            break

        error = max(error, 1e-12)
        alpha = np.log((1 - error) / error) + np.log(class_count - 1)
        votes[np.arange(len(X_test)), tree.predict(X_test)] += alpha
        fitted += 1
        if not incorrect.any():
            break
        weights *= np.exp(alpha * incorrect)
        weights /= weights.sum()
    return votes, fitted


def ranking_metrics(scores, allowed, target_indices, prior):
    # A shared popularity tie break keeps each ranker's ordering reproducible.
    popularity_order = np.argsort(-prior, kind="stable")
    eligible_scores = np.where(allowed, scores, -np.inf)
    ranked = popularity_order[np.argsort(-eligible_scores[:, popularity_order], axis=1, kind="stable")]
    hits = (ranked == target_indices[:, None]) & np.take_along_axis(allowed, ranked, axis=1)
    found = hits.any(axis=1)
    ranks = hits.argmax(axis=1) + 1
    return {
        **{f"hit_at_{k}": np.mean(found & (ranks <= k)) for k in K_VALUES},
        "mrr": np.mean(np.where(found, 1 / ranks, 0)),
    }


def save_figures(metrics):
    fig, axis = plt.subplots(figsize=(8, 5))
    for row in metrics.itertuples(index=False):
        axis.plot(K_VALUES, [row.hit_at_1, row.hit_at_3, row.hit_at_5],
                  marker="o", label=row.model)
    axis.set(xlabel="K", ylabel="Hit@K", xticks=K_VALUES, ylim=(0, 1))
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "docs/figures/task_3_hit_at_k_curve.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5))
    metrics.set_index("model")[["hit_at_1", "hit_at_3", "hit_at_5"]].rename(
        columns={f"hit_at_{k}": f"Hit@{k}" for k in K_VALUES},
    ).plot.barh(ax=axis)
    axis.set(xlabel="Hit rate", ylabel="", xlim=(0, 1))
    fig.tight_layout()
    fig.savefig(PROJECT_ROOT / "results/task_3_hit_at_k_bar.png", dpi=180)
    plt.close(fig)


def main():
    receipts, transactions = receipt_data()
    train, test, cutoff = chronological_split(receipts)
    train_features, _, y_train = make_examples(train)
    test_features, test_baskets, y_test = make_examples(test)
    catalog = np.unique(y_train)
    index = {product: i for i, product in enumerate(catalog)}
    y_train = np.array([index[product] for product in y_train])
    target_indices = np.array([index.get(product, -1) for product in y_test])
    allowed = np.array([[item not in basket for item in catalog] for basket in test_baskets])

    # The catalog, vocabulary, popularity and prices are estimated solely on earlier receipts.
    vectorizer = DictVectorizer(sparse=False)
    X_train = vectorizer.fit_transform(train_features)
    X_test = vectorizer.transform(test_features)
    counts = Counter(y_train)
    prior = np.array([counts[i] for i in range(len(catalog))])
    priced = transactions.loc[
        transactions["id_bon"].isin(train["id_bon"]) & transactions["eligible"]
    ].groupby("retail_product_name")["SalePriceWithVAT"].agg(["mean", "sum"]).loc[catalog]

    nb = MultinomialNB(alpha=5).fit(X_train, y_train)
    tree = DecisionTreeClassifier(criterion="entropy", max_depth=6, random_state=42)
    tree.fit(X_train, y_train)
    boosted, rounds = adaboost_scores(X_train, y_train, X_test, len(catalog))
    nb_scores = class_probabilities(nb, X_test, len(catalog))
    value_weight = priced["mean"].to_numpy() ** 0.1 * prior ** 0.05

    models = {
        "Popularity": np.broadcast_to(prior, allowed.shape),
        "Historical revenue": np.broadcast_to(priced["sum"].to_numpy(), allowed.shape),
        "Naive Bayes": nb_scores,
        "Naive Bayes (price weighted)": nb_scores ** 0.85 * value_weight,
        "Jaccard k-NN": knn_scores(X_train, y_train, X_test, len(catalog)),
        "Entropy tree": class_probabilities(tree, X_test, len(catalog)),
        "AdaBoost (SAMME)": boosted,
    }
    metrics = pd.DataFrame([
        {
            "model": model, "test_start": cutoff, "train_receipts": len(train),
            "test_receipts": len(test), "test_queries": len(y_test),
            "unseen_targets": (target_indices == -1).sum(),
            **ranking_metrics(scores, allowed, target_indices, prior),
        }
        for model, scores in models.items()
    ])
    metrics.to_csv(PROJECT_ROOT / "results/task_3_ranking_metrics.csv", index=False)
    save_figures(metrics)
    print(f"Task 3: {len(catalog)} training SKUs; AdaBoost fitted {rounds} rounds")
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
