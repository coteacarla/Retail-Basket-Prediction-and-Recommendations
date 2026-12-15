from collections import Counter
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAUCES = (
    "Crazy Sauce", "Cheddar Sauce", "Extra Cheddar Sauce", "Garlic Sauce",
    "Tomato Sauce", "Blueberry Sauce", "Spicy Sauce", "Pink Sauce",
)
SAUCE_COLUMNS = {sauce: "has_" + sauce.lower().replace(" ", "_") for sauce in SAUCES}


def load_transactions():
    return pd.read_csv(
        PROJECT_ROOT / "data/intermediate/categorized_transactions.csv",
        parse_dates=["data_bon"],
    )


def visible_basket(receipt):
    # Both sauce tasks make a recommendation before sauces or packaging are added.
    is_hidden = (
        receipt["retail_product_name"].isin(SAUCES)
        | receipt["product_category"].isin(["sauce", "packaging"])
    )
    return receipt.loc[~is_hidden]


def basket_features(visible, timestamp):
    features = {
        "cart_size": len(visible),
        "distinct_products": visible["retail_product_name"].nunique(),
        "total_value": visible["SalePriceWithVAT"].sum(),
        "avg_price": visible["SalePriceWithVAT"].mean() if len(visible) else 0,
        f"weekday:{timestamp.day_of_week}": 1,
        f"hour:{timestamp.hour}": 1,
    }
    for product, count in Counter(visible["retail_product_name"]).items():
        features[f"item:{product}"] = count
    for category, count in Counter(visible["product_category"].dropna()).items():
        features[f"category:{category}"] = count
    return features


def chronological_split(receipts):
    """Split at midnight on the day containing the 80th percentile receipt."""
    ordered = receipts.sort_values(["receipt_time", "id_bon"])
    cutoff = ordered["receipt_time"].iloc[int(0.8 * len(ordered))].normalize()
    before = ordered["receipt_time"] < cutoff
    if not before.any() or before.all():
        raise ValueError("A chronological split needs receipts on both sides of the cutoff.")
    return ordered.loc[before], ordered.loc[~before], cutoff.date()


def training_feature_columns(train, excluded):
    # The CSV includes a union of columns, including SKUs first observed in test.
    candidates = train.drop(columns=excluded)
    return candidates.columns[(candidates != 0).any(axis=0)]
