import pandas as pd

from receipt_data import PROJECT_ROOT, basket_features, load_transactions, visible_basket


def main():
    rows = []
    for receipt_id, receipt in load_transactions().groupby("id_bon", sort=False):
        products = set(receipt["retail_product_name"])
        if "Crazy Schnitzel" not in products:
            continue
        timestamp = receipt["data_bon"].min()
        rows.append({
            "id_bon": receipt_id,
            "receipt_time": timestamp,
            "y": int("Crazy Sauce" in products),
            **basket_features(visible_basket(receipt), timestamp),
        })

    features = pd.DataFrame(rows).fillna(0)
    output = PROJECT_ROOT / "data/processed/task_2_1_crazy_schnitzel_features.csv"
    features.to_csv(output, index=False)
    print(f"Task 2.1: wrote {len(features)} masked receipts to {output}")


if __name__ == "__main__":
    main()
