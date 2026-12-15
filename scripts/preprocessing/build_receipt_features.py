import json

import pandas as pd

from receipt_data import (
    PROJECT_ROOT, SAUCE_COLUMNS, basket_features, load_transactions, visible_basket,
)


def main():
    rows = []
    for receipt_id, receipt in load_transactions().groupby("id_bon", sort=False):
        timestamp = receipt["data_bon"].min()
        products = set(receipt["retail_product_name"])
        visible = visible_basket(receipt)
        mains = visible.loc[
            visible["product_category"].isin(["schnitzel", "main_dish"]),
            "retail_product_name",
        ]
        rows.append({
            "id_bon": receipt_id,
            "receipt_time": timestamp,
            "main_dish_key": json.dumps(sorted(set(mains)), ensure_ascii=False),
            **{column: int(sauce in products) for sauce, column in SAUCE_COLUMNS.items()},
            **basket_features(visible, timestamp),
        })

    features = pd.DataFrame(rows).fillna(0)
    output = PROJECT_ROOT / "data/processed/task_2_2_receipt_features.csv"
    features.to_csv(output, index=False)
    print(f"Task 2.2: wrote {len(features)} masked receipts to {output}")


if __name__ == "__main__":
    main()
