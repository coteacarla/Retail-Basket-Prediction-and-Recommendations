import unittest

import pandas as pd

from scripts.preprocessing.receipt_data import basket_features, chronological_split, visible_basket


class ExperimentProtocolTests(unittest.TestCase):
    def test_sauce_and_packaging_do_not_change_basket_features(self):
        columns = ["retail_product_name", "product_category", "SalePriceWithVAT"]
        rows = [
            ("Crazy Schnitzel", "schnitzel", 28.9),
            ("Crazy Sauce", "sauce", 4.0),
            ("Extra Cheddar Sauce", "extra", 5.0),
            ("Packaging", "packaging", 2.0),
        ]
        timestamp = pd.Timestamp("2025-11-09 12:00")
        observed = pd.DataFrame(rows[:1], columns=columns)
        completed = pd.DataFrame(rows, columns=columns)

        features = basket_features(visible_basket(completed), timestamp)

        self.assertEqual(features, basket_features(observed, timestamp))
        self.assertEqual(features["cart_size"], 1)
        self.assertEqual(features["total_value"], 28.9)

    def test_cutoff_day_is_entirely_in_the_test_set(self):
        receipts = pd.DataFrame({
            "id_bon": [5, 1, 4, 2, 3],
            "receipt_time": pd.to_datetime([
                "2025-11-09 15:00", "2025-11-07 12:00", "2025-11-09 13:00",
                "2025-11-08 12:00", "2025-11-09 11:00",
            ]),
        })

        train, test, cutoff = chronological_split(receipts)

        self.assertEqual(str(cutoff), "2025-11-09")
        self.assertEqual(train["id_bon"].tolist(), [1, 2])
        self.assertEqual(test["id_bon"].tolist(), [3, 4, 5])


if __name__ == "__main__":
    unittest.main()
