"""Run with python -m unittest -v."""
import io
import unittest

import pandas as pd

from model import FEATURES, fit_demo, load_data


def fixture():
    patterns = pd.DataFrame({
        name: [float(1 + index % 3) for index in range(40)] for name in FEATURES
    })
    patterns.loc[0, "ca"] = None
    patterns["num"] = [0, 1, 0, 4] * 10
    return io.StringIO(patterns.to_csv(index=False, na_rep="?"))


class ModelTest(unittest.TestCase):
    def test_target_mapping_and_column_order(self):
        x, y = load_data(fixture())
        self.assertEqual(tuple(x.columns), FEATURES)
        self.assertEqual(y.head(4).tolist(), [0, 1, 0, 1])
        self.assertTrue(pd.isna(x.loc[0, "ca"]))

    def test_report_and_prediction(self):
        model, report = fit_demo(fixture())
        self.assertEqual(report["training_rows"], 32)
        self.assertEqual(report["test_rows"], 8)
        self.assertEqual(report["baseline_balanced_accuracy"], 0.5)
        self.assertEqual(sum(map(sum, report["confusion_matrix_0_then_1"])), 8)
        x, _ = load_data(fixture())
        self.assertIn(int(model.predict(x.head(1))[0]), (0, 1))

    def test_missing_columns_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, "Missing UCI columns"):
            load_data(io.StringIO("age,num\n45,0\n"))
