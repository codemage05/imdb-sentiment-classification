import json
import unittest

import pandas as pd

from src.train import ROOT, split_reviews


class TrainingChecks(unittest.TestCase):
    def test_deduplication_before_split(self):
        data = [(f"Film {i}", "positive" if i % 2 else "negative") for i in range(40)]
        data.extend([("<b>FILM</b> 0", "negative"), ("Other", "positive"),
                     ("OTHER", "negative"), ("   ", "positive")])
        splits = split_reviews(pd.DataFrame(data, columns=["review", "sentiment"]))
        self.assertEqual([len(s) for s in splits], [24, 8, 8])
        texts = pd.concat(splits).text
        self.assertTrue(texts.is_unique)
        self.assertEqual(set(texts), {f"film {i}" for i in range(40)})

    def test_report_matches_selection_and_matrix(self):
        report = json.loads((ROOT / "results/metrics.json").read_text())
        scores = report["validation_models"]
        self.assertEqual(report["selected_by_macro_f1"], max(scores, key=lambda k: scores[k]["macro_f1"]))
        test = report["test_metrics"]
        (tn, fp), (fn, tp) = test["confusion_actual_rows_negative_first"]
        self.assertEqual(tn + fp + fn + tp, report["test"])
        self.assertAlmostEqual((tn + tp) / report["test"], test["accuracy"])
