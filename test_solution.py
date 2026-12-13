import math
import unittest

import numpy as np
import pandas as pd

from solution import (
    HISTORY,
    KEY,
    compare_text,
    fill_template,
    make_features,
    ndcg10,
    training_labels,
)


class RankingTests(unittest.TestCase):
    def test_linear_gain_and_tie(self):
        rows = pd.DataFrame([("a", "2", 3), ("a", "10", 1)], columns=KEY + ["target"])
        discount = 1 / math.log2(3)
        expected = (1 + 3 * discount) / (3 + discount)
        self.assertAlmostEqual(ndcg10(rows, [0, 0]), expected)
        self.assertAlmostEqual(ndcg10(rows, [2, 1]), 1)
        np.testing.assert_allclose(
            training_labels(rows), [3 / (3 + discount), 1 / (3 + discount)]
        )

    def test_cutoff_and_equal_weight_of_active_searches(self):
        data = [("a", str(i), int(i == 11)) for i in range(1, 12)]
        data += [("b", "1", 3), ("c", "1", 0)]
        rows = pd.DataFrame(data, columns=KEY + ["target"])
        scores = list(range(11, 0, -1)) + [0, 0]
        self.assertAlmostEqual(ndcg10(rows, scores), 0.5)
        scores[9], scores[10] = scores[10], scores[9]
        self.assertAlmostEqual(ndcg10(rows, scores), (1 / math.log2(11) + 1) / 2)

    def test_text(self):
        self.assertEqual(
            compare_text("", ""), (0, 0, 0, 0, 0, 0, False, 0, 0, 0, 0, 0, 0, False)
        )
        expected = (2, 2, 6, 0.5, 0.5, 1, False, 5, 0.75, 0.75, 1, 1, 2, False)
        self.assertEqual(compare_text("Ёлка 2", "елка 3"), expected)

    def test_features_use_only_candidates_in_the_same_search(self):
        rows = pd.DataFrame(
            {
                "search_id": ["a", "b", "a"],
                "item_id": ["1", "1", "2"],
                "pctr": [0.1, 0.9, 0.3],
                "price": [0, 2, 4],
                "item_age_days": [1, 2, 3],
                "category": [2, 3, 2],
                "location_id": [7, 7, 8],
                "query": ["стол", None, "стол"],
                "title": [None, "диван", "Стол"],
            },
            index=[3, 8, 11],
        )
        rows[HISTORY] = np.nan
        x = make_features(rows)
        self.assertEqual(x["pctr_rank"].tolist(), [2, 1, 1])
        self.assertEqual(x["location_share"].tolist(), [0.5, 1, 0.5])
        self.assertEqual(x["coverage"].tolist(), [0, 0, 1])
        self.assertTrue(np.isfinite(x["relative_price"]).all())
        pd.testing.assert_frame_equal(x, make_features(rows.assign(target=[3, 0, 1])))

    def test_matching_template(self):
        template = pd.DataFrame(
            [("a", "01", 0), ("a", "02", 0)], columns=KEY + ["score"]
        )
        predictions = template.iloc[::-1].assign(score=[0.1, 0.9])
        self.assertEqual(
            fill_template(template, predictions)["score"].tolist(), [0.9, 0.1]
        )
        for bad in [
            predictions.iloc[:1],
            predictions.assign(item_id=["01", "03"]),
            predictions.assign(item_id="01"),
            predictions.assign(score=np.inf),
        ]:
            with self.assertRaises(ValueError):
                fill_template(template, bad)
