"""Unit tests for entity resolution metrics, text normalization, features, and TSV sanitizer."""
import os
import sys
import tempfile
import unittest
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from metrics import entity_f05, macro_f05
from pipeline_v4 import extract_features
from sanitize_submission import sanitize_tsv
from text_utils import clean_canonical_name, extract_postal, script_group


class TestPipelineUtils(unittest.TestCase):
    def test_entity_f05_singleton_and_exact(self):
        self.assertEqual(entity_f05([], []), 1.0)
        self.assertEqual(entity_f05([], ["S2-1"]), 0.0)
        self.assertEqual(entity_f05(["S2-1"], []), 0.0)
        self.assertEqual(entity_f05(["S2-1", "S2-2"], ["S2-1", "S2-2"]), 1.0)

    def test_entity_f05_precision_bias(self):
        score_high_prec = entity_f05(["a", "b", "c"], ["a", "b"])
        score_high_rec = entity_f05(["d", "e"], ["d", "e", "f"])
        self.assertAlmostEqual(score_high_prec, 10 / 11, places=6)
        self.assertAlmostEqual(score_high_rec, 5 / 7, places=6)
        self.assertGreater(score_high_prec, score_high_rec)
        macro = macro_f05(
            {"e1": ["a", "b", "c"], "e2": ["d", "e"]},
            {"e1": ["a", "b"], "e2": ["d", "e", "f"]},
        )
        self.assertAlmostEqual(macro, 0.5 * (score_high_prec + score_high_rec), places=6)

    def test_text_normalization_and_script_routing(self):
        self.assertEqual(script_group("Test Café LLC"), "latin")
        self.assertEqual(script_group("ब्लैक इन्वेस्टमेंट्स प्राइवेट लिमिटेड"), "devanagari")
        self.assertEqual(script_group("ഹോട്ടൽ ഐടി പ്രൈവറ്റ് ലിമിറ്റഡ്"), "malayalam")
        self.assertEqual(clean_canonical_name("Main Stréet Café Pvt. Ltd."), "main street cafe")
        self.assertEqual(extract_postal("12 MG Road Bengaluru 560001"), "560001")

    def test_extract_features_22_columns(self):
        df = pd.DataFrame([{
            "bp": 1,
            "num_keys": 2,
            "ba": 3,
            "rn": 1,
            "cand_cnt": 4,
            "s1_nm": "acme widgets",
            "s23_nm": "acme widgets",
            "s1_raw_nm": "acme widgets llc",
            "s23_raw_nm": "acme widgets inc",
            "s1_sn": "acme widgets",
            "s23_sn": "acme widgets",
            "s1_f2": "acme widgets",
            "s23_f2": "acme widgets",
            "s1_ad": "100 main st austin tx",
            "s23_ad": "100 main street austin",
            "cid": "S2-12345",
        }])
        feats = extract_features(df)
        self.assertEqual(feats.shape, (1, 22))
        self.assertEqual(feats["exact_nm"].iloc[0], 1.0)
        self.assertEqual(feats["exact_raw"].iloc[0], 0.0)
        self.assertEqual(feats["is_source2"].iloc[0], 1.0)
        self.assertEqual(feats["is_source3"].iloc[0], 0.0)
        self.assertEqual(feats["jaccard_nm"].iloc[0], 1.0)

    def test_sanitize_tsv_strips_double_quotes(self):
        with tempfile.NamedTemporaryFile("w+", delete=False, suffix=".tsv", encoding="utf-8") as tf:
            tf.write("source1_entity_id\tmatched_entity_ids\n")
            tf.write('S1-1\t""\n')
            tf.write("S1-2\tS2-99\n")
            path = tf.name
        try:
            changed = sanitize_tsv(path)
            self.assertEqual(changed, 1)
            with open(path, "r", encoding="utf-8") as f:
                lines = f.read().splitlines()
            self.assertEqual(lines[1], "S1-1\t")
            self.assertEqual(lines[2], "S1-2\tS2-99")
        finally:
            os.remove(path)


if __name__ == "__main__":
    unittest.main()
