import unittest
from paper_ai_detector.reproduce_tifs_benchmark import load, parity


class TestFrozenBenchmark(unittest.TestCase):
    def test_anonymized_matrix_and_all_masks(self):
        docs, ref = load()
        self.assertEqual(len(docs), 7120)
        self.assertEqual(len(ref), 5320)
        self.assertEqual(parity(docs, ref), {'9': 0, '10': 0})
