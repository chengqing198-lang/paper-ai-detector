"""Frozen predictor, localization and interface regressions."""
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

from paper_ai_detector import APDSHSMMDecoder
from paper_ai_detector.ap_ds_hsmm import decode_dualstream_document, decode_dualstream_features
from paper_ai_detector.mcp_server import respond

ROOT = Path(__file__).resolve().parents[1]
RAID = ROOT / "examples/sample_ap_ds_hsmm_raid4682.json"
HUMAN = ROOT / "examples/sample_ap_ds_hsmm_human_null.json"
MASK = [0, 0, 0, 1, 1, 1, 1, 0, 0, 1]


class DualStreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.decoder = APDSHSMMDecoder()
        cls.x = json.loads(RAID.read_text(encoding="utf-8"))["span_features"]

    def test_json_tree_parity(self):
        # Reference decision_function from the fitted 135-tree classifier.
        target = [-1.9717120238234767, -2.3710744165480317, -2.5058522740328657,
                  2.911326009628474, 4.872022825256141, 5.542211952442484,
                  5.9119331105924875, -2.922333009649309, -1.7757258634611188,
                  6.1439150299056715]
        scores = self.decoder.fusion.transform(np.asarray(self.x))
        np.testing.assert_allclose(scores[:, 1], target, atol=1e-12, rtol=0)

    def test_raid(self):
        v = decode_dualstream_document(RAID)
        self.assertAlmostEqual(v["T"], 12.342067599640279, delta=1e-9)
        self.assertEqual(v["path"], MASK)
        self.assertEqual(v["mask"], MASK)
        self.assertEqual(v["transitions"], [3, 7, 9])

    def test_human_null(self):
        v = decode_dualstream_document(HUMAN)
        self.assertAlmostEqual(v["T"], 0.22947940469076983, delta=1e-9)
        self.assertLessEqual(v["T"], v["q"])
        self.assertFalse(v["alarm"])
        self.assertEqual(v["mask"], [0]*9)
        self.assertEqual(v["transitions"], [])

    def test_coordinate_viterbi(self):
        v = self.decoder.decode(self.x*2)
        self.assertEqual(v["search"], "coordinate-viterbi")
        self.assertEqual(v["mask"], MASK*2)
        self.assertAlmostEqual(v["T"], 12.559825494746871, delta=1e-9)

    def test_thresholds(self):
        a, b = [decode_dualstream_features(self.x[4:5], k) for k in ("conformal", "ltt")]
        self.assertEqual((a["q"], b["q"]), (5.059104129560827, 5.465175442182857))
        self.assertEqual(a["T"], b["T"])
        self.assertEqual(a["path"], b["path"])
        self.assertEqual((a["mask"], b["mask"]), ([1], [0]))

    def test_mcp(self):
        for args in (dict(span_features=self.x), dict(file_path=str(RAID))):
            msg = respond(dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(
                name="localize_hybrid_ap_ds_hsmm", arguments=dict(calibration="ltt", **args))))
            result = msg["result"]
            self.assertFalse(result["isError"], result)
            data = json.loads(result["content"][0]["text"])
            self.assertEqual(data["mask"], MASK)
            self.assertEqual(data["model"], "AP-DS-LTT")

    def test_matrix_only_cli(self):
        code = ("import sys,runpy; sys.modules['sklearn']=sys.modules['torch']=None; "
                "runpy.run_module('paper_ai_detector.ap_ds_hsmm', run_name='__main__')")
        p = subprocess.run([sys.executable, "-B", "-c", code, "--input", str(RAID)],
                           cwd=ROOT, check=True, capture_output=True)
        self.assertEqual(json.loads(p.stdout)["mask"], MASK)

    def test_validation(self):
        for x in ([], [[1]], [[float("nan")]*11], [["1"]*11]):
            with self.assertRaises(ValueError):
                self.decoder.decode(x)
        with self.assertRaises(ValueError):
            decode_dualstream_document(text="a", span_features=self.x)
        with self.assertRaises(ValueError):
            self.decoder.decode(self.x, "other")

    def test_local_cache_error(self):
        from paper_ai_detector import _qwen
        with patch.dict(sys.modules, {"transformers": None}):
            with self.assertRaisesRegex(RuntimeError, "cached locally"):
                _qwen._load.__wrapped__()


if __name__ == "__main__":
    unittest.main()
