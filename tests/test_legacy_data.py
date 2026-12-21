import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


# Loaded by the CLI and by spawned pool workers. Allow dependencies to load
# their own requirements, but restrict direct imports by the code under test.
IMPORT_GUARD = """
import builtins
import sys

sys.modules["sklearn"] = sys.modules["scipy"] = None
allowed = sys.stdlib_module_names | {
    "evaluate_holocadence_segment_localization", "numpy", "torch", "fitz", "pymupdf", "docx", "lxml", "paper_ai_detector", "artifacts",
}
original_import = builtins.__import__

def restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
    caller = (globals or {}).get("__name__", "").split(".")[0]
    if caller in {"__main__", "__mp_main__", "paper_ai_detector", "artifacts",
                  "evaluate_holocadence_segment_localization"}:
        if not level and name.split(".")[0] not in allowed:
            raise ModuleNotFoundError(name)
    return original_import(name, globals, locals, fromlist, level)

builtins.__import__ = restricted_import
"""


class LegacyDataTest(unittest.TestCase):
    def test_manifest_and_diagnostics(self):
        original = Path(__file__).resolve().parents[1] / "benchmarks/holocadence_qwen4_segloc_2520"
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            script = Path(shutil.copy(next(original.glob("evaluate_*.py")), base))
            data = base / "external"
            data.mkdir()
            manifest = original / "SOURCE_DATA_SHA256.txt"
            names = [line.split("  data/")[1] for line in manifest.read_text().splitlines()]
            self.assertEqual(len(names), 4)
            shutil.copy(manifest, base)

            def check(code, *args):
                proc = subprocess.run([sys.executable, "-B", str(script), *args], capture_output=True, text=True)
                self.assertEqual(proc.returncode, code, proc.stderr)
                return json.loads(proc.stderr if code else proc.stdout)

            missing = check(2)
            self.assertEqual(missing["missing"], names)
            self.assertIn("--data-dir", missing["action"])
            rows = []
            for name in names:
                (data / name).write_bytes(name.encode())
                rows.append(hashlib.sha256(name.encode()).hexdigest() + "  data/" + name)
            (base / manifest.name).write_text(chr(10).join(rows), encoding="utf8")
            flags = ["--data-dir", str(data), "--check-manifest"]
            self.assertEqual(check(0, *flags)["verified"], names)
            (data / names[0]).write_bytes(b"changed")
            self.assertEqual(check(2, *flags)["mismatched"], names[:1])
            # Replace only the temporary inputs and their manifest.
            manuscripts, rewrites = [], []
            for i in range(2):
                paragraphs = []
                for j in range(1, 9):
                    human = (f"We sampled plot {j} on the eastern slope of site {i}. "
                             "Rain fell overnight and the soil remained wet until midday. "
                             "Two observers recorded the temperature at hourly intervals.")
                    rewrite = (f"The team examined plot {j} at field station {i}. "
                               "Overnight rainfall kept the ground moist throughout the morning. "
                               "Both observers measured temperature once per hour.")
                    paragraphs.append(dict(para_idx=j, human_text=human))
                    rewrites.append(dict(doc_id=str(i), para_idx=j, rewritten_text=rewrite))
                manuscripts.append(dict(doc_id=str(i), discipline="BioMed", year=2018,
                                        declared_genre="Empirical_Research", source_corpus="fixture",
                                        rewrite_prompt_style="synthetic", paragraphs=paragraphs))
            (data / "pre_llm_210_base_manuscripts.json").write_text(
                json.dumps(dict(manuscripts=manuscripts)), encoding="utf8")
            (data / "qwen4_rewritten_paragraphs_1680.jsonl").write_text(
                "\n".join(map(json.dumps, rewrites)), encoding="utf8")
            (base / manifest.name).write_text("".join(
                hashlib.sha256((data / name).read_bytes()).hexdigest() + "  data/" + name + "\n"
                for name in names), encoding="utf8")

            (base / "sitecustomize.py").write_text(IMPORT_GUARD, encoding="utf8")
            env = dict(os.environ, PYTHONPATH=str(base), PYTHONNOUSERSITE="1",
                       PYTHONDONTWRITEBYTECODE="1", PAPER_AI_DETECTOR_ROOT=str(original.parents[1]))

            def run(*args):
                proc = subprocess.run([sys.executable, "-B", *args], cwd=base, env=env,
                                      capture_output=True, text=True, timeout=180)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertNotIn("ModuleNotFoundError", proc.stderr)
                return proc.stdout

            scores = run("-c", f"""
import sys, json
from {script.stem} import safe_auroc
assert sys.modules['sklearn'] is None and sys.modules['scipy'] is None
print(json.dumps([safe_auroc([0, 0, 1, 1], s) for s in (
    [0.1, 0.4, 0.4, 0.9], [0.5] * 4, [0.1, 0.2, 0.8, 0.9],
    [2**60, 2**60 + 1, 2**60 + 1, 2**60 + 2], [3, 2, 1, 0])]))
""")
            self.assertEqual(json.loads(scores), [0.875, 0.5, 1.0, 0.875, 0.0])
            run(str(script), "--data-dir", str(data), "--min-papers", "2", "--workers", "1")
            tables = base / "tables"
            receipt = json.loads((tables / "HOLOCADENCE_SEGMENT_BENCH_RECEIPT.json").read_text())
            self.assertEqual(receipt["status"], "COMPLETE")
            self.assertEqual(receipt["n_evaluated_full_manuscripts"], 24)
            with (tables / "table1_12regime_length_ratio_localization_summary.csv").open(
                    encoding="utf-8-sig", newline="") as stream:
                regimes = list(csv.DictReader(stream))
            self.assertEqual(len(regimes), 12)
            self.assertEqual(len({r["regime"] for r in regimes}), 12)
            for row in regimes:
                self.assertEqual(row["n_manuscripts"], "2")
                if row["regime"] != "R00_PureHuman_0pct":
                    self.assertTrue(0 <= float(row["v30_doc_auroc_vs_prellm"]) <= 1)
