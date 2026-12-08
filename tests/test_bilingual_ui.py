"""Regression tests for bilingual (English / Chinese) Web UI, HTML report, and CLI flags."""
from http.server import HTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper_ai_detector.engine import scan
from paper_ai_detector.html_report import report_html
from paper_ai_detector.ingest import from_text
from paper_ai_detector.web_app import Handler

SAMPLE_EN = (
    "Abstract\n\n"
    "Field observations across four alpine watersheds quantified seasonal snowmelt timing from 2016 through 2022. "
    "Each catchment gauge recorded hourly discharge at 0.01 m3/s resolution alongside air temperature profiles. "
    "Earlier peak runoff shifted by 6.4 days per decade at south-facing slopes compared with shaded north aspects. "
    "These measurements constrain catchment water-balance errors without introducing empirical tuning parameters.\n\n"
    "Introduction\n\n"
    "High-elevation snowpacks regulate downstream irrigation supply throughout arid summer months. "
    "However, sparse gauge networks limit direct evaluation of radiation-driven melt heterogeneity. "
    "Here we combine four instrumented headwater basins with paired energy-balance sensors. "
    "Our records isolate slope-aspect controls from interannual precipitation variability."
)


class BilingualUiAndReportTests(unittest.TestCase):
    def test_report_html_defaults_to_en_and_supports_bilingual_toggle(self):
        res = scan(from_text(SAMPLE_EN, "Alpine Hydrology"), engine_mode="v30", window_mode="paragraph_adaptive", lexical_addon=True)
        html_default = report_html(res)
        html_zh = report_html(res, lang="zh")

        self.assertIn('<html lang="en" data-lang="en">', html_default)
        self.assertIn('<html lang="zh" data-lang="zh">', html_zh)
        for html in (html_default, html_zh):
            self.assertIn('data-set-lang="en"', html)
            self.assertIn('data-set-lang="zh"', html)
            self.assertIn("Mounted Lexical Bag-of-Words Audit", html)
            self.assertIn("已挂载表层词袋审查", html)
            self.assertIn("Haar wavelet hybrid localizer", html)
            self.assertIn("Haar 小波混合拼接定位", html)

    def test_web_ui_and_api_bilingual_endpoints(self):
        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for path in ("/", "/?lang=en", "/?lang=zh"):
                with urlopen(f"http://127.0.0.1:{port}{path}", timeout=5) as resp:
                    self.assertEqual(resp.status, 200)
                    body = resp.read().decode("utf-8")
                    self.assertIn("Scan a scientific manuscript", body)
                    self.assertIn("扫描科研论文手稿", body)
                    self.assertIn("paragraph_adaptive", body)
                    self.assertIn("navigator.language", body)
                    self.assertIn('data-set-lang="en"', body)
                    self.assertIn('data-set-lang="zh"', body)

            # Default API response (no lang specified) defaults to English
            req_default = Request(
                f"http://127.0.0.1:{port}/api/scan",
                data=json.dumps({"text": SAMPLE_EN, "engine_mode": "v30", "window_mode": "paragraph_adaptive"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(req_default, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                self.assertIn('<html lang="en" data-lang="en">', data["html"])

            # Explicit lang="zh" or lang="en"
            for lang in ("zh", "en"):
                payload = json.dumps({"text": SAMPLE_EN, "engine_mode": "v30", "lexical_addon": True, "lang": lang}).encode("utf-8")
                req = Request(f"http://127.0.0.1:{port}/api/scan", data=payload, headers={"Content-Type": "application/json"})
                with urlopen(req, timeout=15) as resp:
                    self.assertEqual(resp.status, 200)
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertIn(f'<html lang="{lang}" data-lang="{lang}">', data["html"])
        finally:
            server.shutdown()
            server.server_close()

    def test_cli_lang_flag_default_en_and_explicit_zh(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            src = Path(tmpdir) / "sample.txt"
            out_default = Path(tmpdir) / "report_default.html"
            out_zh = Path(tmpdir) / "report_zh.html"
            src.write_text(SAMPLE_EN, encoding="utf-8")
            subprocess.run(
                [sys.executable, "-B", "-m", "paper_ai_detector", "scan", str(src), "--html-out", str(out_default)],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            subprocess.run(
                [sys.executable, "-B", "-m", "paper_ai_detector", "scan", str(src), "--html-out", str(out_zh), "--lang", "zh"],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn('<html lang="en" data-lang="en">', out_default.read_text(encoding="utf-8"))
            self.assertIn('<html lang="zh" data-lang="zh">', out_zh.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
