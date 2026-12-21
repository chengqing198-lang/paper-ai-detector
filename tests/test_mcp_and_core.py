"""Portable end-to-end tests for HoloCadence-1D v3.0, ProseShield v2.3/v2.2, mountable lexical add-on, CLI, Web API, and stdio MCP server."""

from http.server import HTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from paper_ai_detector import __version__, homoglyph_guard
from paper_ai_detector.cli import main as cli_main
from paper_ai_detector.engine import scan
from paper_ai_detector.holocadence_v30 import V30_CHANNELS
from paper_ai_detector.ingest import Manuscript, Section, from_text, read_document
from paper_ai_detector.web_app import Handler

SCRIPT = ROOT / "paper_ai_detector" / "mcp_server.py"
PARITY = ROOT / "examples" / "sample_parity.txt"

SHORT = (
    "The first sensor recorded a brief pulse. Samples contained seven stable isotopes. "
    "The team measured dissolved oxygen at six sites."
)

CADENCE = (
    "The comprehensive analytical framework provides a systematic approach to evaluating the "
    "underlying factors that influence the observed outcomes across multiple operational contexts. "
    "The resulting methodological perspective facilitates a detailed examination of the relevant "
    "considerations that contribute to the development of effective strategies and practical applications. "
) * 15

REVISED = (
    "Six wells recovered. Chloride fell from 18 to 9 milligrams per liter. "
    "Pumping stopped on Tuesday, and the upstream control well held at 7 milligrams per liter through October. "
    "Field crews repeated every gauge reading at dawn. "
) * 8

HUMAN_SEC_1 = (
    "Sixteen headwater gauges failed during the January freeze. Ice lenses cracked two pressure transducers, "
    "so technicians recalibrated the remaining fourteen loggers against manual staff-plate readings collected at dawn "
    "across three granitic catchments ranging from 420 to 1,180 meters in elevation. "
    "Baseflow recession slowed immediately after snowmelt. Discharge dropped from 4.8 to 1.1 cubic meters per second over nine dry days. "
) * 4

HUMAN_SEC_2 = (
    "We digested dried leaf litter in nitric acid at 185 degrees Celsius for forty minutes. "
    "Blank vessels yielded less than 0.02 micrograms per liter of dissolved cadmium. "
    "Triplicate standards bracketed every twelfth run on the quadrupole spectrometer, and drift remained below 1.4 percent "
    "across all seven analytical batches collected between May and September. "
    "Core samples came from twelve riparian plots. Gravel fractions exceeded sixty percent in the upper terrace. "
) * 4

HUMAN_SEC_3 = (
    "Nitrate export peaked three hours after storm onset. Peak concentrations reached 6.4 milligrams per liter in the tiled sub-basin, "
    "whereas the forested reference creek stayed below 0.9 milligrams per liter throughout the forty-hour hydrograph. "
    "Paired piezometers confirmed shallow lateral flushing. Soil water above the clay pan freshened within two days, "
    "but deeper bedrock fractures retained chloride above 22 milligrams per liter until November. "
) * 4

HUMAN_SEC_4 = (
    "Tile drains short-circuit riparian uptake during autumn storms. Removing broken risers in two pilot ditches cut peak nitrate loads by thirty-eight percent "
    "without raising water tables in adjacent winter wheat fields during wet spring months. "
    "Longer tracer tests remain necessary. Bedrock residence times likely exceed four years in the fractured slate unit. "
) * 4

ZERO_BUZZ_STEALTH_SEC = (
    "The integrated observational architecture establishes a coherent methodology for characterizing the dominant mechanisms "
    "that govern hydrological variability across heterogeneous watershed environments and seasonal regimes. "
    "The resulting empirical evaluation demonstrates a consistent relationship between structural landscape attributes "
    "and functional transport dynamics across multiple spatial scales of operational management. "
    "The systematic comparison of regional monitoring networks indicates that coordinated parameter estimation "
    "improves predictive reliability across diverse environmental settings and long-term planning horizons. "
) * 7


def _wire(msg):
    return (json.dumps(msg, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


class PortableReleaseV200Tests(unittest.TestCase):
    def test_homoglyph_math_and_attacks(self):
        for clean in (
            "In Equation 4, Xτ denotes the path while Δ¹C and Δ²C measure adjacent-block jumps.",
            "Fluxes span 14.81 million km² at 25 μm resolution with σx = 0.42 and αi = 1.2.",
            "Units such as Mg ha⁻¹ and 10⁻³ m³ s⁻¹ appear alongside β0 and τs.",
        ):
            res = homoglyph_guard.audit(clean)
            self.assertFalse(res["obfuscation_alert"], (clean, res))
            self.assertEqual(res["homoglyph_count"], 0)
        for attack in (
            "Thе mоdel rеsults shоw strоng pеrformance.",
            "This is оf high value in practice.",
            "This methοd improves αnalysis across papers.",
            "We apply this tο evaluate results.",
            "This ｍｏｄｅｌ uses standard data.",
            "This mo\u200bdel hides characters.",
        ):
            res = homoglyph_guard.audit(attack)
            self.assertTrue(res["obfuscation_alert"], (attack, res))

    def test_v22_exact_backward_parity(self):
        res = scan(read_document(PARITY), discipline="CompAI", window_mode="min_reliable", engine_mode="v22")
        self.assertEqual(res["version"], "2.3.1")
        self.assertEqual(res["language"], "en")
        self.assertEqual(res["model"], "ProseShield v2.2")
        self.assertEqual(res["document_level"]["routed_ai_prob"], 0.7989975984226928)
        self.assertEqual(res["document_level"]["generation_scores"]["v22_routed_prob"], 0.7989975984226928)

    def test_v23_and_c1_c3_boilerplate_citation_hygiene_and_nyquist_gate(self):
        clean_body = (
            "# Introduction\n\n"
            "Six wells recovered [1-5]. Chloride fell from 18 to 9 milligrams per liter (Smith et al., 2020; Wang & Li, 2021). "
            "Pump- ing stopped on Tuesday [12, 15], and the charac- teristic upstream control well held at 7 milligrams per liter through October. "
            "Field crews repeated every gauge reading at dawn [18-22].\n\n"
            "# Methods\n\n" + HUMAN_SEC_2 + "\n\n"
            "# Results\n\n" + HUMAN_SEC_3 + "\n\n"
        )
        with_boilerplate = (
            clean_body
            + "# Acknowledgments\n\n"
            "This work was supported by the National Natural Science Research Grant 2020-XYZ and institutional fellowships. "
            "The authors thank the central analytical facility for technical assistance throughout the multi-year project.\n\n"
            "# Data Availability\n\n"
            "All datasets generated and analyzed during the current study are available in the public repository.\n\n"
            "# Declaration of Generative AI\n\n"
            "The authors did not use any generative AI or AI-assisted technologies during manuscript preparation.\n"
        )
        res_clean = scan(from_text(clean_body, "Empirical Study"), discipline="EarthHydro", engine_mode="v23")
        res_boiler = scan(from_text(with_boilerplate, "Empirical Study"), discipline="EarthHydro", engine_mode="v23")
        gen_b = res_boiler["document_level"]["generation_scores"]
        self.assertGreaterEqual(gen_b["boilerplate_sections_stripped"], 3)
        self.assertEqual(gen_b["harmonized_genre"], "Empirical_Research")
        self.assertAlmostEqual(
            res_clean["document_level"]["routed_ai_prob"],
            res_boiler["document_level"]["routed_ai_prob"],
            places=6,
        )
        self.assertEqual(res_boiler["document_level"]["risk_tier"], "HUMAN_CONSISTENT")
        self.assertTrue(gen_b["nyquist_fingerprint_eligible"])
        z_auth = res_boiler["document_level"]["syntactic_fingerprint_z_author"]
        self.assertIsInstance(z_auth, list)
        self.assertEqual(len(z_auth), 24)

        # Short (<24 sentence) text must gate off syntactic_fingerprint_z_author
        short_10 = from_text(("Six wells recovered. Chloride fell by half. " * 6).strip(), "Short Note")
        res_s10 = scan(short_10, engine_mode="v30")
        self.assertFalse(res_s10["document_level"]["generation_scores"]["nyquist_fingerprint_eligible"])
        self.assertIsNone(res_s10["document_level"]["syntactic_fingerprint_z_author"])

    def test_v30_holocadence_hybrid_and_native_15ch_ig(self):
        ms_human = Manuscript(
            "Pure_Human_4Sec",
            [
                Section("Introduction", [HUMAN_SEC_1]),
                Section("Methods", [HUMAN_SEC_2]),
                Section("Results", [HUMAN_SEC_3]),
                Section("Discussion", [HUMAN_SEC_4]),
            ],
        )
        ms_hybrid = Manuscript(
            "ZeroBuzz_Hybrid_4Sec",
            [
                Section("Introduction", [HUMAN_SEC_1]),
                Section("Methods", [HUMAN_SEC_2]),
                Section("Results", [ZERO_BUZZ_STEALTH_SEC]),
                Section("Discussion", [HUMAN_SEC_4]),
            ],
        )
        for mode in ("v30", "v30_fusion"):
            res_h = scan(ms_human, discipline="EarthHydro", engine_mode=mode)
            res_y = scan(ms_hybrid, discipline="EarthHydro", engine_mode=mode)
            doc_h, doc_y = res_h["document_level"], res_y["document_level"]

            self.assertFalse(doc_h["hybrid_splice_alert"])
            self.assertTrue(doc_y["hybrid_splice_alert"])
            self.assertGreater(
                doc_y["generation_scores"]["v30_hybrid_splice_prob"],
                doc_h["generation_scores"]["v30_hybrid_splice_prob"] + 0.35,
            )
            self.assertGreater(doc_y["routed_ai_prob"], doc_h["routed_ai_prob"] + 0.40)

            # Verify window-level v30_window_prob flags the spliced Results section
            wins_y = res_y["segment_localization"]["windows"]
            self.assertTrue(all(w["v30_window_prob"] is not None for w in wins_y))
            sec_scores = {s["section"]: s["routed_ai_prob"] for s in res_y["segment_localization"]["section_scores"]}
            self.assertGreater(sec_scores["Results"], 0.85)
            self.assertLess(sec_scores["Methods"], 0.45)

            # Verify native 15-channel content-lexicon-blind IG & Haar switch point
            ig_top5 = res_y["segment_localization"]["integrated_gradients_top5"]
            self.assertEqual(len(ig_top5), 5)
            for item in ig_top5:
                self.assertIn(item["dominant_channel"], V30_CHANNELS)
                self.assertEqual(len(item["attribution"]), 15)
            self.assertIn("haar", res_y["segment_localization"]["switch_points"])

    def test_mountable_lexical_addon_and_exact_lexicon_blind_invariance(self):
        # Replace open-class words with RLHF buzzwords of identical length & morphological suffix class:
        # study(5) -> delve(5), field(5) -> realm(5), membrane(8) -> tapestry(8), checked(7,-ed) -> nuanced(7,-ed)
        base_txt = (
            "Six crews checked the membrane in every field. Our study tracked chloride across nine dry weeks. "
            "Pumping stopped on Tuesday, and the upstream control gauge held steady at seven milligrams per liter through October. "
        ) * 4
        buzz_txt = (
            base_txt.replace("study", "delve")
            .replace("field", "realm")
            .replace("membrane", "tapestry")
            .replace("checked", "nuanced")
        )

        res_base = scan(from_text(base_txt), engine_mode="v30", lexical_addon=False)
        res_buzz_unmounted = scan(from_text(buzz_txt), engine_mode="v30", lexical_addon=False)
        self.assertFalse(res_base["document_level"]["lexical_addon"]["mounted"])
        self.assertFalse(res_buzz_unmounted["document_level"]["lexical_addon"]["mounted"])
        # Exact 0.0 content-lexicon invariance in HoloCadence-1D v3.0!
        self.assertEqual(
            res_base["document_level"]["routed_ai_prob"],
            res_buzz_unmounted["document_level"]["routed_ai_prob"],
        )

        # Mount built-in + custom lexical add-on
        with tempfile.TemporaryDirectory() as tmpdir:
            custom_p = Path(tmpdir) / "custom_bag.txt"
            custom_p.write_text("# Domain custom watchlist\nmilligrams per liter\nupstream control\n", encoding="utf-8")
            res_mounted = scan(
                from_text(buzz_txt),
                engine_mode="v30",
                lexical_addon=True,
                custom_lexicon_path=str(custom_p),
            )
            lex = res_mounted["document_level"]["lexical_addon"]
            self.assertTrue(lex["mounted"])
            self.assertGreaterEqual(lex["rlhf_buzz_count"], 16)
            self.assertIn("delve", lex["rlhf_matched_terms"])
            self.assertIn("tapestry", lex["rlhf_matched_terms"])
            self.assertTrue(lex["custom_lexicon_loaded"])
            self.assertGreaterEqual(lex["custom_hits_count"], 8)
            self.assertIn(
                lex["diagnostic_quadrant"],
                {
                    "OVERT_UNSCRUBBED_AI_PATTERN",
                    "STEALTH_LEXICON_SCRUBBED_AI_PATTERN",
                    "FORMULAIC_PHRASEBANK_HUMAN_PATTERN",
                    "HUMAN_CONSISTENT_BOTH",
                },
            )

            # Test CLI --lexical-addon and --custom-lexicon
            in_txt = Path(tmpdir) / "draft.txt"
            out_json = Path(tmpdir) / "scan_out.json"
            out_html = Path(tmpdir) / "scan_out.html"
            in_txt.write_text(buzz_txt, encoding="utf-8")
            rc = cli_main([
                "scan",
                str(in_txt),
                "--engine",
                "v30",
                "--lexical-addon",
                "--custom-lexicon",
                str(custom_p),
                "--json-out",
                str(out_json),
                "--html-out",
                str(out_html),
            ])
            self.assertEqual(rc, 0)
            cli_payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(cli_payload["document_level"]["lexical_addon"]["mounted"])
            self.assertIn("Mounted Lexical Bag-of-Words Audit", out_html.read_text(encoding="utf-8"))

    def test_mcp_stdio_all_four_tools(self):
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
        started = time.perf_counter()
        proc = subprocess.Popen(
            [sys.executable, "-B", "-u", str(SCRIPT)],
            cwd=str(ROOT),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            def send(obj):
                proc.stdin.write(_wire(obj))
                proc.stdin.flush()

            def recv():
                line = proc.stdout.readline()
                if not line:
                    self.fail(proc.stderr.read().decode("utf-8", "replace"))
                return json.loads(line.decode("utf-8"))

            send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
            init = recv()
            self.assertEqual(init["result"]["serverInfo"]["name"], "paper_ai_detector")
            self.assertEqual(init["result"]["serverInfo"]["version"], __version__)
            send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            send({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
            listing = recv()
            self.assertLess(time.perf_counter() - started, 3.0)
            names = {t["name"] for t in listing["result"]["tools"]}
            self.assertEqual(
                names,
                {
                    "scan_paper_ai_risk",
                    "localize_high_ai_segments",
                    "compare_revision_ai_risk",
                    "batch_scan_papers",
                    "localize_hybrid_ap_ds_hsmm",
                },
            )

            # 1) Legacy v22 parity via MCP
            send({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "scan_paper_ai_risk",
                    "arguments": {
                        "file_path": str(PARITY),
                        "discipline": "CompAI",
                        "window_mode": "min_reliable",
                        "engine_mode": "v22",
                    },
                },
            })
            scan_v22 = json.loads(recv()["result"]["content"][0]["text"])
            self.assertEqual(scan_v22["document_level"]["routed_ai_prob"], 0.7989975984226928)

            # 2) Default flagship v30 + mounted lexical_addon via MCP
            send({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "scan_paper_ai_risk",
                    "arguments": {
                        "text": CADENCE + " Moreover, this pivotal tapestry delves into nuanced realms.",
                        "lexical_addon": True,
                    },
                },
            })
            scan_v30 = json.loads(recv()["result"]["content"][0]["text"])
            self.assertEqual(scan_v30["engine_mode"], "v30")
            self.assertIn("v30_holocadence_prob", scan_v30["generation_scores"])
            self.assertTrue(scan_v30["lexical_addon"]["mounted"])
            self.assertGreaterEqual(scan_v30["lexical_addon"]["rlhf_buzz_count"], 4)

            # 3) localize_high_ai_segments in v30_fusion mode
            send({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "localize_high_ai_segments",
                    "arguments": {"text": CADENCE, "window_mode": "fine", "engine_mode": "v30_fusion"},
                },
            })
            loc_res = json.loads(recv()["result"]["content"][0]["text"])
            self.assertEqual(loc_res["window_config"]["window_sents"], 10)
            self.assertIn("v30_holocadence_prob", loc_res["generation_scores"])

            # 4) compare_revision_ai_risk
            send({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "compare_revision_ai_risk",
                    "arguments": {"before_text": CADENCE, "after_text": REVISED, "window_mode": "fine"},
                },
            })
            cmp_res = json.loads(recv()["result"]["content"][0]["text"])
            self.assertEqual(cmp_res["verdict"], "IMPROVED")

            # 5) batch_scan_papers
            send({
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "batch_scan_papers",
                    "arguments": {"input_dir": str(ROOT / "examples")},
                },
            })
            batch_res = json.loads(recv()["result"]["content"][0]["text"])
            self.assertGreaterEqual(batch_res["n_files_scanned"], 1)
            self.assertEqual(batch_res["n_errors"], 0)

            # 6) Short (<4 sentences) floor guard
            send({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "scan_paper_ai_risk", "arguments": {"text": SHORT}},
            })
            short_res = json.loads(recv()["result"]["content"][0]["text"])
            self.assertEqual(short_res["document_level"]["status"], "INSUFFICIENT_LENGTH")

            proc.stdin.close()
            self.assertEqual(proc.wait(timeout=5), 0)
        finally:
            if proc.poll() is None:
                proc.kill()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None and not stream.closed:
                    stream.close()

    def test_web_api_loopback(self):
        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["version"], "2.3.1")
                self.assertEqual(health["default_engine"], "v30")

            body = json.dumps({
                "text": REVISED,
                "engine_mode": "v30",
                "genre": "auto",
                "window_mode": "paragraph_adaptive",
                "lexical_addon": True,
                "filename": "unused.txt",
                "file_base64": "",
            }).encode("utf-8")
            req = Request(f"http://127.0.0.1:{port}/api/scan", data=body, headers={"Content-Type": "application/json"})
            with urlopen(req, timeout=15) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["result"]["document_level"]["status"], "OK")
                self.assertTrue(data["result"]["document_level"]["lexical_addon"]["mounted"])
                self.assertEqual(data["result"]["segment_localization"]["window_mode"], "paragraph_adaptive")
                self.assertIn("<svg", data["html"])
        finally:
            server.shutdown()
            server.server_close()

    def test_v210_reflect_padding_paragraph_adaptive_and_multipeak_nms(self):
        from paper_ai_detector.holocadence_v30 import _reflect_horizon_indices

        for k_len in (2, 4, 5, 6, 7, 11):
            idxs = _reflect_horizon_indices(k_len, 48)
            self.assertEqual(len(idxs), 48)
            self.assertTrue(all(0 <= ix < k_len for ix in idxs))
            # Zero cyclic wrap-around boundary jump: adjacent indices differ by at most 1
            self.assertTrue(all(abs(idxs[t + 1] - idxs[t]) <= 1 for t in range(47)))

        # Construct a dispersed 2-island hybrid manuscript:
        # Para 1 (Human, 5 sents) -> Para 2 (Stealth LLM Island 1, 6 sents) ->
        # Para 3 (Human, 5 sents) -> Para 4 (Stealth LLM Island 2, 6 sents) -> Para 5 (Human, 5 sents)
        h_p1 = (
            "Sixteen headwater gauges failed during the January freeze. "
            "Technicians recalibrated fourteen loggers against manual staff-plate readings at dawn. "
            "Baseflow recession slowed immediately after snowmelt. "
            "Discharge dropped from 4.8 to 1.1 cubic meters per second over nine dry days. "
            "Gravel fractions exceeded sixty percent in the upper terrace."
        )
        ai_p2 = (
            "The integrated observational architecture establishes a coherent methodology for characterizing the dominant mechanisms "
            "that govern hydrological variability across heterogeneous watershed environments and seasonal regimes. "
            "The resulting empirical evaluation demonstrates a consistent relationship between structural landscape attributes "
            "and functional transport dynamics across multiple spatial scales of operational management. "
            "The systematic comparison of regional monitoring networks indicates that coordinated parameter estimation "
            "improves predictive reliability across diverse environmental settings and long-term planning horizons. "
            "The analytical synthesis confirms that standardized calibration protocols enhance cross-regional comparability "
            "throughout multi-scale hydrological assessment frameworks and institutional monitoring programs. "
            "The comprehensive evaluation of catchment response trajectories illustrates the operational value of harmonized "
            "parameterization strategies across contrasting physiographic provinces and climatic gradients. "
            "The methodological framework provides a robust basis for reconciling local measurement heterogeneity "
            "with regional forecasting objectives across complex environmental management systems."
        )
        h_p3 = (
            "We digested dried leaf litter in nitric acid at 185 degrees Celsius for forty minutes. "
            "Blank vessels yielded less than 0.02 micrograms per liter of dissolved cadmium. "
            "Triplicate standards bracketed every twelfth run on the quadrupole spectrometer. "
            "Core samples came from twelve riparian plots along the slate ridge. "
            "Soil water above the clay pan freshened within two days after storm onset."
        )
        ai_p4 = ai_p2
        h_p5 = (
            "Tile drains short-circuit riparian uptake during autumn storms. "
            "Removing broken risers in two pilot ditches cut peak nitrate loads by thirty-eight percent. "
            "Water tables in adjacent winter wheat fields stayed below root depth during wet spring months. "
            "Longer tracer tests remain necessary in the fractured slate unit. "
            "Bedrock residence times likely exceed four years based on tritium decay."
        )
        ms_disp = Manuscript(
            "Dispersed_Two_Island_Hybrid",
            [Section("Results", [h_p1, ai_p2, h_p3, ai_p4, h_p5])],
        )
        res_min = scan(ms_disp, discipline="EarthHydro", window_mode="min_reliable", engine_mode="v30")
        res_para = scan(ms_disp, discipline="EarthHydro", window_mode="paragraph_adaptive", engine_mode="v30")
        res_sec = scan(ms_disp, discipline="EarthHydro", window_mode="section", engine_mode="v30")

        # Document-level conformal verdict & probability must be 100% invariant to localization window_mode
        self.assertEqual(res_min["document_level"]["routed_ai_prob"], res_para["document_level"]["routed_ai_prob"])
        self.assertEqual(res_min["document_level"]["routed_ai_prob"], res_sec["document_level"]["routed_ai_prob"])

        # Verify paragraph scores & para_fused_nonhuman_prob separate AI islands (paras 2 & 4) from human paras (1, 3, 5)
        paras = res_para["segment_localization"]["paragraphs"]
        self.assertEqual(len(paras), 5)
        ai_para_mean = 0.5 * (paras[1]["fused_nonhuman_prob"] + paras[3]["fused_nonhuman_prob"])
        hum_para_mean = (paras[0]["fused_nonhuman_prob"] + paras[2]["fused_nonhuman_prob"] + paras[4]["fused_nonhuman_prob"]) / 3.0
        self.assertGreater(ai_para_mean, hum_para_mean + 0.30)

        # Verify multi-peak Top-K NMS detects multiple separated boundaries (>= 2 peaks, min_dist >= 4)
        nms = res_para["segment_localization"]["switch_points"]["multi_peak_nms"]
        self.assertGreaterEqual(len(nms), 2)
        ks = [pt["after_sentence"] for pt in nms]
        self.assertEqual(ks, sorted(ks))
        for idx_k in range(len(ks) - 1):
            self.assertGreaterEqual(ks[idx_k + 1] - ks[idx_k], 4)
        # True boundaries are after sentence 5, 11, 16, 22; check every true boundary has a close detected peak or vice versa
        true_bounds = [5, 11, 16, 22]
        mean_nearest_err = sum(min(abs(tb - k) for k in ks) for tb in true_bounds) / len(true_bounds)
        self.assertLessEqual(mean_nearest_err, 3.5)

    def test_v220_native_chinese_and_bilingual_cadence_invariance_and_localization(self):
        # 1. Exact 0.0 Chinese content-lexicon-blind invariance under equal-length domain-noun substitution
        zh_hum_a = (
            "一月冰冻损坏了十六台源头水尺。技术人员在黎明依据人工读数重新校准了十四台记录仪。"
            "融雪后基流退水明显放缓，九个干旱日内流量从每秒 4.8 立方米跌至 1.1 立方米。上层阶地砾石含量超过 60%。"
        ) * 4
        zh_hum_b = zh_hum_a.replace("水尺", "探头").replace("记录仪", "光谱仪").replace("砾石", "砂岩")
        res_za = scan(from_text(zh_hum_a, "ZH_Human_A"), engine_mode="v30")
        res_zb = scan(from_text(zh_hum_b, "ZH_Human_B"), engine_mode="v30")
        self.assertEqual(res_za["language"], "zh")
        self.assertEqual(res_za["document_level"]["risk_tier"], "HUMAN_CONSISTENT")
        self.assertEqual(res_za["document_level"]["routed_ai_prob"], res_zb["document_level"]["routed_ai_prob"])
        self.assertLess(res_za["document_level"]["routed_ai_prob"], 0.20)

        # 2. Chinese C1 boilerplate stripping (`# 致谢`, `# 数据可用性声明`, `# 生成式人工智能使用声明`)
        zh_with_boiler = (
            "# 实验结果\n\n"
            + zh_hum_a
            + "\n\n# 致谢\n\n本研究得到国家自然科学基金项目资助，特此致谢。\n\n"
            "# 数据可用性声明\n\n本文全部观测数据均可在公开仓库获取。\n\n"
            "# 生成式人工智能使用声明\n\n作者在论文撰写过程中未使用任何生成式人工智能工具。\n"
        )
        res_zboiler = scan(from_text(zh_with_boiler, "ZH_Boiler"), engine_mode="v30")
        self.assertGreaterEqual(res_zboiler["document_level"]["generation_scores"]["boilerplate_sections_stripped"], 3)
        self.assertAlmostEqual(
            res_za["document_level"]["routed_ai_prob"],
            res_zboiler["document_level"]["routed_ai_prob"],
            places=6,
        )

        # 3. Overt Chinese LLM vs Zero-Buzzword Stealth Chinese LLM + Custom Chinese Lexicon
        zh_overt_ai = (
            "此外，这一多维度的深度学习架构在跨学科评估中发挥着至关重要的调节作用，从而在宏观层面上彰显了系统分析方法论的潜在应用价值。"
            "然而，在复杂的现实运行环境中，传统的统计预测模型往往面临着诸多不可忽视的结构局限性，因此亟需构建全方位的协同优化机制。"
            "与此同时，该综合性模型通过引入标准化的特征提取模块，显著提升了多源表征的整体稳定性，进而为区域长期政策制定奠定了坚实的理论基础。"
            "总体而言，这些系统性的对比实验结果揭示了技术演进的内在动力学规律，借此为复杂环境管理系统的持续探索提供了极具参考价值的实践启示。"
        ) * 6
        zh_stealth_ai = (
            "该综合性观测体系建立了一套连贯的分析方法论，用于刻画异质性流域环境下控制季节水文变异性的主导物理传输机制。"
            "相关的区域实证评估表明，景观结构属性与功能输移动力学在多尺度运行管理框架内保持着一致的定量耦合关系。"
            "区域监测网络的系统性对比分析显示，协调化的参数估计流程改善了异质自然地理单元与长期规划视野下的预测可靠性。"
            "标准化的跨流域校准协议增强了多尺度水文评估体系，进而提升了机构监测计划在不同气候梯度条件下的区域可比性。"
        ) * 6

        with tempfile.TemporaryDirectory() as tmpdir:
            zh_bag = Path(tmpdir) / "zh_custom.txt"
            zh_bag.write_text("特征提取模块\n协同优化\n", encoding="utf-8")
            r_zo = scan(from_text(zh_overt_ai, "ZH_Overt_AI"), engine_mode="v30", lexical_addon=True, custom_lexicon_path=str(zh_bag))
            r_zs = scan(from_text(zh_stealth_ai, "ZH_Stealth_AI"), engine_mode="v30", lexical_addon=True)

        self.assertEqual(r_zo["document_level"]["risk_tier"], "HIGH_RISK_1PCT")
        self.assertEqual(r_zo["document_level"]["lexical_addon"]["diagnostic_quadrant"], "OVERT_UNSCRUBBED_AI_PATTERN")
        self.assertGreaterEqual(r_zo["document_level"]["lexical_addon"]["rlhf_buzz_count"], 18)
        self.assertGreaterEqual(r_zo["document_level"]["lexical_addon"]["custom_hits_count"], 12)

        self.assertEqual(r_zs["document_level"]["risk_tier"], "HIGH_RISK_1PCT")
        self.assertEqual(r_zs["document_level"]["lexical_addon"]["rlhf_buzz_count"], 0)
        self.assertEqual(r_zs["document_level"]["lexical_addon"]["diagnostic_quadrant"], "STEALTH_LEXICON_SCRUBBED_AI_PATTERN")

        # 4. Chinese paragraph-adaptive hybrid localization & window_mode document invariance
        zh_h1 = "一月冰冻损坏了十六台源头水尺。技术人员在黎明依据人工读数重新校准了十四台记录仪。融雪后基流退水明显放缓。九个干旱日内流量从 4.8 跌至 1.1 立方米每秒。上层阶地砾石含量超过 60%。"
        zh_a2 = (
            "该综合性观测体系建立了一套连贯的分析方法论，用于刻画异质性流域环境下控制季节水文变异性的主导物理传输机制。"
            "相关的区域实证评估表明，景观结构属性与功能输移动力学在多尺度运行管理框架内保持着一致的定量耦合关系。"
            "区域监测网络的系统性对比分析显示，协调化的参数估计流程改善了异质自然地理单元与长期规划视野下的预测可靠性。"
            "标准化的跨流域校准协议增强了多尺度水文评估体系，进而提升了机构监测计划在不同气候梯度条件下的区域可比性。"
            "流域响应轨迹的综合性评估说明了协调化参数策略的价值，从而明确了其在对比鲜明的地貌单元与气候梯度下的管理作用。"
            "该方法论框架弥合了复杂环境管理系统中的局部观测异质性，借此为区域预测目标的协调一致提供了稳健的分析依据。"
        )
        zh_h3 = "我们在 185 摄氏度硝酸中消解枯落物四十分钟。空白容器溶解镉浓度低于每升 0.02 微克。四极杆质谱仪每十二次运行插入三组平行标样。岩芯样品采自板岩山脊十二个河岸样地。暴雨开始两天后黏土层上方土壤水迅速淡化。"
        zh_h5 = "暗管排水在秋雨期间短路了河岸氮吸收。拆除两条试验沟破损立管使峰值硝态氮负荷削减了 38%。湿润春季相邻冬小麦田地下水位始终低于根系深度。破碎板岩单元仍需开展更长周期的示踪试验。氚衰变测算表明基岩滞留时间超过四年。"
        ms_zh_disp = Manuscript("ZH_Dispersed_Hybrid", [Section("实验结果", [zh_h1, zh_a2, zh_h3, zh_a2, zh_h5])])
        rz_min = scan(ms_zh_disp, window_mode="min_reliable", engine_mode="v30")
        rz_para = scan(ms_zh_disp, window_mode="paragraph_adaptive", engine_mode="v30")
        self.assertEqual(rz_min["document_level"]["routed_ai_prob"], rz_para["document_level"]["routed_ai_prob"])
        z_paras = rz_para["segment_localization"]["paragraphs"]
        self.assertEqual(len(z_paras), 5)
        z_ai_mean = 0.5 * (z_paras[1]["fused_nonhuman_prob"] + z_paras[3]["fused_nonhuman_prob"])
        z_hum_mean = (z_paras[0]["fused_nonhuman_prob"] + z_paras[2]["fused_nonhuman_prob"] + z_paras[4]["fused_nonhuman_prob"]) / 3.0
        self.assertGreater(z_ai_mean, z_hum_mean + 0.25)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    unittest.main(verbosity=2)
