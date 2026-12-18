"""Local newline-delimited MCP transport and detector tool adapters."""

from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True

if not __package__:
    ROOT = Path(__file__).resolve().parent.parent
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    __package__ = "paper_ai_detector"

from . import ROOT, __version__

VERSIONS = ("2024-11-05", "2025-03-26", "2025-06-18")
DISCIPLINES = ("EcoEnv", "BioMed", "PhysEng", "CompAI", "EarthHydro", "EconSoc")
WINDOW_MODES = ("paragraph_adaptive", "floor", "fine", "min_reliable", "section")
ENGINE_MODES = ("v30", "v30_fusion", "v23", "v22")
GENRES = (
    "auto",
    "Empirical_Research",
    "Review_Survey",
    "ClinicalTrial_MetaAnalysis",
    "BriefLetter_Communication",
    "Perspective_Thematic",
)
INTERPRETATION = (
    "Scores describe 1D syntactic-prosodic structural signals in English, Chinese, and bilingual scientific prose "
    "(100% open-class content-lexicon blind unless lexical_addon is explicitly mounted). "
    "Authorship and the extent of AI editing require independent editorial evidence."
)


def choice(values, default, description):
    return {"type": "string", "enum": list(values), "default": default, "description": description}


def integer(minimum, description, maximum=None, default=None):
    schema = {"type": "integer", "minimum": minimum, "description": description}
    if maximum is not None:
        schema.update(maximum=maximum, default=default)
    return schema


def string(description, default=None):
    schema = {"type": "string", "description": description}
    if default is not None:
        schema["default"] = default
    return schema


def boolean(description, default=False):
    return {"type": "boolean", "default": default, "description": description}


SCAN_OPTIONS = {
    "engine_mode": choice(
        ENGINE_MODES,
        "v30",
        "Scoring engine: v30 (HoloCadence-1D v3.0 content-lexicon-blind flagship, default), v30_fusion, v23 (ProseShield v2.3 100k genre-calibrated residual), or v22 (ProseShield v2.2 legacy parity).",
    ),
    "genre": choice(
        GENRES,
        "auto",
        "Structural manuscript genre for split-conformal 1%/5% pre-LLM false-positive calibration (auto-detected by default).",
    ),
    "discipline": choice(DISCIPLINES, "CompAI", "Discipline corridor for Mahalanobis rhythm distance."),
    "window_mode": choice(
        WINDOW_MODES,
        "min_reliable",
        "Sliding-window localization preset: paragraph_adaptive (6/2 mirror-reflected paragraph-scale + multi-peak NMS), floor (6/2), fine (10/3), min_reliable (16/4), or section (24/6).",
    ),
    "window_sents": integer(4, "Optional custom sliding-window width in sentences (>= 4), overriding window_mode width."),
    "stride": integer(1, "Optional custom sliding-window stride in sentences (1..window_sents)."),
    "lexical_addon": boolean(
        "Mount optional bag-of-words RLHF excess-lexicon & formulaic-phrase audit alongside lexicon-blind structural scoring (default false).",
        False,
    ),
    "custom_lexicon_path": string(
        "Optional file path to a user-supplied .txt (one word/phrase per line) or .json custom word-bag file (automatically mounts lexical_addon).",
        "",
    ),
}

TOOL_PAIRS = {}
TOOL_NONEMPTY = {"batch_scan_papers": ("input_dir",)}


def tool(name, description, properties, *, pairs=(), required=()):
    schema = {
        "type": "object",
        "properties": {**SCAN_OPTIONS, **properties},
        "additionalProperties": False,
    }
    if required:
        schema["required"] = list(required)
    if pairs:
        TOOL_PAIRS[name] = tuple(pairs)
    return {"name": name, "description": description, "inputSchema": schema}


PAPER = ("file_path", "text")
BEFORE = ("before_path", "before_text")
AFTER = ("after_path", "after_text")
HYBRID = "localize_hybrid_ap_ds_hsmm"
HYBRID_INPUTS = {
    "span_features": {"type": "array", "minItems": 1, "maxItems": 256,
                      "items": {"type": "array", "minItems": 11, "maxItems": 11,
                                "items": {"type": "number"}}},
    "file_path": string("Local JSON file containing the span matrix or document."),
    "spans": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 256},
    "text": string("One span per nonempty line."),
}
TOOLS = [
    tool(
        "scan_paper_ai_risk",
        "Run HoloCadence-1D v3.0 (default) or ProseShield v2.3/v2.2 whole-paper structural AI-risk scoring, genre-conformal calibration, Haar wavelet hybrid splice detection, native 15-channel IG attribution, and optional mountable lexical bag-of-words auditing on an English scientific manuscript (.pdf/.docx/.tex/.xml/.md/.txt) or raw text (>= 4 narrative sentences).",
        {
            "file_path": string("Absolute path to a manuscript file (.pdf, .docx, .tex, .xml, .md, .txt). Provide either file_path or text."),
            "text": string("Raw English manuscript text (>= 4 narrative sentences). Provide either file_path or text."),
            "html_out": string("Optional file path to save a self-contained offline interactive HTML report."),
            "json_out": string("Optional file path to save the complete raw scan JSON receipt."),
            "include_all_sentences": boolean("Include full per-sentence and per-window arrays (default false for compact output)."),
            "max_segments": integer(1, "Maximum number of ranked flagged segments to return (1..100).", 100, 12),
        },
        pairs=(PAPER,),
    ),
    tool(
        "localize_high_ai_segments",
        "Pinpoint the shortest high-AI-risk or hybrid-spliced passages (default 16-sentence min_reliable window; supports 10-sentence fine, 6-sentence floor, or custom >= 4 sentences) with paragraph/sentence coordinates, text excerpts, and native content-lexicon-blind prose-cadence revision hints.",
        {
            "file_path": string("Absolute path to a manuscript file (.pdf, .docx, .tex, .xml, .md, .txt). Provide either file_path or text."),
            "text": string("Raw English manuscript text (>= 4 narrative sentences). Provide either file_path or text."),
            "html_out": string("Optional file path to save a self-contained offline interactive HTML report."),
            "tier_filter": choice(
                ("all_flagged", "high_1pct_only"),
                "all_flagged",
                "Return all segments above 5% cutoff (all_flagged) or strictly above 1% cutoff (high_1pct_only).",
            ),
            "max_segments": integer(1, "Maximum number of ranked flagged segments to return (1..100).", 100, 15),
        },
        pairs=(PAPER,),
    ),
    tool(
        "compare_revision_ai_risk",
        "Compare a scientific manuscript draft before and after targeted de-AI/cadence revision under identical HoloCadence-1D v3.0 / ProseShield settings, reporting exact risk and cadence deltas plus over-polishing warnings.",
        {
            "before_path": string("Absolute path to the pre-revision manuscript file. Provide either before_path or before_text."),
            "before_text": string("Raw pre-revision English manuscript text. Provide either before_path or before_text."),
            "after_path": string("Absolute path to the post-revision manuscript file. Provide either after_path or after_text."),
            "after_text": string("Raw post-revision English manuscript text. Provide either after_path or after_text."),
            "after_html_out": string("Optional file path to export an offline HTML report for the revised (after) draft."),
        },
        pairs=(BEFORE, AFTER),
    ),
    tool(
        "batch_scan_papers",
        "Recursively scan a directory of English scientific manuscripts (.pdf/.docx/.tex/.xml/.md/.txt) on CPU, returning a risk-ranked summary and optionally exporting batch_summary.json and per-paper HTML reports.",
        {
            "input_dir": string("Directory path containing manuscript files to scan recursively."),
            "out_dir": string("Optional output directory to save batch_summary.json and optional per-paper HTML reports."),
            "export_html": boolean("Export an offline HTML report per paper when out_dir is provided."),
            "max_files": integer(1, "Maximum number of files to scan in one batch call (1..500).", 500, 50),
        },
        required=("input_dir",),
    ),
]

TOOLS.append({
    "name": HYBRID,
    "description": ("Localize authorship transitions from [m,11] features or JSON file. "
                    "Experimental raw text needs local Qwen weights. Review signals only."),
    "inputSchema": {
        "type": "object", "additionalProperties": False,
        "oneOf": [{"required": [key]} for key in HYBRID_INPUTS],
        "properties": {**HYBRID_INPUTS, "calibration": choice(
            ("conformal", "ltt"), "conformal", "Frozen human-null threshold")},
    },
})


def encode(value):
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return text.encode("utf-8", errors="backslashreplace").decode("utf-8")


def validate_arguments(name, schema, arguments):
    if not isinstance(arguments, dict):
        raise ValueError("arguments must be an object")
    properties = schema["properties"]
    for key in arguments.keys() - properties.keys():
        raise ValueError(f"Unknown argument: {key}")
    for key in schema.get("required", ()):
        if key not in arguments:
            raise ValueError(f"{key} is required")
    values = {}
    for key, prop in properties.items():
        if key not in arguments:
            if "default" in prop:
                values[key] = prop["default"]
            continue
        value = arguments[key]
        expected = {"integer": int, "boolean": bool, "string": str, "array": list}[prop["type"]]
        if type(value) is not expected:
            raise ValueError(f"{key} must be a {prop['type']}")
        if "enum" in prop and value not in prop["enum"]:
            raise ValueError(f"Invalid {key}: choose from {', '.join(prop['enum'])}")
        if expected is int and (value < prop["minimum"] or value > prop.get("maximum", value)):
            bounds = f" and {prop['maximum']}" if "maximum" in prop else " or higher"
            raise ValueError(f"{key} must be {prop['minimum']}{bounds}")
        if key in TOOL_NONEMPTY.get(name, ()) and not value.strip():
            raise ValueError(f"{key} must be non-empty")
        values[key] = value
    for first, second in TOOL_PAIRS.get(name, ()):
        if bool(values.get(first, "").strip()) == bool(values.get(second, "").strip()):
            raise ValueError(f"Provide exactly one non-empty {first} or {second}")
    return values


def output_path(value, inputs):
    if not value or not str(value).strip():
        return None
    supplied = Path(value)
    target = supplied.resolve()
    if target in inputs or (
        target.is_file() and any(source.is_file() and target.samefile(source) for source in inputs)
    ):
        raise ValueError(f"Output would overwrite an input paper: {target}")
    return target


def write_output(target, content):
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8", newline="\n")
    return str(target)


def input_path(args, key):
    value = args.get(key, "")
    return Path(value).resolve() if value.strip() else None


def selected(source, keys):
    return {key: source[key] for key in keys}


WINDOW_CONFIG = (
    "window_mode",
    "requested_window_sents",
    "window_sents",
    "stride",
    "length_bin",
    "audited_prefix_auc",
    "threshold_1pct_fpr",
    "threshold_5pct_fpr",
)
COVERAGE = ("ai_flagged_sentence_rate_1pct", "ai_flagged_sentence_rate_5pct")
RHYTHM_METRICS = (
    "sent_len_iqr",
    "medium_20_32_share",
    "monotone_run3_rate",
    "paragraph_dag_sink_grounding",
    "hollow_ending_rate",
)


def ranked_segments(localization, tier=None):
    return sorted(
        (segment for segment in localization["segments"] if tier is None or segment["risk_tier"] == tier),
        key=lambda segment: (-segment["peak_ai_prob"], segment["sent_start"]),
    )


def document_summary(result, high_tier):
    doc, loc = result["document_level"], result["segment_localization"]
    return {
        **selected(result, ("source", "engine_mode", "genre", "model", "n_sentences")),
        **selected(
            doc,
            (
                "status",
                "routed_ai_prob",
                "risk_tier",
                "hybrid_splice_alert",
                "generation_scores",
                "lexical_addon",
                "rhythm_profile",
                "homoglyph_audit",
            ),
        ),
        **selected(loc, COVERAGE),
        "high_risk_segments": sum(segment["risk_tier"] == high_tier for segment in loc["segments"]),
        "total_flagged_segments": len(loc["segments"]),
    }


def rhythm_alerts(rhythm):
    alerts = []
    if (share := rhythm["medium_20_32_share"]) is not None and share >= 0.60:
        alerts.append("Break the concentration of 20–32-word sentences with Anchor–Elaboration contrast.")
    if (iqr := rhythm["sent_len_iqr"]) is not None and iqr < 6.0:
        alerts.append("Restore sentence-length dispersion by pairing short claims with longer evidence sentences.")
    if (hollow := rhythm["hollow_ending_rate"]) is not None and hollow > 0:
        alerts.append("Close paragraphs on concrete domain entities or measured quantities.")
    return alerts


def scan_paper(args, scan_paper_input, report_html, high_tier):
    source = input_path(args, "file_path")
    inputs = [source] if source is not None else []
    html = output_path(args.get("html_out"), inputs)
    report = output_path(args.get("json_out"), inputs)
    if html is not None and report is not None and (
        html == report or (html.is_file() and report.is_file() and html.samefile(report))
    ):
        raise ValueError("html_out and json_out must be different files")
    result = scan_paper_input(source, args.get("text"))
    doc = result["document_level"]
    loc = result["segment_localization"]
    segments = ranked_segments(loc)
    switches = loc["switch_points"]
    payload = {
        **selected(result, ("source", "version", "discipline", "engine_mode", "genre", "model", "n_sentences", "document_level")),
        "generation_scores": doc["generation_scores"],
        "hybrid_splice_alert": doc["hybrid_splice_alert"],
        "lexical_addon": doc["lexical_addon"],
        "localization_summary": {
            **selected(loc, (*WINDOW_CONFIG, *COVERAGE)),
            "n_windows": len(loc["windows"]),
            "n_flagged_segments": len(segments),
            "n_high_risk_segments": sum(segment["risk_tier"] == high_tier for segment in segments),
        },
        "flagged_segments": segments[: args["max_segments"]],
        "paragraph_scores": loc.get("paragraphs", []),
        "section_scores": loc["section_scores"],
        "switch_points_summary": {
            key: selected(point, ("normalized_location", "after_sentence"))
            for key, point in (switches or {}).items()
            if isinstance(point, dict) and "after_sentence" in point
        },
        "switch_points_multi": [
            selected(pt, ("rank", "normalized_location", "after_sentence", "boundary_score", "haar_flux", "posterior_jump"))
            for pt in ((switches or {}).get("multi_peak_nms") or [])
        ],
        "integrated_gradients_top5": loc["integrated_gradients_top5"],
        "saved_files": {},
        "interpretation_note": INTERPRETATION,
    }
    if args["include_all_sentences"]:
        payload.update(selected(loc, ("sentences", "windows")))
    if html is not None:
        payload["saved_files"]["html"] = write_output(html, report_html(result))
    if report is not None:
        payload["saved_files"]["json"] = str(report)
        write_output(report, encode(payload))
    return payload


def localize_paper(args, scan_paper_input, report_html, high_tier):
    source = input_path(args, "file_path")
    html = output_path(args.get("html_out"), [source] if source is not None else [])
    result = scan_paper_input(source, args.get("text"))
    doc = result["document_level"]
    loc = result["segment_localization"]
    summary = document_summary(result, high_tier)
    alerts = rhythm_alerts(summary["rhythm_profile"])
    top = loc["integrated_gradients_top5"]
    tier = high_tier if args["tier_filter"] == "high_1pct_only" else None
    matches = ranked_segments(loc, tier)
    segments = []
    for segment in matches[: args["max_segments"]]:
        advice = [
            f"Sentence {row['sentence_idx']} ({row['dominant_channel']}): {row['explanation']}"
            for row in top
            if segment["sent_start"] <= row["sentence_idx"] <= segment["sent_end"]
        ]
        segments.append(dict(segment, revision_hints=[*alerts, *advice]))
    return {
        **selected(result, ("source", "discipline", "engine_mode", "genre", "model")),
        "generation_scores": doc["generation_scores"],
        "hybrid_splice_alert": doc["hybrid_splice_alert"],
        "lexical_addon": doc["lexical_addon"],
        "window_config": selected(loc, WINDOW_CONFIG),
        "document_summary": summary,
        "rhythm_alerts": alerts,
        "n_matching_segments": len(matches),
        "flagged_segments": segments,
        "paragraph_scores": loc.get("paragraphs", []),
        "switch_points_multi": [
            selected(pt, ("rank", "normalized_location", "after_sentence", "boundary_score", "haar_flux", "posterior_jump"))
            for pt in ((loc.get("switch_points") or {}).get("multi_peak_nms") or [])
        ],
        "ig_top5_sentences": top,
        "saved_html": write_output(html, report_html(result)) if html is not None else None,
        "interpretation_note": INTERPRETATION,
    }


def difference(before, after):
    return after - before if before is not None and after is not None else None


def revision_verdict(before, after, deltas):
    if before["status"] != "OK" or after["status"] != "OK":
        return "INSUFFICIENT_LENGTH"
    changes = selected(deltas, ("delta_routed_ai_prob", "delta_flagged_1pct_rate", "delta_flagged_5pct_rate")).values()
    improved = any(delta <= -0.02 for delta in changes)
    regressed = any(delta >= 0.02 for delta in changes)
    if improved and regressed:
        return "MIXED"
    if improved:
        return "IMPROVED"
    if regressed:
        return "REGRESSED"
    return "UNCHANGED"


def over_polish_warnings(after_rhythm, deltas):
    warnings = []
    iqr, iqr_delta = after_rhythm["sent_len_iqr"], deltas["delta_sent_len_iqr"]
    if iqr is not None and iqr < 6.0:
        warnings.append("Sentence-length IQR is below 6.0 words.")
    if iqr_delta is not None and iqr_delta <= -1.5:
        warnings.append("Sentence-length IQR fell by at least 1.5 words.")
    hollow = deltas["delta_hollow_ending_rate"]
    if hollow is not None and hollow > 0:
        warnings.append("Hollow paragraph endings increased.")
    grounding = deltas["delta_paragraph_dag_sink_grounding"]
    if grounding is not None and grounding <= -0.05:
        warnings.append("Paragraph sink grounding fell by at least 0.05.")
    return warnings


def compare_papers(args, scan_paper_input, report_html, high_tier):
    before_path, after_path = (input_path(args, key) for key in ("before_path", "after_path"))
    inputs = [source for source in (before_path, after_path) if source is not None]
    html = output_path(args.get("after_html_out"), inputs)
    before = document_summary(scan_paper_input(before_path, args.get("before_text")), high_tier)
    result = scan_paper_input(after_path, args.get("after_text"))
    after = document_summary(result, high_tier)
    keys = {
        "routed_ai_prob": "routed_ai_prob",
        "flagged_1pct_rate": COVERAGE[0],
        "flagged_5pct_rate": COVERAGE[1],
        "high_risk_segments": "high_risk_segments",
        "total_flagged_segments": "total_flagged_segments",
    }
    deltas = {f"delta_{key}": difference(before[field], after[field]) for key, field in keys.items()}
    before_rhythm, after_rhythm = before["rhythm_profile"], after["rhythm_profile"]
    deltas.update({f"delta_{key}": difference(before_rhythm[key], after_rhythm[key]) for key in RHYTHM_METRICS})
    return {
        "verdict": revision_verdict(before, after, deltas),
        "before_summary": before,
        "after_summary": after,
        "deltas": deltas,
        "remaining_high_risk_segments": ranked_segments(result["segment_localization"], high_tier),
        "over_polish_warnings": over_polish_warnings(after_rhythm, deltas),
        "saved_after_html": write_output(html, report_html(result)) if html is not None else None,
        "interpretation_note": INTERPRETATION,
    }


def batch_scan(args, scan_paper_input, report_html, formats):
    directory = Path(args["input_dir"]).resolve()
    if not directory.is_dir():
        raise ValueError("Input directory does not exist")
    out = output_path(args.get("out_dir"), [directory])
    files = sorted(path for path in directory.rglob("*") if path.suffix.lower() in formats and path.is_file())
    chosen = files[: args["max_files"]]
    summary = None
    reports = {}
    if out is not None:
        inputs = {path.resolve() for path in files}
        summary = output_path(out / "batch_summary.json", inputs)
        if args["export_html"]:
            for path in chosen:
                relative = path.relative_to(directory)
                reports[path] = output_path(out / "reports" / relative.parent / (relative.name + ".html"), inputs)
    papers, saved = [], []
    for path in chosen:
        row = {"file": path.relative_to(directory).as_posix()}
        try:
            result = scan_paper_input(path)
            if path in reports:
                saved.append(write_output(reports[path], report_html(result)))
            doc = result["document_level"]
            row.update(selected(doc, ("status", "routed_ai_prob", "risk_tier", "hybrid_splice_alert")))
            row["harmonized_genre"] = doc["generation_scores"]["harmonized_genre"]
            row["v30_holocadence_prob"] = doc["generation_scores"]["v30_holocadence_prob"]
            row["v23_calibrated_prob"] = doc["generation_scores"]["v23_calibrated_prob"]
            if doc["lexical_addon"].get("mounted"):
                row["diagnostic_quadrant"] = doc["lexical_addon"]["diagnostic_quadrant"]
            row.update(selected(result["segment_localization"], COVERAGE))
        except Exception as exc:
            row.update(status="ERROR", error=str(exc), routed_ai_prob=None)
        papers.append(row)
    papers.sort(
        key=lambda row: (
            row["status"] == "ERROR",
            row["routed_ai_prob"] is None,
            -(row["routed_ai_prob"] or 0),
            row["file"],
        )
    )
    n_errors = sum(row["status"] == "ERROR" for row in papers)
    payload = {
        "input_dir": str(directory),
        "engine_mode": args["engine_mode"],
        "n_files_discovered": len(files),
        "n_files_scanned": len(chosen),
        "n_errors": n_errors,
        "truncated_by_max_files": len(chosen) < len(files),
        "papers": papers,
        "saved_files": saved,
    }
    if summary is not None:
        saved.append(str(summary))
        write_output(summary, encode(payload))
    return payload


def call_tool(params):
    with redirect_stdout(sys.stderr):
        try:
            if not isinstance(params, dict):
                raise ValueError("Tool parameters must be an object")
            name = params.get("name")
            spec = next((item for item in TOOLS if item["name"] == name), None)
            if spec is None:
                raise ValueError("Unknown tool")
            args = validate_arguments(name, spec["inputSchema"], params.get("arguments", {}))

            if name == HYBRID:
                from .ap_ds_hsmm import decode_dualstream_document
                result = decode_dualstream_document(**args)
                return {"content": [{"type": "text", "text": encode(result)}], "isError": False}

            from .engine import HIGH, check_options, scan
            from .html_report import report_html
            from .ingest import FORMATS, from_text, read_document

            options = {key: args[key] for key in SCAN_OPTIONS if key in args}
            check_options(
                options["window_mode"],
                options.get("window_sents"),
                options.get("stride"),
                engine_mode=options["engine_mode"],
                genre=options["genre"],
            )

            def scan_input(path, text=None):
                return scan(read_document(path) if path is not None else from_text(text), **options)

            if name == "batch_scan_papers":
                result = batch_scan(args, scan_input, report_html, FORMATS)
            else:
                handler = {
                    "scan_paper_ai_risk": scan_paper,
                    "localize_high_ai_segments": localize_paper,
                    "compare_revision_ai_risk": compare_papers,
                }[name]
                result = handler(args, scan_input, report_html, HIGH)
            return {"content": [{"type": "text", "text": encode(result)}], "isError": False}
        except Exception as exc:
            content = encode({"error": type(exc).__name__, "message": str(exc)})
            return {"content": [{"type": "text", "text": content}], "isError": True}


def rpc_error(request_id, code, message):
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def respond(request):
    if not isinstance(request, dict):
        return rpc_error(None, -32600, "Invalid request")
    method = request.get("method")
    if "id" not in request or method in ("notifications/initialized", "notifications/cancelled"):
        return None
    request_id = request["id"]
    if request_id is not None and type(request_id) not in (str, int):
        return rpc_error(None, -32600, "Invalid request")
    if request.get("jsonrpc") != "2.0" or not isinstance(method, str):
        return rpc_error(None, -32600, "Invalid request")
    params = request.get("params", {})
    if method == "initialize":
        if not isinstance(params, dict):
            return rpc_error(request_id, -32602, "Invalid initialize parameters")
        version = params.get("protocolVersion")
        result = {
            "protocolVersion": version if version in VERSIONS else "2025-03-26",
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "paper_ai_detector", "version": __version__},
            "instructions": "Scan English, Chinese and bilingual papers with HoloCadence-1D or localize transitions in ordered span features with AP-DS-HSMM.",
        }
    elif method == "tools/call":
        result = call_tool(params)
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method in ("ping", "resources/list", "prompts/list"):
        result = {} if method == "ping" else {method.split("/")[0]: []}
    else:
        return rpc_error(request_id, -32601, "Method not found")
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def reject_constant(token):
    raise ValueError(f"Invalid JSON constant: {token}")


def run_stdio():
    output = sys.stdout.buffer
    try:
        for line in sys.stdin.buffer:
            if not line.strip():
                continue
            try:
                request = json.loads(line.decode("utf-8"), parse_constant=reject_constant)
            except (ValueError, RecursionError):
                response = rpc_error(None, -32700, "Parse error")
            else:
                response = respond(request)
            if response is not None:
                output.write((encode(response) + "\n").encode("utf-8"))
                output.flush()
    except BrokenPipeError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(run_stdio())
