import bisect
import gc
import hashlib
import io
import math
import re
import subprocess
import tempfile
import time
from pathlib import Path

import fitz
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from pypdf import PdfReader

st.set_page_config(page_title="Batch Process Data Extractor", page_icon="🧪", layout="wide")

STAGES = ("WETTING", "PREMIXING", "MIXING", "BLENDING")
MAX_UPLOAD_FILES = 20
CACHE_TTL_SECONDS = 1800
CACHE_MAX_REPORTS = 20
EXCEL_WIDTH_SAMPLE_ROWS = 500
APP_SCHEMA_VERSION = "2026.12.15-premixing-sds-appendix-e-v53"
DATE = r"\d{2}/\d{2}/\d{4}"
TIME = r"\d{2}:\d{2}:\d{2}"
DATALOG_COLUMNS = {
    "WETTING": [
        "Vacuum Left (mbar)", "Vacuum Right (mbar)",
        "Loadcell Left (bar)", "Loadcell Right (bar)",
        "Servo Position Left (mm)", "Servo Position Right (mm)",
        "Servo Speed Left (mm/s)", "Servo Speed Right (mm/s)",
    ],
    "PREMIXING": [
        "Current Cycle",
        "Loadcell Left (bar)", "Loadcell Right (bar)",
        "Servo Position Left (mm)", "Servo Position Right (mm)",
        "Servo Speed Left (mm/s)", "Servo Speed Right (mm/s)",
    ],
    "MIXING": [
        "Current Cycle",
        "Orifice 3.8 Status", "Orifice 2 Status", "Orifice 1.5 Status",
        "Loadcell Left (bar)", "Loadcell Right (bar)",
        "Servo Position Left (mm)", "Servo Position Right (mm)",
        "Servo Speed Left (mm/s)", "Servo Speed Right (mm/s)",
    ],
    "BLENDING": [
        "Current Cycle",
        "Vacuum Left (mbar)", "Vacuum Right (mbar)",
        "Loadcell Left (bar)", "Loadcell Right (bar)",
        "Servo Position Left (mm)", "Servo Position Right (mm)",
        "Servo Speed Left (mm/s)", "Servo Speed Right (mm/s)",
        "Measured pH", "Added Water (mL)",
    ],
}

# Premixing engineering constants
PREMIXING_VOLUME_STEP_ML = 16.5
PREMIXING_PRESSURE_STEP_BAR = 15.0
PREMIXING_REPEAT_CYCLES = 3
PREMIXING_MAX_PRESSURE_BAR = 190.0
PREMIXING_CYLINDER_DIAMETER_MM = 80.1
PREMIXING_CYLINDER_AREA_MM2 = np.pi * PREMIXING_CYLINDER_DIAMETER_MM ** 2 / 4
PREMIXING_VOLUME_PER_MM_ML = PREMIXING_CYLINDER_AREA_MM2 / 1000
PREMIXING_SPEED_DIRECTION_TOLERANCE = 0.005
PREMIXING_MIN_BLOCK_VOLUME_ML = 0.5
PREMIXING_COMPARE_TIME_TOL_SEC = 15.0


def parse_dt(value):
    return pd.to_datetime(value, format="%d/%m/%Y %H:%M:%S", errors="coerce")


def duration_text(start, end):
    if pd.isna(start) or pd.isna(end):
        return None
    seconds = max(0, int((end - start).total_seconds()))
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{days}.{hours:02d}:{minutes:02d}:{seconds:02d}"


def _to_float_or_nan(value):
    if value is None:
        return np.nan
    text = str(value).strip().replace(",", ".")
    if not text or text.upper() in {"NA", "N/A", "-", "--"}:
        return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def _nan_safe_max(a, b):
    vals = [float(v) for v in (a, b) if pd.notna(v)]
    return max(vals) if vals else np.nan


def _nan_safe_min(a, b):
    vals = [float(v) for v in (a, b) if pd.notna(v)]
    return min(vals) if vals else np.nan


def _values_differ(val_a, val_b, tol=1e-3):
    a_na, b_na = pd.isna(val_a), pd.isna(val_b)
    if a_na and b_na:
        return False
    if a_na != b_na:
        return True
    return not math.isclose(float(val_a), float(val_b), abs_tol=tol)


# =============================================================================
# PDF EXTRACTION & CORE REPORT PARSERS
# =============================================================================

def extract_page_layout_pymupdf(page):
    words = page.get_text("words", sort=True)
    if not words:
        return ""
    grouped_lines = {}
    for word in words:
        x0, _y0, x1, _y1, text, block_no, line_no, word_no = word[:8]
        grouped_lines.setdefault((block_no, line_no), []).append(
            (float(x0), float(x1), int(word_no), str(text))
        )
    output_lines = []
    for line_words in grouped_lines.values():
        line_words.sort(key=lambda item: (item[0], item[2]))
        parts, previous_x1 = [], None
        for x0, x1, _word_no, text in line_words:
            if previous_x1 is None:
                parts.append(" " * max(0, int(round(x0 / 4.0))) + text)
            else:
                parts.append(" " * max(1, int(round(max(0.0, x0 - previous_x1) / 4.0))) + text)
            previous_x1 = x1
        output_lines.append("".join(parts).rstrip())
    return "\n".join(output_lines)


def extract_pages_poppler(pdf_bytes):
    with tempfile.TemporaryDirectory(prefix="batch_pdf_") as temp_dir:
        pdf_path = Path(temp_dir) / "input.pdf"
        text_path = Path(temp_dir) / "output.txt"
        pdf_path.write_bytes(pdf_bytes)
        completed = subprocess.run(
            ["pdftotext", "-layout", "-enc", "UTF-8", str(pdf_path), str(text_path)],
            capture_output=True, text=True, timeout=900, check=False,
        )
        if completed.returncode != 0 or not text_path.exists():
            raise RuntimeError(completed.stderr.strip() or "pdftotext extraction failed")
        pages = text_path.read_text(encoding="utf-8", errors="replace").split("\f")
        if pages and pages[-1] == "":
            pages.pop()
        return pages


def extract_pages(pdf_bytes, extraction_engine="Fastest - Poppler pdftotext"):
    if extraction_engine == "Fastest - Poppler pdftotext":
        try:
            return extract_pages_poppler(pdf_bytes)
        except (FileNotFoundError, RuntimeError, subprocess.TimeoutExpired):
            extraction_engine = "Ultra Fast - PyMuPDF text"

    if extraction_engine in {"Ultra Fast - PyMuPDF text", "Layout - PyMuPDF words"}:
        try:
            document = fitz.open(stream=pdf_bytes, filetype="pdf")
            try:
                if extraction_engine == "Ultra Fast - PyMuPDF text":
                    return [document.load_page(i).get_text("text", sort=True) for i in range(document.page_count)]
                return [extract_page_layout_pymupdf(document.load_page(i)) for i in range(document.page_count)]
            finally:
                document.close()
        except Exception:
            pass

    reader = PdfReader(io.BytesIO(pdf_bytes), strict=False)
    pages = []
    for page in reader.pages:
        try:
            text = page.extract_text(extraction_mode="layout")
        except TypeError:
            text = page.extract_text()
        pages.append(text or "")
    return pages


def value_after_label(text, label):
    match = re.search(rf"(?mi)^\s*{re.escape(label)}\s+(.+?)\s*$", text)
    return match.group(1).strip() if match else None


def value_after_any_label(text, labels):
    for label in labels:
        val = value_after_label(text, label)
        if val is not None:
            return val
    return None


def stage_heading_pattern(stage, suffix):
    return rf"(?mi)^\s*{stage}\s+{suffix}(?:\s*\[\s*\d+\s*/\s*\d+\s*\])?\s*$"


def identify_stage(text, suffix):
    for stage in STAGES:
        if re.search(stage_heading_pattern(stage, suffix), text):
            return stage
    return None


def extruder_number(machine):
    match = re.search(r"Extruder\s*(\d+)", str(machine), re.I)
    return int(match.group(1)) if match else None


def parse_batch_details(pages):
    text = "\n".join(pages[:5])
    labels = [
        "Product name", "Batch no.", "Batch started by", "Batch ended by",
        "Batch start date & time", "Batch end date & time", "Duration (D.HH:MM:SS)",
    ]
    return {label: value_after_label(text, label) for label in labels}


def parse_process_overview(pages):
    rows, active, empty_pages = [], False, 0
    pattern = re.compile(
        rf"^\s*(.*?)\s{{2,}}(.*?)\s{{2,}}({DATE}\s+{TIME})\s+({DATE}\s+{TIME})\s+(\d+)\s+(\d+)\s*$"
    )
    for page_number, text in enumerate(pages, 1):
        if "PROCESS OVERVIEW" in text.upper():
            active = True
        if not active:
            continue
        before = len(rows)
        for line in text.splitlines():
            match = pattern.match(line)
            if not match:
                continue
            start, end = parse_dt(match.group(3)), parse_dt(match.group(4))
            rows.append({
                "Process Name": match.group(1).strip(),
                "Machine Name": match.group(2).strip(),
                "Process Start": start,
                "Process End": end,
                "Duration": duration_text(start, end),
                "Index": int(match.group(5)),
                "Total": int(match.group(6)),
                "Source Page": page_number,
            })
        empty_pages = empty_pages + 1 if len(rows) == before else 0
        if rows and empty_pages >= 2:
            break
    return pd.DataFrame(rows)


def parse_process_summaries(pages):
    label_specs = [
        ("Recipe name", ("Recipe name",)),
        ("Machine", ("Machine",)),
        ("Process start", ("Process start",)),
        ("Process end", ("Process end",)),
        ("Duration (D.HH:MM:SS)", ("Duration (D.HH:MM:SS)",)),
        ("Process started by", ("Process started by",)),
        ("Process ended by", ("Process ended by",)),
        ("API accumulator ID Left", ("API accumulator ID Left",)),
        ("API accumulator ID Right", ("API accumulator ID Right",)),
        ("Water accumulator ID Left", ("Water accumulator ID Left",)),
        ("Water accumulator ID Right", ("Water accumulator ID Right", "Water accumulatorID Right")),
        ("Ph accumulator ID", ("Ph accumulator ID",)),
    ]
    rows = []
    for page_number, text in enumerate(pages, 1):
        stage = identify_stage(text, "PROCESS")
        if not stage or "BATCH CYCLE REPORT" not in text.upper():
            continue
        row = {"Stage": stage, "Source Page": page_number}
        for output_label, aliases in label_specs:
            row[output_label] = value_after_any_label(text, aliases)
        if row.get("Machine") and row.get("Process start"):
            row["Extruder"] = extruder_number(row["Machine"])
            rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["Process start"] = frame["Process start"].map(parse_dt)
    frame["Process end"] = frame["Process end"].map(parse_dt)
    frame = (
        frame.drop_duplicates(["Stage", "Machine", "Process start", "Process end"])
        .sort_values("Source Page")
        .reset_index(drop=True)
    )
    frame["Run Number"] = frame.groupby(["Stage", "Extruder"], dropna=False).cumcount() + 1
    return frame


def parse_recipe_settings(pages, summaries):
    columns = [
        "Stage", "Extruder", "Run Number", "Machine", "Summary Page",
        "Parameter", "Minimum", "Set Value", "Maximum", "Unit", "Source Page",
    ]
    if summaries.empty:
        return pd.DataFrame(columns=columns)

    process_heading_pages = [
        page_number for page_number, text in enumerate(pages, start=1)
        if identify_stage(text, "PROCESS")
    ]
    num_or_na = r"(?:-?\d+(?:[.,]\d+)?|NA|N/A|-)"
    num_only = r"-?\d+(?:[.,]\d+)?"
    pattern = re.compile(
        rf"^\s*(.+?)\s+({num_or_na})\s+({num_only})\s+({num_or_na})(?:\s+(\S+))?\s*$",
        re.IGNORECASE,
    )

    rows = []
    for _, summary in summaries.sort_values("Source Page").reset_index(drop=True).iterrows():
        stage = summary["Stage"]
        summary_page = int(summary["Source Page"])
        run_number = int(summary.get("Run Number", 1))
        first = summary_page - 1

        pos = bisect.bisect_right(process_heading_pages, summary_page)
        next_process_page = process_heading_pages[pos] if pos < len(process_heading_pages) else len(pages) + 1
        scan_end = min(first + 10, next_process_page - 1, len(pages))

        settings_pattern = re.compile(stage_heading_pattern(stage, "RECIPE SETTINGS"))
        datalog_pattern = re.compile(stage_heading_pattern(stage, "DATALOG"))
        active = False

        for page_index in range(first, scan_end):
            text = pages[page_index]
            if settings_pattern.search(text):
                active = True
            if not active:
                continue
            for line in text.splitlines():
                if "RECIPE SETTINGS" in line.upper() or re.match(rf"^\s*{DATE}\s+{TIME}", line):
                    continue
                match = pattern.match(line)
                if not match:
                    continue
                parameter = match.group(1).strip()
                if not parameter or parameter.lower() in {"name", "parameter"}:
                    continue
                set_val = _to_float_or_nan(match.group(3))
                if pd.isna(set_val):
                    continue
                rows.append({
                    "Stage": stage, "Extruder": summary["Extruder"], "Run Number": run_number,
                    "Machine": summary["Machine"], "Summary Page": summary_page,
                    "Parameter": parameter,
                    "Minimum": _to_float_or_nan(match.group(2)),
                    "Set Value": set_val,
                    "Maximum": _to_float_or_nan(match.group(4)),
                    "Unit": match.group(5) or "",
                    "Source Page": page_index + 1,
                })
            if datalog_pattern.search(text):
                break

    if not rows:
        return pd.DataFrame(columns=columns)
    return (
        pd.DataFrame(rows)
        .drop_duplicates(["Stage", "Extruder", "Run Number", "Machine", "Summary Page", "Parameter", "Source Page"])
        .reset_index(drop=True)
    )


def normalize_mixing_step_name(step_name):
    text = str(step_name)
    text = re.sub(r"(?i)3\s*[,.]\s*8\s*mm", "3.8mm", text)
    text = re.sub(r"(?i)1\s*[,.]\s*5\s*mm", "1.5mm", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_datalogs(pages, summaries):
    extracted_frames, diagnostic_rows, rejected_rows, process_ranges = [], [], [], []
    timestamp_start = re.compile(rf"^\s*({DATE})\s+({TIME})\s+")

    datalog_pages_by_stage = {stage: [] for stage in STAGES}
    process_heading_pages = []
    for page_number, text in enumerate(pages, start=1):
        datalog_stage = identify_stage(text, "DATALOG")
        if datalog_stage:
            datalog_pages_by_stage[datalog_stage].append(page_number)
        if identify_stage(text, "PROCESS"):
            process_heading_pages.append(page_number)

    ordered_summaries = summaries.sort_values("Source Page").reset_index(drop=True).copy()
    if not ordered_summaries.empty and "Run Number" not in ordered_summaries.columns:
        ordered_summaries["Run Number"] = ordered_summaries.groupby(["Stage", "Extruder"], dropna=False).cumcount() + 1

    for _, summary in ordered_summaries.iterrows():
        stage = summary["Stage"]
        machine = summary["Machine"]
        extruder = summary["Extruder"]
        run_number = int(summary.get("Run Number", 1))
        process_start = summary.get("Process start")
        summary_page = int(summary["Source Page"])
        expected = len(DATALOG_COLUMNS[stage])
        row_pattern = re.compile(
            rf"^\s*({DATE})\s+({TIME})\s+(.+?)\s+((?:\S+\s+){{{expected - 1}}}\S+)\s*$"
        )

        pos = bisect.bisect_right(process_heading_pages, summary_page)
        next_process_page = process_heading_pages[pos] if pos < len(process_heading_pages) else len(pages) + 1

        stage_datalog_pages = datalog_pages_by_stage.get(stage, [])
        first_pos = bisect.bisect_left(stage_datalog_pages, summary_page)
        candidate_pages = [p for p in stage_datalog_pages[first_pos:] if p < next_process_page]

        first_page = candidate_pages[0] if candidate_pages else None
        last_page = candidate_pages[-1] if candidate_pages else None
        parsed_page_count, terminal_found, terminal_name, run_frames = 0, False, None, []

        for page_number in candidate_pages:
            parsed_page_count += 1
            records, candidates, rejected = [], 0, 0
            for line_number, line in enumerate(pages[page_number - 1].splitlines(), start=1):
                if not timestamp_start.match(line):
                    continue
                candidates += 1
                match = row_pattern.match(line)
                if not match:
                    rejected += 1
                    rejected_rows.append({
                        "Stage": stage, "Machine": machine, "Extruder": extruder,
                        "Run Number": run_number, "Source Page": page_number,
                        "Line Number": line_number,
                        "Reason": f"Could not isolate {expected} trailing fields",
                        "Raw Line": line.strip(),
                    })
                    continue

                raw = match.group(4).split()
                if len(raw) != expected:
                    rejected += 1
                    continue

                values = []
                for val in raw:
                    if val.upper() == "NA":
                        values.append(None)
                    else:
                        try:
                            values.append(float(val))
                        except ValueError:
                            values.append(val)

                raw_step = match.group(3).strip()
                step_name = normalize_mixing_step_name(raw_step) if stage == "MIXING" else raw_step
                record = {
                    "Stage": stage, "Machine": machine, "Extruder": extruder,
                    "Run Number": run_number, "Process Start": process_start,
                    "Date & Time": parse_dt(f"{match.group(1)} {match.group(2)}"),
                    "Step Name": step_name, "Source Page": page_number, "Source Line": line_number,
                }
                record.update(dict(zip(DATALOG_COLUMNS[stage], values)))
                records.append(record)

                norm = re.sub(r"\s+", " ", step_name).strip().casefold()
                if stage == "BLENDING" and norm in {"blending is done", "blending is completed", "blending completed"}:
                    terminal_found, terminal_name = True, step_name
                    break

            diagnostic_rows.append({
                "Stage": stage, "Machine": machine, "Extruder": extruder,
                "Run Number": run_number, "Summary Page": summary_page, "Source Page": page_number,
                "Expected Fields": expected, "Candidate Timestamp Rows": candidates,
                "Extracted Rows": len(records), "Rejected/Missing Rows": rejected,
                "Extraction Rate (%)": round(100 * len(records) / candidates, 2) if candidates else 100.0,
                "Status": "OK" if rejected == 0 else "REVIEW",
            })
            if records:
                run_frames.append(pd.DataFrame(records))
            if terminal_found:
                last_page = page_number
                break

        process_ranges.append({
            "Stage": stage, "Machine": machine, "Extruder": extruder,
            "Run Number": run_number, "Summary Page": summary_page,
            "First Datalog Page": first_page, "Last Datalog Page": last_page,
            "Datalog Pages": parsed_page_count,
            "Terminal Step Found": terminal_found, "Terminal Step Name": terminal_name,
            "Status": (
                "OK" if first_page and (stage != "BLENDING" or terminal_found)
                else "DATALOG NOT FOUND" if not first_page
                else "TERMINAL STEP NOT FOUND"
            ),
        })
        if run_frames:
            extracted_frames.append(pd.concat(run_frames, ignore_index=True))

    datalog = (
        pd.concat(extracted_frames, ignore_index=True)
        .drop_duplicates()
        .sort_values(["Stage", "Extruder", "Run Number", "Source Page", "Source Line"], kind="stable")
        .reset_index(drop=True)
        if extracted_frames else pd.DataFrame()
    )
    if not datalog.empty:
        preferred = [
            "Stage", "Machine", "Extruder", "Run Number", "Process Start",
            "Date & Time", "Step Name", "Source Page", "Source Line",
        ]
        datalog = datalog[preferred + [c for c in datalog.columns if c not in preferred]]
    return datalog, pd.DataFrame(diagnostic_rows), pd.DataFrame(rejected_rows), pd.DataFrame(process_ranges)


# =============================================================================
# SHARED PREMIXING RECIPE & HELPER FUNCTIONS
# =============================================================================

def premixing_movement_direction(left_speed, right_speed):
    if pd.isna(left_speed) or pd.isna(right_speed):
        return ""
    ls, rs = float(left_speed), float(right_speed)
    tol = PREMIXING_SPEED_DIRECTION_TOLERANCE
    if ls > tol and rs < -tol:
        return "L-to-R"
    if ls < -tol and rs > tol:
        return "R-to-L"
    return ""


def get_premixing_recipe_values(settings):
    defaults = {
        "volume_step_ml": PREMIXING_VOLUME_STEP_ML,
        "pressure_step_bar": PREMIXING_PRESSURE_STEP_BAR,
        "repeat_cycles": PREMIXING_REPEAT_CYCLES,
        "initial_pressure_bar": None,
        "max_pressure_bar": PREMIXING_MAX_PRESSURE_BAR,
    }
    fallback = {
        **defaults,
        "source": "Code defaults: complete Premixing recipe profile unavailable",
        "selection_warning": "",
        "available_profiles": [],
        "profiles_by_run": {},
    }
    if settings.empty:
        return fallback

    premix = settings[settings["Stage"].astype(str).str.upper().eq("PREMIXING")].copy()
    if premix.empty:
        return fallback

    premix["Normalized Parameter"] = (
        premix["Parameter"].astype(str)
        .str.replace(r"[^a-zA-Z0-9]+", " ", regex=True)
        .str.strip().str.casefold()
    )
    required_patterns = {
        "volume_step_ml": r".*\bvolume\s+step(?:\s+size)?\b.*",
        "pressure_step_bar": r".*\bpressure\s+step(?:\s+size)?\b.*",
        "repeat_cycles": r".*\brepeat\s+cycle(?:s)?\b.*",
    }
    optional_patterns = {
        "initial_pressure_bar": r".*\b(?:initial|start)\s*pressure\b.*|.*\bpressure\s*start\b.*",
        "max_pressure_bar": r".*\b(?:max|maximum)\s*pressure\b.*",
    }
    group_cols = [c for c in ("Summary Page", "Run Number", "Extruder", "Machine") if c in premix.columns] or ["Source Page"]

    available_profiles, profiles_by_run = [], {}
    for _, profile_rows in premix.groupby(group_cols, dropna=False, sort=True):
        profile = {}
        for key, pat in {**required_patterns, **optional_patterns}.items():
            matching = profile_rows[profile_rows["Normalized Parameter"].str.match(pat, na=False)]
            numeric = pd.to_numeric(matching.get("Set Value"), errors="coerce").dropna()
            if not numeric.empty:
                profile[key] = float(numeric.iloc[-1])

        if not set(required_patterns).issubset(profile):
            continue
        repeat_val = int(round(profile["repeat_cycles"]))
        if profile["volume_step_ml"] <= 0 or profile["pressure_step_bar"] <= 0 or repeat_val < 1:
            continue

        source_pages = sorted(profile_rows["Source Page"].dropna().astype(int).unique().tolist())
        summary_page = (
            int(profile_rows["Summary Page"].dropna().iloc[0])
            if "Summary Page" in profile_rows.columns and not profile_rows["Summary Page"].dropna().empty
            else source_pages[0]
        )
        run_number = (
            int(profile_rows["Run Number"].dropna().iloc[0])
            if "Run Number" in profile_rows.columns and not profile_rows["Run Number"].dropna().empty
            else 1
        )
        extruder = (
            int(profile_rows["Extruder"].dropna().iloc[0])
            if "Extruder" in profile_rows.columns and not profile_rows["Extruder"].dropna().empty
            else None
        )
        machine = (
            str(profile_rows["Machine"].dropna().iloc[0])
            if "Machine" in profile_rows.columns and not profile_rows["Machine"].dropna().empty
            else ""
        )
        pages_label = f"{source_pages[0]}" if len(source_pages) == 1 else f"{source_pages[0]}-{source_pages[-1]}"
        entry = {
            "volume_step_ml": float(profile["volume_step_ml"]),
            "pressure_step_bar": float(profile["pressure_step_bar"]),
            "repeat_cycles": repeat_val,
            "initial_pressure_bar": profile.get("initial_pressure_bar"),
            "max_pressure_bar": float(profile.get("max_pressure_bar") or PREMIXING_MAX_PRESSURE_BAR),
            "summary_page": summary_page, "source_pages": pages_label,
            "run_number": run_number, "extruder": extruder, "machine": machine,
        }
        available_profiles.append(entry)
        if extruder is not None:
            profiles_by_run[(extruder, run_number)] = entry

    if not available_profiles:
        fallback["selection_warning"] = (
            "Complete Premixing recipe settings (Volume step size, Pressure step size, "
            "Repeat cycle) were not found in the PDF; code defaults were applied."
        )
        return fallback

    selected = max(available_profiles, key=lambda item: (item["summary_page"], item["run_number"], item.get("extruder") or 0))
    distinct_recipes = {(p["volume_step_ml"], p["pressure_step_bar"], p["repeat_cycles"]) for p in available_profiles}
    selection_warning = ""
    if len(distinct_recipes) > 1:
        profile_text = "; ".join(
            f"Ext {p['extruder']} Run {p['run_number']} (p.{p['source_pages']}): "
            f"vol={p['volume_step_ml']:g} mL, press={p['pressure_step_bar']:g} bar, repeat={p['repeat_cycles']}"
            for p in available_profiles
        )
        selection_warning = (
            "Different Premixing recipe profiles were detected across runs. "
            "The latest profile is used in Premixing Engineering Analysis; "
            "premixing_updated matches each run to its own profile. Profiles: " + profile_text
        )

    return {
        "volume_step_ml": selected["volume_step_ml"],
        "pressure_step_bar": selected["pressure_step_bar"],
        "repeat_cycles": selected["repeat_cycles"],
        "initial_pressure_bar": selected["initial_pressure_bar"],
        "max_pressure_bar": selected["max_pressure_bar"],
        "source": (
            f"Extracted Premixing recipe profile | Run {selected['run_number']} | "
            f"page(s) {selected['source_pages']}"
            + (f" | {selected['machine']}" if selected.get("machine") else "")
        ),
        "selection_warning": selection_warning,
        "available_profiles": available_profiles,
        "profiles_by_run": profiles_by_run,
    }


def normalize_premixing_pressure(actual_pressure):
    if pd.isna(actual_pressure):
        return np.nan
    pressure = float(actual_pressure)
    lower = math.floor(pressure)
    return int(lower if pressure - lower <= 0.5 else lower + 1)


def expected_premixing_left_volume(volume_step_ml, step_volume_ml):
    if pd.isna(volume_step_ml):
        return np.nan
    return 2 * float(volume_step_ml) - float(step_volume_ml)


def premixing_recipe_pressure_step(actual_pressure, pressure_step_bar, initial_pressure_bar=None, max_pressure_bar=PREMIXING_MAX_PRESSURE_BAR):
    if pd.isna(actual_pressure):
        return np.nan
    pressure = float(actual_pressure)
    if pressure <= 0:
        return 0.0
    step = float(pressure_step_bar)
    if step <= 0:
        raise ValueError("Premixing pressure step must be greater than 0 bar.")
    base = float(initial_pressure_bar) if initial_pressure_bar is not None else step
    cap = float(max_pressure_bar) if max_pressure_bar is not None else PREMIXING_MAX_PRESSURE_BAR
    step_index = max(0, int(math.floor((pressure - base + step / 2.0) / step)))
    return float(min(base + step_index * step, cap))


# =============================================================================
# PRESENT PREMIXING CALCULATIONS ("Premixing Engineering Analysis" TAB)
# =============================================================================

def prepare_premixing_engineering_data(premixing_data):
    if premixing_data.empty:
        return pd.DataFrame()
    data = premixing_data.copy()
    if "Run Number" not in data.columns:
        data["Run Number"] = 1
    data["Run Number"] = pd.to_numeric(data["Run Number"], errors="coerce").fillna(1).astype(int)
    for col in [
        "Current Cycle", "Loadcell Left (bar)", "Loadcell Right (bar)",
        "Servo Position Left (mm)", "Servo Position Right (mm)",
        "Servo Speed Left (mm/s)", "Servo Speed Right (mm/s)",
    ]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.sort_values(["Extruder", "Run Number", "Source Page", "Source Line"], kind="stable").reset_index(drop=True)
    data["Elapsed Time (min)"] = data.groupby(["Extruder", "Run Number"])["Date & Time"].transform(
        lambda v: (v - v.min()).dt.total_seconds() / 60
    )
    data["Direction"] = [
        premixing_movement_direction(l, r)
        for l, r in zip(data["Servo Speed Left (mm/s)"], data["Servo Speed Right (mm/s)"])
    ]
    context = data["Step Name"].fillna("").astype(str).str.casefold().str.contains(r"premix|accumulator|void reduction", regex=True)
    data.loc[~context, "Direction"] = ""

    all_ids = []
    for _, group in data.groupby(["Extruder", "Run Number"], sort=False):
        block_id, prior_dir, active = 0, "", False
        for d in group["Direction"]:
            if d:
                if not active or d != prior_dir:
                    block_id += 1
                all_ids.append(block_id)
                active, prior_dir = True, d
            else:
                all_ids.append(pd.NA)
                active, prior_dir = False, ""
    data["Directional Block ID"] = pd.array(all_ids, dtype="Int64")
    return data


def summarize_premixing_directional_blocks(prepared_data):
    columns = [
        "Extruder", "Run Number", "Directional Block ID", "Logged Cycle", "Direction",
        "Start Date & Time", "End Date & Time", "Duration (s)",
        "Start Source Page", "End Source Page", "Start Source Line", "End Source Line",
        "Left Start Position (mm)", "Left End Position (mm)",
        "Right Start Position (mm)", "Right End Position (mm)",
        "Left Movement (mm)", "Right Movement (mm)",
        "Left Volume (mL)", "Right Volume (mL)",
        "Pushed Volume (mL)", "Received Volume (mL)",
        "Volume Difference (mL)", "Average Actual Speed (mL/min)",
        "Maximum Push Pressure (bar)", "Maximum Receiving Pressure (bar)",
    ]
    if prepared_data.empty:
        return pd.DataFrame(columns=columns)

    output = []
    for (extruder, run_number), run_data in prepared_data.groupby(["Extruder", "Run Number"], sort=True):
        moving = run_data.dropna(subset=["Directional Block ID"])
        for block_id, group in moving.groupby("Directional Block ID", sort=True):
            group = group.sort_values(["Source Page", "Source Line"], kind="stable")
            direction = group["Direction"].iloc[0]
            first_index = group.index[0]
            prev_idx = run_data.index[run_data.index < first_index]
            start = run_data.loc[prev_idx[-1]] if len(prev_idx) else group.iloc[0]
            end = group.iloc[-1]
            left_delta = float(end["Servo Position Left (mm)"] - start["Servo Position Left (mm)"])
            right_delta = float(end["Servo Position Right (mm)"] - start["Servo Position Right (mm)"])
            left_vol = abs(left_delta) * PREMIXING_VOLUME_PER_MM_ML
            right_vol = abs(right_delta) * PREMIXING_VOLUME_PER_MM_ML
            if direction == "L-to-R":
                pushed, received = left_vol, right_vol
                max_push, max_recv = group["Loadcell Left (bar)"].max(), group["Loadcell Right (bar)"].max()
            else:
                pushed, received = right_vol, left_vol
                max_push, max_recv = group["Loadcell Right (bar)"].max(), group["Loadcell Left (bar)"].max()
            duration = (end["Date & Time"] - start["Date & Time"]).total_seconds()
            cycles = group["Current Cycle"].dropna()
            logged_cycle = int(cycles.mode().iloc[0]) if not cycles.empty else pd.NA
            output.append({
                "Extruder": int(extruder), "Run Number": int(run_number),
                "Directional Block ID": int(block_id), "Logged Cycle": logged_cycle,
                "Direction": direction, "Start Date & Time": start["Date & Time"],
                "End Date & Time": end["Date & Time"], "Duration (s)": duration,
                "Start Source Page": int(group["Source Page"].iloc[0]),
                "End Source Page": int(group["Source Page"].iloc[-1]),
                "Start Source Line": int(group["Source Line"].iloc[0]),
                "End Source Line": int(group["Source Line"].iloc[-1]),
                "Left Start Position (mm)": start["Servo Position Left (mm)"],
                "Left End Position (mm)": end["Servo Position Left (mm)"],
                "Right Start Position (mm)": start["Servo Position Right (mm)"],
                "Right End Position (mm)": end["Servo Position Right (mm)"],
                "Left Movement (mm)": left_delta, "Right Movement (mm)": right_delta,
                "Left Volume (mL)": left_vol, "Right Volume (mL)": right_vol,
                "Pushed Volume (mL)": pushed, "Received Volume (mL)": received,
                "Volume Difference (mL)": abs(pushed - received),
                "Average Actual Speed (mL/min)": pushed / duration * 60 if duration > 0 else np.nan,
                "Maximum Push Pressure (bar)": max_push, "Maximum Receiving Pressure (bar)": max_recv,
            })
    return pd.DataFrame(output, columns=columns)


def pair_premixing_bidirectional_attempts(directional):
    columns = [
        "Extruder", "Run Number", "Bidirectional Attempt ID", "Pairing Status",
        "Start Date & Time", "End Date & Time",
        "First Direction", "Second Direction", "First Block ID", "Second Block ID",
        "Logged Cycle First", "Logged Cycle Second", "Actual Logged Cycle",
        "L-to-R Pushed Volume (mL)", "R-to-L Pushed Volume (mL)",
        "Representative Achieved Volume (mL)",
        "L-to-R Maximum Push Pressure (bar)", "R-to-L Maximum Push Pressure (bar)",
        "Maximum Actual Pressure (bar)",
        "L-to-R Average Speed (mL/min)", "R-to-L Average Speed (mL/min)",
    ]
    if directional.empty:
        return pd.DataFrame(columns=columns)

    output = []
    for (extruder, run_number), group in directional.groupby(["Extruder", "Run Number"], sort=True):
        data = group.sort_values("Start Date & Time", kind="stable").reset_index(drop=True)
        used, attempt_id = set(), 0
        for i in range(len(data)):
            if i in used:
                continue
            first = data.iloc[i]
            candidates = []
            for j in range(i + 1, min(i + 4, len(data))):
                if j in used or data.iloc[j]["Direction"] == first["Direction"]:
                    continue
                second = data.iloc[j]
                same_cycle = (
                    pd.notna(first["Logged Cycle"]) and pd.notna(second["Logged Cycle"])
                    and int(first["Logged Cycle"]) == int(second["Logged Cycle"])
                )
                candidates.append((0 if same_cycle else 1, j, second))
            if not candidates:
                continue
            _, j, second = sorted(candidates, key=lambda item: (item[0], item[1]))[0]
            used.update({i, j})
            attempt_id += 1
            blocks = {first["Direction"]: first, second["Direction"]: second}
            ltr, rtl = blocks["L-to-R"], blocks["R-to-L"]
            same_cycle = (
                pd.notna(first["Logged Cycle"]) and pd.notna(second["Logged Cycle"])
                and int(first["Logged Cycle"]) == int(second["Logged Cycle"])
            )
            actual_cycle = (
                int(first["Logged Cycle"]) if pd.notna(first["Logged Cycle"])
                else int(second["Logged Cycle"]) if pd.notna(second["Logged Cycle"]) else pd.NA
            )
            output.append({
                "Extruder": int(extruder), "Run Number": int(run_number),
                "Bidirectional Attempt ID": attempt_id,
                "Pairing Status": "Same logged cycle" if same_cycle else "Nearest opposite block - review",
                "Start Date & Time": min(first["Start Date & Time"], second["Start Date & Time"]),
                "End Date & Time": max(first["End Date & Time"], second["End Date & Time"]),
                "First Direction": first["Direction"], "Second Direction": second["Direction"],
                "First Block ID": int(first["Directional Block ID"]), "Second Block ID": int(second["Directional Block ID"]),
                "Logged Cycle First": first["Logged Cycle"], "Logged Cycle Second": second["Logged Cycle"],
                "Actual Logged Cycle": actual_cycle,
                "L-to-R Pushed Volume (mL)": ltr["Pushed Volume (mL)"],
                "R-to-L Pushed Volume (mL)": rtl["Pushed Volume (mL)"],
                "Representative Achieved Volume (mL)": _nan_safe_min(ltr["Pushed Volume (mL)"], rtl["Pushed Volume (mL)"]),
                "L-to-R Maximum Push Pressure (bar)": ltr["Maximum Push Pressure (bar)"],
                "R-to-L Maximum Push Pressure (bar)": rtl["Maximum Push Pressure (bar)"],
                "Maximum Actual Pressure (bar)": _nan_safe_max(ltr["Maximum Push Pressure (bar)"], rtl["Maximum Push Pressure (bar)"]),
                "L-to-R Average Speed (mL/min)": ltr["Average Actual Speed (mL/min)"],
                "R-to-L Average Speed (mL/min)": rtl["Average Actual Speed (mL/min)"],
            })
    return pd.DataFrame(output, columns=columns)


def reverse_predict_premixing_volume_step(
    paired_attempts,
    step_volume_ml=PREMIXING_VOLUME_STEP_ML,
    pressure_step_bar=PREMIXING_PRESSURE_STEP_BAR,
    repeat_cycles=PREMIXING_REPEAT_CYCLES,
):
    if paired_attempts.empty:
        return pd.DataFrame()
    step_volume_ml, pressure_step_bar, repeat_cycles = float(step_volume_ml), float(pressure_step_bar), int(repeat_cycles)
    if step_volume_ml <= 0 or pressure_step_bar <= 0 or repeat_cycles < 1:
        raise ValueError("Invalid Premixing parameters.")

    output = []
    for _, attempts in paired_attempts.groupby(["Extruder", "Run Number"], sort=True):
        vol_num, vol_size = 1, round(step_volume_ml, 4)
        highest_norm_p, est_recipe_p, prev_cycle = float(pressure_step_bar), float(pressure_step_bar), None

        for attempt_number, (_, row) in enumerate(attempts.sort_values("Start Date & Time", kind="stable").iterrows(), start=1):
            curr_cycle = int(row["Actual Logged Cycle"]) if pd.notna(row["Actual Logged Cycle"]) else None
            actual_p = pd.to_numeric(row["Maximum Actual Pressure (bar)"], errors="coerce")
            norm_p = normalize_premixing_pressure(actual_p)
            prev_highest = highest_norm_p
            p_inc = pd.notna(norm_p) and norm_p > prev_highest
            inferred_p = premixing_recipe_pressure_step(actual_p, pressure_step_bar)
            if pd.notna(inferred_p):
                est_recipe_p = max(est_recipe_p, inferred_p)

            actual_lv = pd.to_numeric(row["L-to-R Pushed Volume (mL)"], errors="coerce")
            eval_target = round(expected_premixing_left_volume(vol_size, step_volume_ml), 4)
            within_target = pd.notna(actual_lv) and pd.notna(eval_target) and actual_lv <= eval_target + 1.0

            if attempt_number == 1:
                rule = "Initial volume step"
            elif curr_cycle is not None and prev_cycle is not None and curr_cycle > prev_cycle:
                rule = "Same volume step: higher cycle repeat attempt"
            elif prev_cycle == repeat_cycles and curr_cycle == 1:
                if p_inc:
                    rule = f"Same volume step: Cycle {repeat_cycles} to 1 pressure increase"
                elif within_target:
                    rule = "Same volume step: L-to-R pushed volume <= target volume + 1"
                else:
                    vol_num += 1
                    vol_size = round(vol_num * step_volume_ml, 4)
                    rule = f"Advanced by {step_volume_ml:g} mL: no pressure increase and L-to-R pushed volume > target volume + 1"
            elif curr_cycle == 1:
                vol_num += 1
                vol_size = round(vol_num * step_volume_ml, 4)
                rule = f"Advanced by {step_volume_ml:g} mL: Cycle 1 did not increase"
            else:
                rule = "Same volume step: cycle sequence review"

            final_exp_lv = round(expected_premixing_left_volume(vol_size, step_volume_ml), 4)
            final_diff = actual_lv - final_exp_lv if pd.notna(actual_lv) and pd.notna(final_exp_lv) else np.nan
            if pd.notna(norm_p):
                highest_norm_p = max(highest_norm_p, norm_p)

            output.append({
                **row.to_dict(),
                "Attempt Number": attempt_number, "Previous Logged Cycle": prev_cycle,
                "Volume step size (mL)": vol_size, "Volume Step Number": vol_num,
                "Selected Premixing Step Volume (mL)": step_volume_ml,
                "Selected Pressure Step (bar)": pressure_step_bar,
                "Selected Repeat Cycles": repeat_cycles,
                "Volume Step Rule": rule, "Actual Maximum Pressure (bar)": actual_p,
                "Normalized Maximum Pressure (bar)": norm_p, "Pressure Step (bar)": est_recipe_p,
                "Previous Highest Normalized Pressure (bar)": prev_highest,
                "Highest Normalized Pressure Seen (bar)": highest_norm_p,
                "Pressure Increased": "Yes" if p_inc else "No",
                "Evaluation Target Volume (mL)": eval_target,
                "Expected Left Volume (mL)": final_exp_lv, "Actual Left Volume (mL)": actual_lv,
                "Left Volume Difference (mL)": final_diff,
                "L-to-R Pushed Volume <= Target Volume + 1": "Yes" if within_target else "No",
            })
            if curr_cycle is not None:
                prev_cycle = curr_cycle

    return pd.DataFrame(output)


# =============================================================================
# UPDATED PREMIXING CALCULATIONS (APPENDIX E 028500-SDS-06 PLC STATE MACHINE)
# =============================================================================

def prepare_premixing_engineering_data_updated(premixing_data):
    """Isolate explicit Step 35 (L-to-R) and Step 65 (R-to-L) strokes per run."""
    if premixing_data.empty:
        return pd.DataFrame()
    data = premixing_data.copy()
    if "Run Number" not in data.columns:
        data["Run Number"] = 1
    data["Run Number"] = pd.to_numeric(data["Run Number"], errors="coerce").fillna(1).astype(int)
    for col in [
        "Current Cycle", "Loadcell Left (bar)", "Loadcell Right (bar)",
        "Servo Position Left (mm)", "Servo Position Right (mm)",
        "Servo Speed Left (mm/s)", "Servo Speed Right (mm/s)",
    ]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.sort_values(["Extruder", "Run Number", "Source Page", "Source Line"], kind="stable").reset_index(drop=True)
    data["Elapsed Time (min)"] = data.groupby(["Extruder", "Run Number"])["Date & Time"].transform(
        lambda v: (v - v.min()).dt.total_seconds() / 60
    )

    norm_step = (
        data["Step Name"].fillna("").astype(str)
        .str.replace(r"\s+", " ", regex=True).str.strip().str.casefold()
    )
    # Exclude non-movement steps (Step 0/4/10/20/30/40/50/60/70/80/90/100/110/120/129/130/199/200).
    excluded_step = norm_step.str.contains(
        r"move\s+to\s+start|start\s+premix|calculate\s+positions|stop\s+accumulators|"
        r"void\s+reduction|check\s+if|check\s+recipe|set\s+message|operator:|"
        r"premix(?:ing)?\s+done|premix\s+completed|error",
        regex=True,
    )
    explicit_ltr = norm_step.str.contains(r"premix\s+to\s+accumulator\s+right", regex=True) & ~excluded_step
    explicit_rtl = norm_step.str.contains(r"premix\s+to\s+accumulator\s+left", regex=True) & ~excluded_step

    directions = np.full(len(data), "", dtype=object)
    if (explicit_ltr | explicit_rtl).any():
        directions[explicit_ltr.to_numpy()] = "L-to-R"
        directions[explicit_rtl.to_numpy()] = "R-to-L"
    else:
        speed_dirs = np.array([
            premixing_movement_direction(l, r)
            for l, r in zip(data["Servo Speed Left (mm/s)"], data["Servo Speed Right (mm/s)"])
        ], dtype=object)
        valid_context = norm_step.str.contains(r"premix|accumulator", regex=True) & ~excluded_step
        directions[valid_context.to_numpy()] = speed_dirs[valid_context.to_numpy()]

    directions[excluded_step.to_numpy()] = ""
    data["Direction"] = directions

    all_ids = []
    for _, group in data.groupby(["Extruder", "Run Number"], sort=False):
        block_id, prior_dir, active = 0, "", False
        for d in group["Direction"]:
            if d:
                if not active or d != prior_dir:
                    block_id += 1
                all_ids.append(block_id)
                active, prior_dir = True, d
            else:
                all_ids.append(pd.NA)
                active, prior_dir = False, ""
    data["Directional Block ID"] = pd.array(all_ids, dtype="Int64")
    return data


def summarize_premixing_directional_blocks_updated(prepared_data):
    """Summarize directional Premixing strokes, filtering < 0.5 mL micro-jitter."""
    columns = [
        "Extruder", "Run Number", "Directional Block ID", "Logged Cycle", "Direction",
        "Start Date & Time", "End Date & Time", "Duration (s)",
        "Start Source Page", "End Source Page", "Start Source Line", "End Source Line",
        "Left Start Position (mm)", "Left End Position (mm)",
        "Right Start Position (mm)", "Right End Position (mm)",
        "Left Movement (mm)", "Right Movement (mm)",
        "Left Volume (mL)", "Right Volume (mL)",
        "Pushed Volume (mL)", "Received Volume (mL)",
        "Volume Difference (mL)", "Average Actual Speed (mL/min)",
        "Maximum Push Pressure (bar)", "Maximum Receiving Pressure (bar)",
    ]
    if prepared_data.empty:
        return pd.DataFrame(columns=columns)

    output = []
    for (extruder, run_number), run_data in prepared_data.groupby(["Extruder", "Run Number"], sort=True):
        moving = run_data.dropna(subset=["Directional Block ID"])
        clean_block_id = 0
        for _, group in moving.groupby("Directional Block ID", sort=True):
            group = group.sort_values(["Source Page", "Source Line"], kind="stable")
            direction = group["Direction"].iloc[0]
            first_index = group.index[0]
            prev_idx = run_data.index[run_data.index < first_index]
            start = run_data.loc[prev_idx[-1]] if len(prev_idx) else group.iloc[0]
            end = group.iloc[-1]

            left_delta = float(end["Servo Position Left (mm)"] - start["Servo Position Left (mm)"])
            right_delta = float(end["Servo Position Right (mm)"] - start["Servo Position Right (mm)"])
            left_vol = abs(left_delta) * PREMIXING_VOLUME_PER_MM_ML if pd.notna(left_delta) else np.nan
            right_vol = abs(right_delta) * PREMIXING_VOLUME_PER_MM_ML if pd.notna(right_delta) else np.nan

            if direction == "L-to-R":
                pushed, received = left_vol, right_vol
                max_push = group["Loadcell Left (bar)"].max(skipna=True)
                max_recv = group["Loadcell Right (bar)"].max(skipna=True)
            else:
                pushed, received = right_vol, left_vol
                max_push = group["Loadcell Right (bar)"].max(skipna=True)
                max_recv = group["Loadcell Left (bar)"].max(skipna=True)

            max_vol = _nan_safe_max(pushed, received)
            if pd.notna(max_vol) and max_vol < PREMIXING_MIN_BLOCK_VOLUME_ML:
                continue

            clean_block_id += 1
            duration = (end["Date & Time"] - start["Date & Time"]).total_seconds()
            cycles = group["Current Cycle"].dropna()
            logged_cycle = int(cycles.mode().iloc[0]) if not cycles.empty else pd.NA
            vol_diff = abs(pushed - received) if pd.notna(pushed) and pd.notna(received) else np.nan
            output.append({
                "Extruder": int(extruder), "Run Number": int(run_number),
                "Directional Block ID": clean_block_id, "Logged Cycle": logged_cycle,
                "Direction": direction, "Start Date & Time": start["Date & Time"],
                "End Date & Time": end["Date & Time"], "Duration (s)": duration,
                "Start Source Page": int(group["Source Page"].iloc[0]),
                "End Source Page": int(group["Source Page"].iloc[-1]),
                "Start Source Line": int(group["Source Line"].iloc[0]),
                "End Source Line": int(group["Source Line"].iloc[-1]),
                "Left Start Position (mm)": start["Servo Position Left (mm)"],
                "Left End Position (mm)": end["Servo Position Left (mm)"],
                "Right Start Position (mm)": start["Servo Position Right (mm)"],
                "Right End Position (mm)": end["Servo Position Right (mm)"],
                "Left Movement (mm)": left_delta, "Right Movement (mm)": right_delta,
                "Left Volume (mL)": left_vol, "Right Volume (mL)": right_vol,
                "Pushed Volume (mL)": pushed, "Received Volume (mL)": received,
                "Volume Difference (mL)": vol_diff,
                "Average Actual Speed (mL/min)": pushed / duration * 60 if pd.notna(pushed) and duration > 0 else np.nan,
                "Maximum Push Pressure (bar)": max_push, "Maximum Receiving Pressure (bar)": max_recv,
            })
    return pd.DataFrame(output, columns=columns)


def pair_premixing_bidirectional_attempts_updated(directional):
    """Pair Step 35 (L-to-R) with its following Step 65 (R-to-L) within each run."""
    columns = [
        "Extruder", "Run Number", "Bidirectional Attempt ID", "Pairing Status",
        "Start Date & Time", "End Date & Time",
        "First Direction", "Second Direction", "First Block ID", "Second Block ID",
        "First Start Source Page", "First Start Source Line",
        "Logged Cycle First", "Logged Cycle Second", "Actual Logged Cycle",
        "L-to-R Pushed Volume (mL)", "R-to-L Pushed Volume (mL)",
        "Representative Achieved Volume (mL)",
        "L-to-R Maximum Push Pressure (bar)", "R-to-L Maximum Push Pressure (bar)",
        "Maximum Actual Pressure (bar)",
        "L-to-R Average Speed (mL/min)", "R-to-L Average Speed (mL/min)",
    ]
    if directional.empty:
        return pd.DataFrame(columns=columns)

    output = []
    for (extruder, run_number), group in directional.groupby(["Extruder", "Run Number"], sort=True):
        data = group.sort_values(["Start Source Page", "Start Source Line", "Start Date & Time"], kind="stable").reset_index(drop=True)
        enforce_ltr_first = (data["Direction"] == "L-to-R").any()
        used, attempt_id = set(), 0

        for i in range(len(data)):
            if i in used:
                continue
            first = data.iloc[i]
            if enforce_ltr_first and first["Direction"] != "L-to-R":
                continue

            candidates = []
            for j in range(i + 1, min(i + 4, len(data))):
                if j in used or data.iloc[j]["Direction"] == first["Direction"]:
                    continue
                second = data.iloc[j]
                same_cycle = (
                    pd.notna(first["Logged Cycle"]) and pd.notna(second["Logged Cycle"])
                    and int(first["Logged Cycle"]) == int(second["Logged Cycle"])
                )
                candidates.append((0 if same_cycle else 1, j, second))
            if not candidates:
                continue

            _, j, second = sorted(candidates, key=lambda item: (item[0], item[1]))[0]
            used.update({i, j})
            attempt_id += 1
            blocks = {first["Direction"]: first, second["Direction"]: second}
            ltr, rtl = blocks["L-to-R"], blocks["R-to-L"]
            same_cycle = (
                pd.notna(first["Logged Cycle"]) and pd.notna(second["Logged Cycle"])
                and int(first["Logged Cycle"]) == int(second["Logged Cycle"])
            )
            actual_cycle = (
                int(first["Logged Cycle"]) if pd.notna(first["Logged Cycle"])
                else int(second["Logged Cycle"]) if pd.notna(second["Logged Cycle"]) else pd.NA
            )
            output.append({
                "Extruder": int(extruder), "Run Number": int(run_number),
                "Bidirectional Attempt ID": attempt_id,
                "Pairing Status": "Same logged cycle" if same_cycle else "Nearest opposite block - review",
                "Start Date & Time": min(first["Start Date & Time"], second["Start Date & Time"]),
                "End Date & Time": max(first["End Date & Time"], second["End Date & Time"]),
                "First Direction": first["Direction"], "Second Direction": second["Direction"],
                "First Block ID": int(first["Directional Block ID"]), "Second Block ID": int(second["Directional Block ID"]),
                "First Start Source Page": int(first["Start Source Page"]),
                "First Start Source Line": int(first["Start Source Line"]),
                "Logged Cycle First": first["Logged Cycle"], "Logged Cycle Second": second["Logged Cycle"],
                "Actual Logged Cycle": actual_cycle,
                "L-to-R Pushed Volume (mL)": ltr["Pushed Volume (mL)"],
                "R-to-L Pushed Volume (mL)": rtl["Pushed Volume (mL)"],
                "Representative Achieved Volume (mL)": _nan_safe_min(ltr["Pushed Volume (mL)"], rtl["Pushed Volume (mL)"]),
                "L-to-R Maximum Push Pressure (bar)": ltr["Maximum Push Pressure (bar)"],
                "R-to-L Maximum Push Pressure (bar)": rtl["Maximum Push Pressure (bar)"],
                "Maximum Actual Pressure (bar)": _nan_safe_max(ltr["Maximum Push Pressure (bar)"], rtl["Maximum Push Pressure (bar)"]),
                "L-to-R Average Speed (mL/min)": ltr["Average Actual Speed (mL/min)"],
                "R-to-L Average Speed (mL/min)": rtl["Average Actual Speed (mL/min)"],
            })
    return pd.DataFrame(output, columns=columns)


def attach_premixing_plc_step_flags(paired_attempts, prepared_data):
    """Tag each paired attempt with Appendix E PLC branch markers by exact (Page, Line) order."""
    flag_cols = ["Step 40 Logged", "Step 70 Logged", "Step 100 Logged", "Step 110 Logged"]
    if paired_attempts.empty:
        return paired_attempts.copy()
    result = paired_attempts.copy()
    for col in flag_cols:
        result[col] = False
    if prepared_data.empty:
        return result

    work = prepared_data.copy()
    work["Normalized Step"] = (
        work["Step Name"].fillna("").astype(str)
        .str.replace(r"\s+", " ", regex=True).str.strip().str.casefold()
    )
    work["Log Order Key"] = work["Source Page"].astype(int) * 100000 + work["Source Line"].astype(int)

    p_step40 = r"stop\s+accumulators.*premixing\s+pressure\s+reached|premixing\s+pressure\s+reached"
    p_step70 = r"stop\s+accumulators.*void\s+reduction\s+pressure\s+reached|void\s+reduction\s+pressure\s+reached"
    p_step100 = r"check\s+if\s+steps\s+are\s+done"
    p_step110 = r"check\s+if\s+end\s+positions\s+are\s+reached"

    for (extruder, run_number), attempt_group in result.groupby(["Extruder", "Run Number"], sort=True):
        run_log = work[work["Extruder"].eq(extruder) & work["Run Number"].eq(run_number)].sort_values("Log Order Key", kind="stable")
        if run_log.empty:
            continue
        log_keys = run_log["Log Order Key"].to_numpy()

        ordered_idx = attempt_group.sort_values(
            ["First Start Source Page", "First Start Source Line", "Bidirectional Attempt ID"], kind="stable"
        ).index.tolist()

        for pos, row_idx in enumerate(ordered_idx):
            start_key = int(result.loc[row_idx, "First Start Source Page"]) * 100000 + int(result.loc[row_idx, "First Start Source Line"])
            if pos + 1 < len(ordered_idx):
                next_idx = ordered_idx[pos + 1]
                end_key = int(result.loc[next_idx, "First Start Source Page"]) * 100000 + int(result.loc[next_idx, "First Start Source Line"])
            else:
                end_key = int(log_keys[-1]) + 1

            lo = bisect.bisect_left(log_keys, start_key)
            hi = bisect.bisect_left(log_keys, end_key)
            window_steps = run_log.iloc[lo:hi]["Normalized Step"]
            if window_steps.empty:
                continue

            result.loc[row_idx, "Step 40 Logged"] = bool(window_steps.str.contains(p_step40, regex=True).any())
            result.loc[row_idx, "Step 70 Logged"] = bool(window_steps.str.contains(p_step70, regex=True).any())
            result.loc[row_idx, "Step 100 Logged"] = bool(window_steps.str.contains(p_step100, regex=True).any())
            result.loc[row_idx, "Step 110 Logged"] = bool(window_steps.str.contains(p_step110, regex=True).any())

    return result


def reverse_predict_premixing_volume_step_updated(
    paired_attempts,
    step_volume_ml=PREMIXING_VOLUME_STEP_ML,
    pressure_step_bar=PREMIXING_PRESSURE_STEP_BAR,
    repeat_cycles=PREMIXING_REPEAT_CYCLES,
    profiles_by_run=None,
    initial_pressure_bar=None,
    max_pressure_bar=PREMIXING_MAX_PRESSURE_BAR,
):
    """Appendix E (028500-SDS-06) exact PLC state-machine volume & pressure prediction.

    Step 0:  Actual set volume = dV, Actual set pressure = dP, CurrentCycle = 1
    Step 30: L-to-R target displacement = 1 * Actual set volume
    Step 60: R-to-L target displacement = 2 * Actual set volume
    Step 90: Both positions reached -> Step 110 (Volume += dV, Cycle = 1)
             Else                   -> Step 100 (Cycle += 1; if > RepeatCycle: Pressure += dP, Cycle = 1)
    """
    if paired_attempts.empty:
        return pd.DataFrame()

    profiles_by_run = profiles_by_run or {}
    output = []

    for (extruder, run_number), attempts in paired_attempts.groupby(["Extruder", "Run Number"], sort=True):
        run_profile = profiles_by_run.get((int(extruder), int(run_number)))
        run_vol_step = float(run_profile["volume_step_ml"] if run_profile else step_volume_ml)
        run_press_step = float(run_profile["pressure_step_bar"] if run_profile else pressure_step_bar)
        run_repeats = int(run_profile["repeat_cycles"] if run_profile else repeat_cycles)
        run_init_press = run_profile.get("initial_pressure_bar") if run_profile else initial_pressure_bar
        run_max_press = float((run_profile.get("max_pressure_bar") if run_profile else max_pressure_bar) or PREMIXING_MAX_PRESSURE_BAR)
        if run_vol_step <= 0 or run_press_step <= 0 or run_repeats < 1:
            raise ValueError(f"Invalid Premixing recipe parameters for Extruder {extruder} Run {run_number}.")

        ordered = attempts.sort_values(
            ["First Start Source Page", "First Start Source Line", "Bidirectional Attempt ID"], kind="stable"
        ).reset_index(drop=True)

        valid_cycles = pd.to_numeric(ordered["Actual Logged Cycle"], errors="coerce").dropna().astype(int)
        cycle_base = 0 if (not valid_cycles.empty and int(valid_cycles.min()) == 0) else 1
        repeat_limit = (
            run_repeats if cycle_base == 1
            else (run_repeats if (not valid_cycles.empty and int(valid_cycles.max()) >= run_repeats) else max(0, run_repeats - 1))
        )

        vol_tol_ltr = max(1.5, 0.10 * run_vol_step)
        vol_tol_rtl = max(2.5, 0.15 * run_vol_step)
        press_overshoot_tol = max(3.0, 0.30 * run_press_step)
        press_hit_tol = max(2.0, 0.20 * run_press_step)

        # Step 0 initialization
        volume_step_number = 1
        volume_step_size = round(run_vol_step, 4)
        current_pressure_step = float(run_init_press) if run_init_press is not None else float(run_press_step)

        prev_state = None
        for idx in range(len(ordered)):
            row = ordered.iloc[idx]
            attempt_number = idx + 1
            current_cycle = int(row["Actual Logged Cycle"]) if pd.notna(row["Actual Logged Cycle"]) else None
            actual_pressure = pd.to_numeric(row["Maximum Actual Pressure (bar)"], errors="coerce")
            actual_ltr = pd.to_numeric(row["L-to-R Pushed Volume (mL)"], errors="coerce")
            actual_rtl = pd.to_numeric(row["R-to-L Pushed Volume (mL)"], errors="coerce")

            step40 = bool(row.get("Step 40 Logged", False))
            step70 = bool(row.get("Step 70 Logged", False))
            step100 = bool(row.get("Step 100 Logged", False))
            step110 = bool(row.get("Step 110 Logged", False))

            pressure_stepped_up, volume_stepped_up = False, False
            previous_cycle = prev_state["cycle"] if prev_state else None
            decision_source = "Initial (Step 0)"

            if attempt_number == 1:
                rule = (
                    f"Step 0: Actual set volume = {volume_step_size:g} mL, "
                    f"Actual set pressure = {current_pressure_step:g} bar, Cycle = {cycle_base}"
                )
            else:
                prev_v = prev_state["volume_step_size"]
                prev_p = prev_state["pressure_step"]
                prev_ltr = prev_state["ltr_vol"]
                prev_rtl = prev_state["rtl_vol"]
                prev_max_p = prev_state["max_pressure"]
                prev_step40, prev_step70 = prev_state["step40"], prev_state["step70"]
                prev_step100, prev_step110 = prev_state["step100"], prev_state["step110"]
                prev_pressure_stopped = prev_step40 or prev_step70

                cycle_incremented = current_cycle is not None and previous_cycle is not None and current_cycle > previous_cycle
                cycle_reset = current_cycle is not None and previous_cycle is not None and current_cycle == cycle_base and previous_cycle >= cycle_base

                # Priority 1: Explicit Step 110 logged -> Volume += dV
                if prev_step110 and not prev_step100:
                    volume_step_number += 1
                    volume_step_size = round(volume_step_number * run_vol_step, 4)
                    volume_stepped_up = True
                    decision_source = "PLC Step 110"
                    rule = f"Step 110 logged: Volume +{run_vol_step:g} mL -> {volume_step_size:g} mL; pressure unchanged ({current_pressure_step:g} bar)"

                # Priority 2: Explicit Step 100 or Step 40/70 pressure-stop logged
                elif prev_step100 or prev_pressure_stopped:
                    stop_tag = (
                        "Step 100" if prev_step100
                        else ("Step 40/70" if (prev_step40 and prev_step70) else ("Step 40" if prev_step40 else "Step 70"))
                    )
                    decision_source = f"PLC {stop_tag}"
                    if cycle_incremented:
                        rule = f"{stop_tag} logged (Repeat): Cycle {previous_cycle} -> {current_cycle}; volume and pressure unchanged"
                    elif cycle_reset:
                        current_pressure_step = min(round(current_pressure_step + run_press_step, 4), run_max_press)
                        pressure_stepped_up = True
                        rule = f"{stop_tag} logged (Step 100 ELSE): Cycle {previous_cycle} -> {current_cycle}; Pressure +{run_press_step:g} bar -> {current_pressure_step:g} bar"
                    else:
                        rule = f"{stop_tag} logged: volume and pressure unchanged"

                # Priority 3: Telemetry fallback when fast PLC steps were not sampled
                else:
                    decision_source = "Cycle/Telemetry Fallback"
                    expected_prev_ltr, expected_prev_rtl = prev_v, 2.0 * prev_v
                    ltr_reached = pd.notna(prev_ltr) and prev_ltr >= (expected_prev_ltr - vol_tol_ltr)
                    rtl_reached = pd.notna(prev_rtl) and prev_rtl >= (expected_prev_rtl - vol_tol_rtl)
                    prev_positions_reached = (
                        bool(ltr_reached and rtl_reached) if (pd.notna(prev_ltr) and pd.notna(prev_rtl))
                        else (bool(rtl_reached) if pd.notna(prev_rtl) else None)
                    )
                    prev_hit_pressure = pd.notna(prev_max_p) and prev_max_p >= (prev_p - press_hit_tol)
                    curr_exceeds_pressure_cap = pd.notna(actual_pressure) and prev_p < run_max_press and actual_pressure > (prev_p + press_overshoot_tol)
                    curr_exceeds_old_volume = (
                        (pd.notna(actual_ltr) and actual_ltr > (expected_prev_ltr + vol_tol_ltr))
                        or (pd.notna(actual_rtl) and actual_rtl > (expected_prev_rtl + vol_tol_rtl))
                    )

                    if cycle_incremented:
                        rule = f"Step 100 (Repeat): Cycle {previous_cycle} -> {current_cycle}; volume and pressure unchanged"
                    elif cycle_reset and previous_cycle < repeat_limit:
                        volume_step_number += 1
                        volume_step_size = round(volume_step_number * run_vol_step, 4)
                        volume_stepped_up = True
                        rule = f"Step 110 (Volume +{run_vol_step:g} mL -> {volume_step_size:g} mL): Cycle {previous_cycle} -> {current_cycle} before repeat limit ({repeat_limit})"
                    elif cycle_reset and previous_cycle >= repeat_limit:
                        if curr_exceeds_pressure_cap and not curr_exceeds_old_volume:
                            take_step_100_else, reason = True, f"next pressure {actual_pressure:.1f} bar > prior {prev_p:g} bar"
                        elif curr_exceeds_old_volume and not curr_exceeds_pressure_cap:
                            take_step_100_else, reason = False, f"next stroke exceeded prior 1xV/2xV ({expected_prev_ltr:g}/{expected_prev_rtl:g} mL)"
                        elif prev_positions_reached is True:
                            take_step_100_else, reason = False, f"prior L-to-R ({prev_ltr:.1f} mL) & R-to-L ({prev_rtl:.1f} mL) reached 1xV/2xV"
                        elif not prev_hit_pressure and pd.notna(prev_max_p):
                            take_step_100_else, reason = False, f"prior pressure ({prev_max_p:.1f} bar) below setpoint ({prev_p:g} bar)"
                        else:
                            take_step_100_else, reason = True, f"prior positions not reached at repeat limit ({repeat_limit})"

                        if take_step_100_else:
                            current_pressure_step = min(round(current_pressure_step + run_press_step, 4), run_max_press)
                            pressure_stepped_up = True
                            rule = f"Step 100 ELSE (Pressure +{run_press_step:g} bar -> {current_pressure_step:g} bar): {reason}"
                        else:
                            volume_step_number += 1
                            volume_step_size = round(volume_step_number * run_vol_step, 4)
                            volume_stepped_up = True
                            rule = f"Step 110 (Volume +{run_vol_step:g} mL -> {volume_step_size:g} mL): {reason}"
                    else:
                        if curr_exceeds_pressure_cap and not curr_exceeds_old_volume:
                            current_pressure_step = min(round(current_pressure_step + run_press_step, 4), run_max_press)
                            pressure_stepped_up = True
                            rule = "Step 100 ELSE (Fallback - pressure exceeded prior setpoint)"
                        elif prev_positions_reached is True or curr_exceeds_old_volume:
                            volume_step_number += 1
                            volume_step_size = round(volume_step_number * run_vol_step, 4)
                            volume_stepped_up = True
                            rule = "Step 110 (Fallback - prior 1xV/2xV reached)"
                        else:
                            rule = "Same volume and pressure step (cycle sequence review)"

            expected_ltr = round(volume_step_size, 4)
            expected_rtl = round(2.0 * volume_step_size, 4)
            ltr_diff = actual_ltr - expected_ltr if pd.notna(actual_ltr) else np.nan
            rtl_diff = actual_rtl - expected_rtl if pd.notna(actual_rtl) else np.nan
            measured_set_vol = round(float(actual_rtl) / 2.0, 2) if pd.notna(actual_rtl) else (round(float(actual_ltr), 2) if pd.notna(actual_ltr) else np.nan)
            curr_positions_reached = (
                "No (Step 40/70)" if (step40 or step70)
                else "Yes (Step 110)" if step110
                else "Yes" if (pd.notna(actual_ltr) and pd.notna(actual_rtl) and actual_ltr >= expected_ltr - vol_tol_ltr and actual_rtl >= expected_rtl - vol_tol_rtl)
                else "No" if (pd.notna(actual_ltr) or pd.notna(actual_rtl))
                else "Unknown"
            )

            output.append({
                **row.to_dict(),
                "Attempt Number": attempt_number, "Previous Logged Cycle": previous_cycle,
                "Detected Cycle Base": cycle_base, "Decision Source": decision_source,
                "Volume step size (mL)": volume_step_size, "Volume Step Number": volume_step_number,
                "Measured Set Volume (R-to-L / 2, mL)": measured_set_vol,
                "Pressure Step (bar)": current_pressure_step,
                "Selected Premixing Step Volume (mL)": run_vol_step,
                "Selected Pressure Step (bar)": run_press_step,
                "Selected Repeat Cycles": run_repeats,
                "Volume Step Rule": rule,
                "Volume Stepped Up": "Yes" if volume_stepped_up else "No",
                "Pressure Stepped Up": "Yes" if pressure_stepped_up else "No",
                "Actual Maximum Pressure (bar)": actual_pressure,
                "Normalized Maximum Pressure (bar)": normalize_premixing_pressure(actual_pressure),
                "Expected L-to-R Volume (1xV, mL)": expected_ltr,
                "Actual Left Volume (mL)": actual_ltr, "Left Volume Difference (mL)": ltr_diff,
                "Expected R-to-L Volume (2xV, mL)": expected_rtl,
                "Actual R-to-L Volume (mL)": actual_rtl, "R-to-L Volume Difference (mL)": rtl_diff,
                "Positions Left + Right Reached": curr_positions_reached,
            })

            prev_state = {
                "cycle": current_cycle, "volume_step_size": volume_step_size,
                "pressure_step": current_pressure_step, "ltr_vol": actual_ltr,
                "rtl_vol": actual_rtl, "max_pressure": actual_pressure,
                "step40": step40, "step70": step70, "step100": step100, "step110": step110,
            }

    return pd.DataFrame(output)


def build_premixing_volume_step_summary(prediction):
    columns = [
        "Extruder", "Run Number", "Volume Step (mL)", "Attempts",
        "Max Loadcell Left (bar)", "Max Loadcell Right (bar)",
        "Pressure Step (bar)", "First Attempt", "Last Attempt",
    ]
    if prediction.empty:
        return pd.DataFrame(columns=columns)

    rows = []
    for (extruder, run_number, volume_step), group in prediction.groupby(
        ["Extruder", "Run Number", "Volume step size (mL)"], sort=True
    ):
        rows.append({
            "Extruder": int(extruder), "Run Number": int(run_number),
            "Volume Step (mL)": float(volume_step), "Attempts": len(group),
            "Max Loadcell Left (bar)": group["L-to-R Maximum Push Pressure (bar)"].max(),
            "Max Loadcell Right (bar)": group["R-to-L Maximum Push Pressure (bar)"].max(),
            "Pressure Step (bar)": group["Pressure Step (bar)"].max(),
            "First Attempt": group["Start Date & Time"].min(),
            "Last Attempt": group["End Date & Time"].max(),
        })
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["Extruder", "Run Number", "Volume Step (mL)"]
    ).reset_index(drop=True)


# =============================================================================
# SIDE-BY-SIDE COMPARISON (PRESENT vs. UPDATED APPENDIX E LOGIC)
# =============================================================================

def build_premixing_attempt_comparison(present_pred, updated_pred):
    columns = [
        "Extruder", "Run Number", "Start Date & Time", "Difference Type",
        "Logged Cycle (Present)", "Logged Cycle (Updated)",
        "Attempt # (Present)", "Attempt # (Updated)",
        "Volume Step (Present, mL)", "Volume Step (Updated, mL)", "Volume Diff (mL)",
        "Pressure Step (Present, bar)", "Pressure Step (Updated, bar)", "Pressure Diff (bar)",
        "Actual Max Pressure (bar)", "L-to-R Vol (Updated, mL)", "R-to-L Vol (Updated, mL)",
        "Decision Source (Updated)", "Rule (Present)", "Rule (Updated)",
    ]
    pres_empty = present_pred is None or present_pred.empty
    upd_empty = updated_pred is None or updated_pred.empty
    if pres_empty and upd_empty:
        return pd.DataFrame(columns=columns)

    keys = set()
    if not pres_empty:
        keys.update(zip(present_pred["Extruder"].astype(int), present_pred["Run Number"].astype(int)))
    if not upd_empty:
        keys.update(zip(updated_pred["Extruder"].astype(int), updated_pred["Run Number"].astype(int)))

    rows = []
    for extruder, run_number in sorted(keys):
        p_df = (
            present_pred[present_pred["Extruder"].eq(extruder) & present_pred["Run Number"].eq(run_number)]
            .sort_values(["Start Date & Time", "Attempt Number"], kind="stable").reset_index(drop=True)
            if not pres_empty else pd.DataFrame()
        )
        u_df = (
            updated_pred[updated_pred["Extruder"].eq(extruder) & updated_pred["Run Number"].eq(run_number)]
            .sort_values(["Start Date & Time", "Attempt Number"], kind="stable").reset_index(drop=True)
            if not upd_empty else pd.DataFrame()
        )

        candidates = []
        for u_idx, u_row in u_df.iterrows():
            u_start, u_end = u_row["Start Date & Time"], u_row["End Date & Time"]
            for p_idx, p_row in p_df.iterrows():
                p_start, p_end = p_row["Start Date & Time"], p_row["End Date & Time"]
                if pd.isna(u_start) or pd.isna(p_start):
                    continue
                start_diff = abs((u_start - p_start).total_seconds())
                overlaps = pd.notna(u_end) and pd.notna(p_end) and max(u_start, p_start) <= min(u_end, p_end)
                if not overlaps and start_diff > PREMIXING_COMPARE_TIME_TOL_SEC:
                    continue
                end_diff = abs((u_end - p_end).total_seconds()) if pd.notna(u_end) and pd.notna(p_end) else start_diff
                same_cycle = (
                    pd.notna(u_row["Actual Logged Cycle"]) and pd.notna(p_row["Actual Logged Cycle"])
                    and int(u_row["Actual Logged Cycle"]) == int(p_row["Actual Logged Cycle"])
                )
                candidates.append((0 if overlaps else 1, start_diff, end_diff, 0 if same_cycle else 1, u_idx, p_idx))

        candidates.sort()
        used_u, used_p, aligned_pairs = set(), set(), []
        for _, _, _, _, u_idx, p_idx in candidates:
            if u_idx in used_u or p_idx in used_p:
                continue
            used_u.add(u_idx)
            used_p.add(p_idx)
            aligned_pairs.append((p_df.iloc[p_idx], u_df.iloc[u_idx]))

        for p_idx in range(len(p_df)):
            if p_idx not in used_p:
                aligned_pairs.append((p_df.iloc[p_idx], None))
        for u_idx in range(len(u_df)):
            if u_idx not in used_u:
                aligned_pairs.append((None, u_df.iloc[u_idx]))

        run_rows = []
        for p_row, u_row in aligned_pairs:
            p_vol = p_row["Volume step size (mL)"] if p_row is not None else np.nan
            u_vol = u_row["Volume step size (mL)"] if u_row is not None else np.nan
            p_press = p_row["Pressure Step (bar)"] if p_row is not None else np.nan
            u_press = u_row["Pressure Step (bar)"] if u_row is not None else np.nan

            if p_row is None:
                diff_type = "Updated Only"
            elif u_row is None:
                diff_type = "Present Only"
            else:
                v_diff, p_diff = _values_differ(p_vol, u_vol), _values_differ(p_press, u_press)
                diff_type = (
                    "Volume & Pressure Diff" if (v_diff and p_diff)
                    else "Volume Diff" if v_diff
                    else "Pressure Diff" if p_diff
                    else "Match"
                )

            run_rows.append({
                "Extruder": extruder, "Run Number": run_number,
                "Start Date & Time": (
                    u_row["Start Date & Time"] if u_row is not None and pd.notna(u_row["Start Date & Time"])
                    else (p_row["Start Date & Time"] if p_row is not None else pd.NaT)
                ),
                "Difference Type": diff_type,
                "Logged Cycle (Present)": p_row["Actual Logged Cycle"] if p_row is not None else pd.NA,
                "Logged Cycle (Updated)": u_row["Actual Logged Cycle"] if u_row is not None else pd.NA,
                "Attempt # (Present)": int(p_row["Attempt Number"]) if p_row is not None else pd.NA,
                "Attempt # (Updated)": int(u_row["Attempt Number"]) if u_row is not None else pd.NA,
                "Volume Step (Present, mL)": p_vol, "Volume Step (Updated, mL)": u_vol,
                "Volume Diff (mL)": round(float(u_vol) - float(p_vol), 4) if pd.notna(u_vol) and pd.notna(p_vol) else np.nan,
                "Pressure Step (Present, bar)": p_press, "Pressure Step (Updated, bar)": u_press,
                "Pressure Diff (bar)": round(float(u_press) - float(p_press), 4) if pd.notna(u_press) and pd.notna(p_press) else np.nan,
                "Actual Max Pressure (bar)": u_row["Actual Maximum Pressure (bar)"] if u_row is not None else p_row["Actual Maximum Pressure (bar)"],
                "L-to-R Vol (Updated, mL)": u_row["L-to-R Pushed Volume (mL)"] if u_row is not None else np.nan,
                "R-to-L Vol (Updated, mL)": u_row["R-to-L Pushed Volume (mL)"] if u_row is not None else np.nan,
                "Decision Source (Updated)": u_row.get("Decision Source", "") if u_row is not None else "",
                "Rule (Present)": p_row["Volume Step Rule"] if p_row is not None else "",
                "Rule (Updated)": u_row["Volume Step Rule"] if u_row is not None else "",
            })

        run_frame = pd.DataFrame(run_rows, columns=columns)
        if not run_frame.empty:
            rows.append(run_frame.sort_values(
                ["Start Date & Time", "Attempt # (Updated)", "Attempt # (Present)"],
                kind="stable", na_position="last",
            ))

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=columns)


def build_premixing_summary_comparison(present_summary, updated_summary):
    columns = [
        "Extruder", "Run Number", "Volume Step (mL)", "Difference Type",
        "Attempts (Present)", "Attempts (Updated)", "Attempts Diff",
        "Pressure Step (Present, bar)", "Pressure Step (Updated, bar)", "Pressure Step Diff (bar)",
        "Max Loadcell Left (Present, bar)", "Max Loadcell Left (Updated, bar)",
        "Max Loadcell Right (Present, bar)", "Max Loadcell Right (Updated, bar)",
    ]
    pres_empty = present_summary is None or present_summary.empty
    upd_empty = updated_summary is None or updated_summary.empty
    if pres_empty and upd_empty:
        return pd.DataFrame(columns=columns)

    base_cols = [
        "Extruder", "Run Number", "Volume Step (mL)", "Attempts",
        "Pressure Step (bar)", "Max Loadcell Left (bar)", "Max Loadcell Right (bar)",
    ]
    left = present_summary[base_cols].copy() if not pres_empty else pd.DataFrame(columns=base_cols)
    right = updated_summary[base_cols].copy() if not upd_empty else pd.DataFrame(columns=base_cols)
    left["Volume Step (mL)"] = pd.to_numeric(left["Volume Step (mL)"], errors="coerce").round(4)
    right["Volume Step (mL)"] = pd.to_numeric(right["Volume Step (mL)"], errors="coerce").round(4)

    merged = pd.merge(
        left, right, on=["Extruder", "Run Number", "Volume Step (mL)"],
        how="outer", suffixes=(" (Present)", " (Updated)"),
    ).sort_values(["Extruder", "Run Number", "Volume Step (mL)"]).reset_index(drop=True)

    diff_types = []
    for _, row in merged.iterrows():
        p_att, u_att = row["Attempts (Present)"], row["Attempts (Updated)"]
        p_pr, u_pr = row["Pressure Step (bar) (Present)"], row["Pressure Step (bar) (Updated)"]
        if pd.isna(p_att):
            diff_types.append("Updated Only")
        elif pd.isna(u_att):
            diff_types.append("Present Only")
        else:
            att_diff, pr_diff = _values_differ(p_att, u_att), _values_differ(p_pr, u_pr)
            diff_types.append(
                "Attempts & Pressure Diff" if (att_diff and pr_diff)
                else "Attempts Diff" if att_diff
                else "Pressure Diff" if pr_diff
                else "Match"
            )

    return pd.DataFrame({
        "Extruder": merged["Extruder"].astype(int),
        "Run Number": merged["Run Number"].astype(int),
        "Volume Step (mL)": merged["Volume Step (mL)"],
        "Difference Type": diff_types,
        "Attempts (Present)": merged["Attempts (Present)"],
        "Attempts (Updated)": merged["Attempts (Updated)"],
        "Attempts Diff": merged["Attempts (Updated)"] - merged["Attempts (Present)"],
        "Pressure Step (Present, bar)": merged["Pressure Step (bar) (Present)"],
        "Pressure Step (Updated, bar)": merged["Pressure Step (bar) (Updated)"],
        "Pressure Step Diff (bar)": merged["Pressure Step (bar) (Updated)"] - merged["Pressure Step (bar) (Present)"],
        "Max Loadcell Left (Present, bar)": merged["Max Loadcell Left (bar) (Present)"],
        "Max Loadcell Left (Updated, bar)": merged["Max Loadcell Left (bar) (Updated)"],
        "Max Loadcell Right (Present, bar)": merged["Max Loadcell Right (bar) (Present)"],
        "Max Loadcell Right (Updated, bar)": merged["Max Loadcell Right (bar) (Updated)"],
    }, columns=columns)


def style_premixing_attempt_comparison(df):
    clean = df.reset_index(drop=True)
    vol_cols = {"Volume Step (Present, mL)", "Volume Step (Updated, mL)", "Volume Diff (mL)"}
    press_cols = {"Pressure Step (Present, bar)", "Pressure Step (Updated, bar)", "Pressure Diff (bar)"}

    def highlight_row(row):
        diff_type = str(row.get("Difference Type", "Match"))
        styles = [""] * len(row)
        for idx, col in enumerate(row.index):
            if diff_type in {"Present Only", "Updated Only"}:
                styles[idx] = "background-color: #CFE2FF; color: #084298; font-weight: 600;"
            elif diff_type == "Match" and col == "Difference Type":
                styles[idx] = "background-color: #D1E7DD; color: #0F5132; font-weight: 600;"
            elif diff_type != "Match":
                if "Volume" in diff_type and col in vol_cols:
                    styles[idx] = "background-color: #FFF3CD; color: #664D03; font-weight: 700;"
                elif "Pressure" in diff_type and col in press_cols:
                    styles[idx] = "background-color: #F8D7DA; color: #842029; font-weight: 700;"
                elif col == "Difference Type":
                    styles[idx] = (
                        "background-color: #F5C2C7; color: #58151C; font-weight: 700;"
                        if ("Volume" in diff_type and "Pressure" in diff_type)
                        else "background-color: #FFF3CD; color: #664D03; font-weight: 700;"
                        if "Volume" in diff_type
                        else "background-color: #F8D7DA; color: #842029; font-weight: 700;"
                    )
        return styles

    fmt = {
        "Volume Step (Present, mL)": "{:.2f}", "Volume Step (Updated, mL)": "{:.2f}",
        "Volume Diff (mL)": "{:+.2f}", "Pressure Step (Present, bar)": "{:.1f}",
        "Pressure Step (Updated, bar)": "{:.1f}", "Pressure Diff (bar)": "{:+.1f}",
        "Actual Max Pressure (bar)": "{:.2f}", "L-to-R Vol (Updated, mL)": "{:.2f}",
        "R-to-L Vol (Updated, mL)": "{:.2f}",
    }
    return clean.style.apply(highlight_row, axis=1).format(fmt, na_rep="—")


def style_premixing_summary_comparison(df):
    clean = df.reset_index(drop=True)
    att_cols = {"Attempts (Present)", "Attempts (Updated)", "Attempts Diff"}
    press_cols = {"Pressure Step (Present, bar)", "Pressure Step (Updated, bar)", "Pressure Step Diff (bar)"}

    def highlight_row(row):
        diff_type = str(row.get("Difference Type", "Match"))
        styles = [""] * len(row)
        for idx, col in enumerate(row.index):
            if diff_type in {"Present Only", "Updated Only"}:
                styles[idx] = "background-color: #CFE2FF; color: #084298; font-weight: 600;"
            elif diff_type == "Match" and col == "Difference Type":
                styles[idx] = "background-color: #D1E7DD; color: #0F5132; font-weight: 600;"
            elif diff_type != "Match":
                if "Attempts" in diff_type and col in att_cols:
                    styles[idx] = "background-color: #FFF3CD; color: #664D03; font-weight: 700;"
                elif "Pressure" in diff_type and col in press_cols:
                    styles[idx] = "background-color: #F8D7DA; color: #842029; font-weight: 700;"
                elif col == "Difference Type":
                    styles[idx] = "background-color: #F8D7DA; color: #842029; font-weight: 700;"
        return styles

    fmt = {
        "Volume Step (mL)": "{:.2f}", "Attempts (Present)": "{:.0f}",
        "Attempts (Updated)": "{:.0f}", "Attempts Diff": "{:+.0f}",
        "Pressure Step (Present, bar)": "{:.1f}", "Pressure Step (Updated, bar)": "{:.1f}",
        "Pressure Step Diff (bar)": "{:+.1f}",
        "Max Loadcell Left (Present, bar)": "{:.2f}", "Max Loadcell Left (Updated, bar)": "{:.2f}",
        "Max Loadcell Right (Present, bar)": "{:.2f}", "Max Loadcell Right (Updated, bar)": "{:.2f}",
    }
    return clean.style.apply(highlight_row, axis=1).format(fmt, na_rep="—")


def create_premixing_volume_step_plot(
    summary, extruder, run_number, batch_number,
    pressure_mode="Actual Max Pressure",
    step_volume_ml=PREMIXING_VOLUME_STEP_ML,
    pressure_step_bar=PREMIXING_PRESSURE_STEP_BAR,
    title_suffix="PRE-MIXING",
):
    data = summary[
        summary["Extruder"].eq(extruder) & summary["Run Number"].eq(run_number)
    ].sort_values("Volume Step (mL)").copy()
    figure = go.Figure()

    date_details = data[["First Attempt", "Last Attempt"]].copy()
    for column in date_details.columns:
        date_details[column] = pd.to_datetime(date_details[column], errors="coerce").dt.strftime("%d-%m-%Y %H:%M:%S")

    figure.add_trace(go.Bar(
        x=data["Volume Step (mL)"], y=data["Attempts"], name="Attempts", yaxis="y2",
        width=float(step_volume_ml) * 0.62,
        marker={"color": "rgba(181, 211, 143, 0.55)", "line": {"color": "rgba(123, 158, 83, 0.85)", "width": 1}},
        customdata=date_details.to_numpy(),
        hovertemplate=(
            "<b>Attempts</b><br>Volume step: %{x:.1f} mL<br>Number of attempts: %{y:.0f}<br>"
            "First attempt: %{customdata[0]}<br>Last attempt: %{customdata[1]}<extra></extra>"
        ),
    ))

    if pressure_mode == "Pressure Step":
        figure.add_trace(go.Scatter(
            x=data["Volume Step (mL)"], y=data["Pressure Step (bar)"],
            mode="lines+markers", name="Pressure Step (bar)",
            line={"color": "#7030A0", "width": 4, "shape": "hv"},
            marker={"size": 9, "color": "#7030A0", "symbol": "square"},
            hovertemplate="<b>Pressure Step</b><br>Volume step: %{x:.1f} mL<br>Recipe pressure step: %{y:.0f} bar<extra></extra>",
        ))
    else:
        figure.add_trace(go.Scatter(
            x=data["Volume Step (mL)"], y=data["Max Loadcell Left (bar)"],
            mode="lines+markers", name="Max Loadcell Left (bar)",
            line={"color": "#0057B8", "width": 4, "shape": "hv"},
            marker={"size": 9, "color": "#0057B8", "symbol": "circle"},
            hovertemplate="<b>Max Loadcell Left</b><br>Volume step: %{x:.1f} mL<br>Maximum pressure: %{y:.2f} bar<extra></extra>",
        ))
        figure.add_trace(go.Scatter(
            x=data["Volume Step (mL)"], y=data["Max Loadcell Right (bar)"],
            mode="lines+markers", name="Max Loadcell Right (bar)",
            line={"color": "#D62728", "width": 4, "shape": "hv"},
            marker={"size": 9, "color": "#D62728", "symbol": "diamond"},
            hovertemplate="<b>Max Loadcell Right</b><br>Volume step: %{x:.1f} mL<br>Maximum pressure: %{y:.2f} bar<extra></extra>",
        ))

    attempts_max_val = data["Attempts"].max(skipna=True) if not data.empty else 1
    max_attempts = int(attempts_max_val) if pd.notna(attempts_max_val) else 1
    vol_max_val = data["Volume Step (mL)"].max(skipna=True) if not data.empty else 0.0
    max_volume_step = float(vol_max_val) if pd.notna(vol_max_val) else 0.0
    x_max = max(float(step_volume_ml) * 12, max_volume_step + float(step_volume_ml))

    if not data.empty:
        pressure_max_val = (
            data["Pressure Step (bar)"].max(skipna=True) if pressure_mode == "Pressure Step"
            else data[["Max Loadcell Left (bar)", "Max Loadcell Right (bar)"]].max().max()
        )
    else:
        pressure_max_val = 200.0
    y_max = max(200.0, float(pressure_max_val) * 1.1) if pd.notna(pressure_max_val) else 200.0

    figure.update_layout(
        title={
            "text": f"{batch_number} | EXTRUDER-{int(extruder)} | RUN {int(run_number)} {title_suffix}",
            "x": 0.5, "xanchor": "center", "y": 0.97, "yanchor": "top",
            "font": {"family": "Times New Roman", "size": 12, "color": "#000000"},
        },
        font={"family": "Times New Roman", "size": 12, "color": "#000000"},
        xaxis={"title": {"text": "<b>VOLUME STEP (mL)</b>", "standoff": 18}, "range": [0, x_max], "dtick": float(step_volume_ml), "showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1},
        yaxis={"title": {"text": "<b>PRESSURE (bar)</b>", "standoff": 12}, "range": [0, y_max], "dtick": float(pressure_step_bar) if pressure_mode == "Pressure Step" else 20, "showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1},
        yaxis2={"title": {"text": "<b>ATTEMPTS</b>", "standoff": 12}, "overlaying": "y", "side": "right", "range": [0, max(4, max_attempts + 1)], "dtick": 1, "showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1},
        barmode="overlay", hovermode="x unified",
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": 1.03, "yanchor": "bottom", "font": {"family": "Times New Roman", "size": 12}, "bgcolor": "rgba(255,255,255,0.9)"},
        plot_bgcolor="white", paper_bgcolor="white", height=720,
        margin={"l": 90, "r": 90, "t": 150, "b": 90},
    )
    return figure


# =============================================================================
# WETTING, MIXING, AND BLENDING CALCULATIONS & PLOTS
# =============================================================================

def build_wetting_rise_time_table(wetting_data):
    columns = [
        "Extruder", "Run Number", "Date & Time", "Step Name",
        "Time taken to reach vacuum rise (min)", "Rise time (Sec)",
        "Vacuum Timer Start", "Source Page",
    ]
    if wetting_data.empty:
        return pd.DataFrame(columns=columns)
    work = wetting_data.copy()
    if "Run Number" not in work.columns:
        work["Run Number"] = 1
    work["Run Number"] = pd.to_numeric(work["Run Number"], errors="coerce").fillna(1).astype(int)
    work["Normalized Step"] = work["Step Name"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip().str.casefold()
    work = work[work["Normalized Step"].isin({"start timeout timer", "vacuum timers", "stop vacuum timer", "revacuum"})]
    work = work.sort_values(["Extruder", "Run Number", "Source Page", "Source Line"], kind="stable").drop_duplicates(
        ["Extruder", "Run Number", "Date & Time", "Normalized Step"]
    )

    output = []
    for (extruder, run_number), group in work.groupby(["Extruder", "Run Number"], sort=True):
        starts = group[group["Normalized Step"].eq("start timeout timer")]
        if starts.empty:
            continue
        time_zero, last_timer = starts.iloc[0]["Date & Time"], None
        for _, row in group.iterrows():
            event_time, step = row["Date & Time"], row["Normalized Step"]
            if pd.isna(event_time) or event_time < time_zero:
                continue
            rise, paired_start = pd.NA, pd.NaT
            if step == "vacuum timers":
                last_timer = event_time
            elif step == "stop vacuum timer" and last_timer is not None and last_timer <= event_time:
                rise, paired_start = (event_time - last_timer).total_seconds(), last_timer
            output.append({
                "Extruder": int(extruder), "Run Number": int(run_number),
                "Date & Time": event_time, "Step Name": row["Step Name"],
                "Time taken to reach vacuum rise (min)": (event_time - time_zero).total_seconds() / 60,
                "Rise time (Sec)": rise, "Vacuum Timer Start": paired_start, "Source Page": row["Source Page"],
            })
    result = pd.DataFrame(output, columns=columns)
    if not result.empty:
        result["Rise time (Sec)"] = pd.to_numeric(result["Rise time (Sec)"], errors="coerce")
    return result


def assign_mixing_runs_from_summaries(mixing_data, summaries):
    data = mixing_data.copy()
    if data.empty or ("Run Number" in data.columns and data["Run Number"].notna().any()):
        return data
    data["Run Number"], data["Process Start"] = pd.NA, pd.NaT
    mixing_summaries = summaries[summaries["Stage"].eq("MIXING")].copy()
    if mixing_summaries.empty:
        data["Run Number"] = 1
        return data
    mixing_summaries = mixing_summaries.sort_values("Source Page")
    if "Run Number" not in mixing_summaries.columns:
        mixing_summaries["Run Number"] = mixing_summaries.groupby("Extruder", dropna=False).cumcount() + 1
    for _, run in mixing_summaries.iterrows():
        start, end = run.get("Process start"), run.get("Process end")
        mask = data["Extruder"].eq(run["Extruder"])
        if pd.notna(start):
            mask &= data["Date & Time"].ge(start)
        if pd.notna(end):
            mask &= data["Date & Time"].le(end)
        data.loc[mask, "Run Number"] = int(run["Run Number"])
        data.loc[mask, "Process Start"] = start
    data["Run Number"] = pd.to_numeric(data["Run Number"], errors="coerce").fillna(1).astype(int)
    return data


def ensure_mixing_pressure_schema(mixing_pressure_table, datalog, summaries):
    required = {
        "Extruder", "Run Number", "Process Start", "Orifice", "Cycle",
        "Max Pressure Left - Move Right (bar)", "Max Pressure Right - Move Left (bar)",
    }
    table = mixing_pressure_table.copy() if isinstance(mixing_pressure_table, pd.DataFrame) else pd.DataFrame()
    if not table.empty and required.issubset(table.columns):
        table["Run Number"] = pd.to_numeric(table["Run Number"], errors="coerce").fillna(1).astype(int)
        return table
    mixing_data = (
        datalog[datalog["Stage"].eq("MIXING")].copy()
        if isinstance(datalog, pd.DataFrame) and not datalog.empty and "Stage" in datalog.columns
        else pd.DataFrame()
    )
    if mixing_data.empty:
        return build_mixing_max_pressure_table(mixing_data)
    rebuilt = build_mixing_max_pressure_table(assign_mixing_runs_from_summaries(mixing_data, summaries))
    if "Run Number" not in rebuilt.columns:
        rebuilt["Run Number"] = 1
    if "Process Start" not in rebuilt.columns:
        rebuilt["Process Start"] = pd.NaT
    rebuilt["Run Number"] = pd.to_numeric(rebuilt["Run Number"], errors="coerce").fillna(1).astype(int)
    return rebuilt


def build_mixing_max_pressure_table(mixing_data):
    columns = [
        "Extruder", "Run Number", "Process Start", "Orifice", "Cycle",
        "Max Pressure Left - Move Right (bar)", "Max Pressure Right - Move Left (bar)",
        "Move Right Start", "Move Right End", "Move Left Start", "Move Left End",
        "Move Right Source Pages", "Move Left Source Pages",
    ]
    if mixing_data.empty:
        return pd.DataFrame(columns=columns)

    work = mixing_data.copy()
    for col in ("Current Cycle", "Loadcell Left (bar)", "Loadcell Right (bar)"):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work["Step Name"] = work["Step Name"].map(normalize_mixing_step_name)
    work["Normalized Step"] = work["Step Name"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip().str.casefold()
    if "Run Number" not in work.columns:
        work["Run Number"] = 1
    if "Process Start" not in work.columns:
        work["Process Start"] = pd.NaT

    patterns = {
        "5 mm": r"extrusion\s*:?\s*5\s*mm\s+to\s+accumulator\s+(?:right|left)",
        "3.8 mm": r"extrusion\s*:?\s*3[.,]8\s*mm\s+to\s+accumulator\s+(?:right|left)",
        "2 mm": r"extrusion\s*:?\s*2\s*mm\s+to\s+accumulator\s+(?:right|left)",
        "1.5 mm": r"extrusion\s*:?\s*1[.,]5\s*mm\s+to\s+accumulator\s+(?:right|left)",
    }
    output = []
    for (extruder, run_number), extruder_data in work.groupby(["Extruder", "Run Number"], sort=True, dropna=False):
        process_start = extruder_data["Process Start"].dropna().min()
        for orifice, pattern in patterns.items():
            stage_data = extruder_data[extruder_data["Normalized Step"].str.contains(pattern, regex=True, na=False)].copy()
            stage_data = stage_data[stage_data["Current Cycle"].gt(0)]
            if stage_data.empty:
                continue
            for cycle, cycle_data in stage_data.groupby("Current Cycle", sort=True):
                right_move = cycle_data[cycle_data["Normalized Step"].str.endswith("accumulator right")]
                left_move = cycle_data[cycle_data["Normalized Step"].str.endswith("accumulator left")]
                output.append({
                    "Extruder": int(extruder),
                    "Run Number": int(run_number) if pd.notna(run_number) else 1,
                    "Process Start": process_start, "Orifice": orifice, "Cycle": int(cycle),
                    "Max Pressure Left - Move Right (bar)": right_move["Loadcell Left (bar)"].max() if not right_move.empty else pd.NA,
                    "Max Pressure Right - Move Left (bar)": left_move["Loadcell Right (bar)"].max() if not left_move.empty else pd.NA,
                    "Move Right Start": right_move["Date & Time"].min() if not right_move.empty else pd.NaT,
                    "Move Right End": right_move["Date & Time"].max() if not right_move.empty else pd.NaT,
                    "Move Left Start": left_move["Date & Time"].min() if not left_move.empty else pd.NaT,
                    "Move Left End": left_move["Date & Time"].max() if not left_move.empty else pd.NaT,
                    "Move Right Source Pages": ", ".join(map(str, sorted(right_move["Source Page"].dropna().astype(int).unique()))) if not right_move.empty else "",
                    "Move Left Source Pages": ", ".join(map(str, sorted(left_move["Source Page"].dropna().astype(int).unique()))) if not left_move.empty else "",
                })

    result = pd.DataFrame(output, columns=columns)
    if result.empty:
        return result
    pcols = ["Max Pressure Left - Move Right (bar)", "Max Pressure Right - Move Left (bar)"]
    result[pcols] = result[pcols].apply(pd.to_numeric, errors="coerce")
    return result.sort_values(["Extruder", "Run Number", "Orifice", "Cycle"]).reset_index(drop=True)


def build_blending_max_pressure_table(blending_data):
    columns = [
        "Extruder", "Run Number", "Blending Phase", "Cycle",
        "Max Pressure Left - Move Right (bar)", "Max Pressure Right - Move Left (bar)",
        "Move Right Start", "Move Right End", "Move Left Start", "Move Left End",
        "Move Right Source Pages", "Move Left Source Pages",
    ]
    if blending_data.empty:
        return pd.DataFrame(columns=columns)

    work = blending_data.copy()
    if "Run Number" not in work.columns:
        work["Run Number"] = 1
    work["Run Number"] = pd.to_numeric(work["Run Number"], errors="coerce").fillna(1).astype(int)
    for col in ("Current Cycle", "Loadcell Left (bar)", "Loadcell Right (bar)"):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work["Normalized Step"] = work["Step Name"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip().str.casefold()
    work = work[
        work["Normalized Step"].str.match(r"^blending to accumulator (?:right|left)$", na=False)
        & work["Current Cycle"].gt(0)
    ].sort_values(["Extruder", "Run Number", "Source Page", "Source Line"], kind="stable")

    phase_frames = []
    for _, group in work.groupby(["Extruder", "Run Number"], sort=True):
        group = group.copy()
        phase, previous_cycle, phases = "Pre-pH Blending", None, []
        for cycle in group["Current Cycle"]:
            if phase == "Pre-pH Blending" and previous_cycle is not None and cycle < previous_cycle and cycle <= 5:
                phase = "Post-pH Blending"
            phases.append(phase)
            previous_cycle = cycle
        group["Blending Phase"] = phases
        phase_frames.append(group)

    if not phase_frames:
        return pd.DataFrame(columns=columns)
    work = pd.concat(phase_frames, ignore_index=True)

    output = []
    for (extruder, run_number, phase, cycle), cycle_data in work.groupby(
        ["Extruder", "Run Number", "Blending Phase", "Current Cycle"], sort=True
    ):
        right_move = cycle_data[cycle_data["Normalized Step"].eq("blending to accumulator right")]
        left_move = cycle_data[cycle_data["Normalized Step"].eq("blending to accumulator left")]
        output.append({
            "Extruder": int(extruder), "Run Number": int(run_number),
            "Blending Phase": phase, "Cycle": int(cycle),
            "Max Pressure Left - Move Right (bar)": right_move["Loadcell Left (bar)"].max() if not right_move.empty else pd.NA,
            "Max Pressure Right - Move Left (bar)": left_move["Loadcell Right (bar)"].max() if not left_move.empty else pd.NA,
            "Move Right Start": right_move["Date & Time"].min() if not right_move.empty else pd.NaT,
            "Move Right End": right_move["Date & Time"].max() if not right_move.empty else pd.NaT,
            "Move Left Start": left_move["Date & Time"].min() if not left_move.empty else pd.NaT,
            "Move Left End": left_move["Date & Time"].max() if not left_move.empty else pd.NaT,
            "Move Right Source Pages": ", ".join(map(str, sorted(right_move["Source Page"].dropna().astype(int).unique()))) if not right_move.empty else "",
            "Move Left Source Pages": ", ".join(map(str, sorted(left_move["Source Page"].dropna().astype(int).unique()))) if not left_move.empty else "",
        })

    result = pd.DataFrame(output, columns=columns)
    pcols = ["Max Pressure Left - Move Right (bar)", "Max Pressure Right - Move Left (bar)"]
    result[pcols] = result[pcols].apply(pd.to_numeric, errors="coerce")
    result["Blending Phase"] = result["Blending Phase"].astype(
        pd.CategoricalDtype(["Pre-pH Blending", "Post-pH Blending"], ordered=True)
    )
    return result.sort_values(["Extruder", "Run Number", "Blending Phase", "Cycle"]).reset_index(drop=True)


def create_blending_pressure_plot(table, extruder, run_number, phase, batch_number):
    data = table[
        table["Extruder"].eq(extruder) & table["Run Number"].eq(run_number)
        & table["Blending Phase"].astype(str).eq(phase)
    ].sort_values("Cycle").copy()

    figure = go.Figure()
    series = [
        ("Max Pressure Left - Move Right (bar)", "Loadcell Left Max - movement to accumulator right", "#9BBB59", "triangle-up", ["Move Right Start", "Move Right End", "Move Right Source Pages"]),
        ("Max Pressure Right - Move Left (bar)", "Loadcell Right Max - movement to accumulator left", "#4F81BD", "diamond", ["Move Left Start", "Move Left End", "Move Left Source Pages"]),
    ]
    for column, name, color, symbol, detail_columns in series:
        values = data.dropna(subset=[column]).copy()
        if values.empty:
            continue
        custom = values[detail_columns].copy()
        for date_column in detail_columns[:2]:
            custom[date_column] = pd.to_datetime(custom[date_column], errors="coerce").dt.strftime("%d-%m-%Y %H:%M:%S")
        figure.add_trace(go.Scatter(
            x=values["Cycle"], y=values[column], mode="lines+markers", name=name,
            customdata=custom.to_numpy(), line={"color": color, "width": 2},
            marker={"color": color, "size": 8, "symbol": symbol},
            hovertemplate=(
                f"<b>{name}</b><br>Run: {int(run_number)}<br>Phase: {phase}<br>Cycle: %{{x}}<br>"
                "Maximum pressure: %{y:.2f} bar<br>Movement start: %{customdata[0]}<br>"
                "Movement end: %{customdata[1]}<br>Source page(s): %{customdata[2]}<extra></extra>"
            ),
        ))

    expected_cycles = 60 if phase == "Pre-pH Blending" else 100
    max_cycle = int(data["Cycle"].max()) if not data.empty else expected_cycles
    max_pressure = data[["Max Pressure Left - Move Right (bar)", "Max Pressure Right - Move Left (bar)"]].max().max() if not data.empty else 160
    y_max = max(160, float(max_pressure) * 1.12) if pd.notna(max_pressure) else 160
    figure.update_layout(
        title={"text": f"{batch_number}<br>EXTRUDER - {int(extruder)} | RUN {int(run_number)} | {phase}", "x": 0.5, "xanchor": "center"},
        xaxis_title="Cycles", yaxis_title="Maximum Pressure (bar)",
        xaxis={"range": [0, max(expected_cycles, max_cycle) + 2], "showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1},
        yaxis={"range": [0, y_max], "showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1},
        hovermode="closest", legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.20},
        height=620, margin={"l": 70, "r": 30, "t": 100, "b": 120},
    )
    return figure


def create_wetting_rise_time_plot(table, batch_number, limit):
    normalized_steps = table["Step Name"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip().str.casefold()
    plot_data = table[normalized_steps.eq("stop vacuum timer")].dropna(
        subset=["Time taken to reach vacuum rise (min)", "Rise time (Sec)"]
    ).copy()
    if "Run Number" not in plot_data.columns:
        plot_data["Run Number"] = 1

    figure = go.Figure()
    styles = {1: {"symbol": "triangle-up", "color": "#9BBB59"}, 2: {"symbol": "x", "color": "#35A9D6"}, 3: {"symbol": "circle", "color": "#4F81BD"}}
    run_symbols = ["triangle-up", "x", "circle", "square", "diamond", "star"]
    runs_per_extruder = plot_data.groupby("Extruder")["Run Number"].nunique().to_dict() if not plot_data.empty else {}

    for (extruder, run_number), values in plot_data.groupby(["Extruder", "Run Number"], sort=True):
        values = values.sort_values("Time taken to reach vacuum rise (min)", kind="stable")
        base_style = styles.get(int(extruder), {"symbol": "circle", "color": "#666666"})
        has_multiple = runs_per_extruder.get(extruder, 1) > 1
        label = f"EXTRUDER - {int(extruder):02d} (Run {int(run_number)})" if has_multiple else f"EXTRUDER - {int(extruder):02d}"
        symbol = run_symbols[(int(run_number) - 1) % len(run_symbols)] if has_multiple else base_style["symbol"]
        custom_data = values[["Date & Time", "Step Name", "Vacuum Timer Start", "Source Page", "Run Number"]].copy()
        custom_data["Date & Time"] = custom_data["Date & Time"].dt.strftime("%d-%m-%Y %H:%M:%S")
        custom_data["Vacuum Timer Start"] = custom_data["Vacuum Timer Start"].dt.strftime("%d-%m-%Y %H:%M:%S")

        figure.add_trace(go.Scatter(
            x=values["Time taken to reach vacuum rise (min)"], y=values["Rise time (Sec)"],
            mode="markers", name=label, customdata=custom_data.to_numpy(),
            marker={"symbol": symbol, "color": base_style["color"], "size": 9, "line": {"width": 1, "color": base_style["color"]}},
            hovertemplate=(
                "<b>%{fullData.name}</b><br>Run: %{customdata[4]}<br>Date & Time: %{customdata[0]}<br>"
                "Step Name: %{customdata[1]}<br>Elapsed time: %{x:.3f} min<br>Rise time: %{y:.0f} sec<br>"
                "Vacuum Timer Start: %{customdata[2]}<br>Source Page: %{customdata[3]}<extra></extra>"
            ),
        ))

    x_max = max(10.0, float(plot_data["Time taken to reach vacuum rise (min)"].max()) * 1.08 if not plot_data.empty else 10.0)
    figure.add_hline(y=limit, line_color="#C0504D", line_width=3, annotation_text="RISE TIME LIMIT", annotation_position="top right", annotation_font_color="#C0504D")
    figure.update_layout(
        title={"text": str(batch_number), "x": 0.5, "xanchor": "center"},
        xaxis_title="Time taken to reach vacuum rise (min)", yaxis_title="Rise time (Sec)",
        xaxis={"range": [0, x_max], "showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1},
        yaxis={"range": [0, max(700.0, limit * 1.15)], "showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1},
        hovermode="closest", legend={"x": 0.72, "y": 0.45, "bgcolor": "rgba(255,255,255,0.65)"},
        height=700, margin={"l": 70, "r": 30, "t": 80, "b": 70},
    )
    return figure


# =============================================================================
# GRAPH STYLING, INTERACTIVE HTML EXPORT, AND EXCEL GENERATION
# =============================================================================

def _hex_to_rgba(hex_color, opacity):
    color = str(hex_color).lstrip("#")
    if len(color) != 6:
        color = "FFFFFF"
    r, g, b = (int(color[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{float(opacity):.3f})"


def _legend_layout_from_state(font_family, default_font_size):
    preset = st.session_state.get("legend_box_preset", "Horizontal rectangle")
    position = st.session_state.get("legend_position_preset", "Bottom center")
    preset_values = {
        "Horizontal rectangle": ("h", 520, 35), "Vertical rectangle": ("v", 240, 70),
        "Compact square": ("v", 260, 45), "Wide rectangle": ("h", 900, 28),
    }
    if preset in preset_values:
        orientation, width, height_percent = preset_values[preset]
    else:
        orientation = "h" if st.session_state.get("legend_orientation", "Horizontal") == "Horizontal" else "v"
        width = int(st.session_state.get("legend_box_width", 520))
        height_percent = int(st.session_state.get("legend_box_height_percent", 35))

    positions = {
        "Bottom center": (0.5, -0.20, "center", "top"), "Top center": (0.5, 1.02, "center", "bottom"),
        "Right": (1.02, 0.5, "left", "middle"), "Left": (-0.02, 0.5, "right", "middle"),
    }
    if position == "Custom":
        x_val, y_val = float(st.session_state.get("legend_custom_x", 0.5)), float(st.session_state.get("legend_custom_y", -0.20))
        x_anchor, y_anchor = "center", "top"
    else:
        x_val, y_val, x_anchor, y_anchor = positions[position]

    legend = {
        "visible": bool(st.session_state.get("legend_visible", True)),
        "orientation": orientation, "x": x_val, "y": y_val,
        "xanchor": x_anchor, "yanchor": y_anchor,
        "bgcolor": _hex_to_rgba(st.session_state.get("legend_background_color", "#FFFFFF"), st.session_state.get("legend_background_opacity", 0.90)),
        "bordercolor": st.session_state.get("legend_border_color", "#000000"),
        "borderwidth": float(st.session_state.get("legend_border_width", 1.0)),
        "font": {"family": font_family, "size": int(st.session_state.get("legend_font_size", default_font_size)), "color": "#000000"},
        "maxheight": max(0.10, min(1.0, height_percent / 100.0)),
        "itemsizing": "constant", "tracegroupgap": 6,
    }
    if orientation == "h":
        legend["entrywidth"] = max(40, width // 3)
        legend["entrywidthmode"] = "pixels"
    return legend


def graph_style_signature(font_family, font_size):
    parts = [
        str(font_family), str(int(font_size)),
        str(st.session_state.get("legend_box_preset", "Horizontal rectangle")),
        str(st.session_state.get("legend_position_preset", "Bottom center")),
        str(st.session_state.get("legend_orientation", "Horizontal")),
        str(st.session_state.get("legend_custom_x", 0.5)),
        str(st.session_state.get("legend_custom_y", -0.20)),
        str(st.session_state.get("legend_box_width", 520)),
        str(st.session_state.get("legend_box_height_percent", 35)),
        str(st.session_state.get("legend_border_width", 1.0)),
        str(st.session_state.get("legend_font_size", font_size)),
        str(st.session_state.get("legend_background_color", "#FFFFFF")),
        str(st.session_state.get("legend_border_color", "#000000")),
        str(st.session_state.get("legend_background_opacity", 0.90)),
        str(st.session_state.get("legend_visible", True)),
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:12]


def apply_graph_style(figure, font_family="Times New Roman", font_size=12):
    size = int(font_size)
    figure.update_layout(
        font={"family": font_family, "size": size, "color": "#000000"},
        title_font={"family": font_family, "size": size, "color": "#000000"},
        paper_bgcolor="white", plot_bgcolor="white",
        showlegend=bool(st.session_state.get("legend_visible", True)),
        legend=_legend_layout_from_state(font_family, size),
    )
    axis_cfg = {
        "showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1,
        "showline": True, "mirror": True, "linewidth": 1.5,
        "linecolor": "#000000", "ticks": "outside",
        "tickfont": {"family": font_family, "size": size, "color": "#000000"},
        "title_font": {"family": font_family, "size": size, "color": "#000000"},
    }
    figure.update_xaxes(**axis_cfg)
    figure.update_yaxes(**axis_cfg)
    return figure


def graph_display_controls():
    with st.sidebar:
        st.markdown("### Application Controls")
        if st.button("Clear processed reports and cache", width="stretch"):
            st.cache_data.clear()
            for state_key in list(st.session_state):
                if state_key.startswith(("generated_excel_", "generated_html_")):
                    del st.session_state[state_key]
            for state_key in ("pdf_processing_status", "pdf_processing_errors", "upload_fingerprints"):
                st.session_state.pop(state_key, None)
            gc.collect()
            st.rerun()
        st.caption("Use this before uploading a completely new report set if the app becomes slow.")

        st.markdown("### Graph Controls")
        family = st.selectbox("Graph font", ["Times New Roman", "Arial", "Calibri", "Georgia"], index=0, key="graph_font_family")
        preset = st.selectbox("Graph font size", ["10 pt", "12 pt", "14 pt", "16 pt", "18 pt", "20 pt", "Custom"], index=1, key="graph_font_size_preset")
        size = int(st.number_input("Custom font size", min_value=8, max_value=30, value=12, step=1, key="graph_custom_font_size")) if preset == "Custom" else int(preset.split()[0])

        with st.expander("Legend Box Controls", expanded=False):
            box_preset = st.selectbox("Legend box preset", ["Horizontal rectangle", "Vertical rectangle", "Compact square", "Wide rectangle", "Custom"], index=0, key="legend_box_preset")
            position_preset = st.selectbox("Legend position", ["Bottom center", "Top center", "Right", "Left", "Custom"], index=0, key="legend_position_preset")
            custom_box_disabled = box_preset != "Custom"
            custom_pos_disabled = position_preset != "Custom"
            st.radio("Legend orientation", ["Horizontal", "Vertical"], horizontal=True, key="legend_orientation", disabled=custom_box_disabled)
            c1, c2 = st.columns(2)
            c1.number_input("Custom X", min_value=-1.0, max_value=2.0, value=0.5, step=0.05, key="legend_custom_x", disabled=custom_pos_disabled)
            c2.number_input("Custom Y", min_value=-1.0, max_value=2.0, value=-0.20, step=0.05, key="legend_custom_y", disabled=custom_pos_disabled)
            s1, s2 = st.columns(2)
            s1.number_input("Box width (px)", min_value=80, max_value=1200, value=520, step=20, key="legend_box_width", disabled=custom_box_disabled)
            s2.number_input("Box height (%)", min_value=10, max_value=100, value=35, step=5, key="legend_box_height_percent", disabled=custom_box_disabled)
            st1, st2 = st.columns(2)
            st1.number_input("Border width", min_value=0.0, max_value=10.0, value=1.0, step=0.5, key="legend_border_width")
            st2.number_input("Legend font size", min_value=8, max_value=30, value=12, step=1, key="legend_font_size")
            col1, col2 = st.columns(2)
            col1.color_picker("Background", value="#FFFFFF", key="legend_background_color")
            col2.color_picker("Border", value="#000000", key="legend_border_color")
            st.slider("Background opacity", min_value=0.0, max_value=1.0, value=0.90, step=0.05, key="legend_background_opacity")
            st.checkbox("Show legend", value=True, key="legend_visible")
    return family, size


def create_editable_interactive_html(figure):
    html_figure = go.Figure(figure)
    html_figure.update_xaxes(rangeslider={"visible": False}, fixedrange=False)
    html_figure.update_yaxes(fixedrange=False)
    apply_graph_style(html_figure, html_figure.layout.font.family or "Times New Roman", html_figure.layout.font.size or 12)
    config = {
        "editable": True,
        "edits": {"annotationPosition": True, "annotationText": True, "axisTitleText": True, "legendPosition": True, "legendText": True, "shapePosition": True, "titleText": True},
        "displaylogo": False, "scrollZoom": True, "responsive": True,
        "toImageButtonOptions": {"format": "png", "scale": 2},
    }
    html = pio.to_html(html_figure, include_plotlyjs=True, full_html=True, config=config, div_id="editable_plot")
    controls = """
<style>
body { margin:0; background:#fff; font-family:'Times New Roman',serif; }
#graph_editor_panel { margin:10px auto; padding:10px 12px; width:calc(100% - 44px); border:1.5px solid #000; background:#f7f7f7; box-sizing:border-box; display:flex; flex-wrap:wrap; gap:8px 12px; align-items:end; }
#graph_editor_panel label { font-weight:bold; font-size:12px; }
#graph_editor_panel input,#graph_editor_panel select,#graph_editor_panel button { font-family:inherit; font-size:12px; padding:4px 6px; }
#editable_plot { margin:10px 20px 20px 20px; border:2px solid #000; box-sizing:border-box; }
.editor_field { display:flex; flex-direction:column; gap:2px; }
.grid_option { display:flex; align-items:center; gap:5px; padding-bottom:5px; }
.legend_controls { border-left:3px solid #555; padding-left:10px; display:flex; flex-wrap:wrap; gap:8px 12px; align-items:end; }
</style>
<div id="graph_editor_panel">
<div class="editor_field"><label>X minimum</label><input id="x_min" type="number" step="any"></div>
<div class="editor_field"><label>X maximum</label><input id="x_max" type="number" step="any"></div>
<div class="editor_field"><label>Y minimum</label><input id="y_min" type="number" step="any"></div>
<div class="editor_field"><label>Y maximum</label><input id="y_max" type="number" step="any"></div>
<div class="editor_field"><label>Font</label><select id="font_family"><option>Times New Roman</option><option>Arial</option><option>Calibri</option><option>Georgia</option></select></div>
<div class="editor_field"><label>Font size</label><input id="font_size" type="number" min="8" max="40" value="12"></div>
<div class="grid_option"><input id="chart_title_bold" type="checkbox"><label for="chart_title_bold">Bold chart title</label></div>
<div class="grid_option"><input id="axis_titles_bold" type="checkbox"><label for="axis_titles_bold">Bold axis titles</label></div>
<div class="grid_option"><input id="axis_numbers_bold" type="checkbox"><label for="axis_numbers_bold">Bold axis numbers</label></div>
<div class="grid_option"><input id="x_grid" type="checkbox" checked><label for="x_grid">X-axis gridlines</label></div>
<div class="grid_option"><input id="y_grid" type="checkbox" checked><label for="y_grid">Y-axis gridlines</label></div>
<div class="grid_option"><input id="y2_grid" type="checkbox"><label for="y2_grid">Secondary Y-axis gridlines</label></div>
<div class="legend_controls">
<div class="editor_field"><label>Legend shape</label><select id="legend_shape"><option>Horizontal rectangle</option><option>Vertical rectangle</option><option>Compact square</option><option>Wide rectangle</option><option>Custom</option></select></div>
<div class="editor_field"><label>Orientation</label><select id="legend_orientation"><option value="h">Horizontal</option><option value="v">Vertical</option></select></div>
<div class="editor_field"><label>Legend X</label><input id="legend_x" type="number" step="0.05" value="0.5"></div>
<div class="editor_field"><label>Legend Y</label><input id="legend_y" type="number" step="0.05" value="-0.2"></div>
<div class="editor_field"><label>Width (px)</label><input id="legend_width" type="number" min="80" max="1200" value="520"></div>
<div class="editor_field"><label>Height (%)</label><input id="legend_height" type="number" min="10" max="100" value="35"></div>
<div class="editor_field"><label>Legend font</label><input id="legend_font_size" type="number" min="8" max="40" value="12"></div>
<div class="editor_field"><label>Border width</label><input id="legend_border_width" type="number" min="0" max="10" step="0.5" value="1"></div>
<div class="editor_field"><label>Background</label><input id="legend_bg" type="color" value="#ffffff"></div>
<div class="editor_field"><label>Opacity</label><input id="legend_bg_opacity" type="number" min="0" max="1" step="0.05" value="0.90"></div>
<div class="editor_field"><label>Border</label><input id="legend_border" type="color" value="#000000"></div>
<div class="grid_option"><input id="legend_show" type="checkbox" checked><label for="legend_show">Show legend</label></div>
<button id="apply_legend_settings">Apply legend</button><button id="reset_legend_settings">Reset legend</button>
</div>
<button id="apply_graph_settings">Apply axes, font and bold</button><button id="auto_scale">Auto scale</button>
<span><b>Tip:</b> drag the title, legend and annotations directly in the graph.</span>
</div>
<script>
window.addEventListener('load',function(){
 const plot=document.getElementById('editable_plot'),layout=plot.layout||{};
 const xr=layout.xaxis&&layout.xaxis.range?layout.xaxis.range:[],yr=layout.yaxis&&layout.yaxis.range?layout.yaxis.range:[];
 if(xr.length===2){x_min.value=xr[0];x_max.value=xr[1];} if(yr.length===2){y_min.value=yr[0];y_max.value=yr[1];}
 if(layout.font&&layout.font.family)font_family.value=layout.font.family; if(layout.font&&layout.font.size)font_size.value=layout.font.size;
 const fontIsBold=function(font){ if(!font)return false; const w=font.weight; return w==='bold'||w===700||w==='700'||w===800||w===900; };
 const parseColorWithAlpha=function(val,fallbackHex,fallbackAlpha){
  if(!val)return{hex:fallbackHex,alpha:fallbackAlpha};
  const s=String(val).trim();
  if(/^#[0-9a-f]{6}$/i.test(s))return{hex:s.toLowerCase(),alpha:1};
  const m=s.match(/rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([0-9.]+))?\s*\)/i);
  if(m){const toHex=function(n){return Math.max(0,Math.min(255,parseInt(n,10))).toString(16).padStart(2,'0');};return{hex:'#'+toHex(m[1])+toHex(m[2])+toHex(m[3]),alpha:m[4]!==undefined?parseFloat(m[4]):1};}
  return{hex:fallbackHex,alpha:fallbackAlpha};
 };
 const hexToRgba=function(hex,alpha){
  const clean=String(hex||'#ffffff').replace('#','');
  const r=parseInt(clean.slice(0,2),16),g=parseInt(clean.slice(2,4),16),b=parseInt(clean.slice(4,6),16),a=Math.max(0,Math.min(1,Number.isNaN(alpha)?0.9:alpha));
  return 'rgba('+(Number.isNaN(r)?255:r)+','+(Number.isNaN(g)?255:g)+','+(Number.isNaN(b)?255:b)+','+a.toFixed(3)+')';
 };
 chart_title_bold.checked=fontIsBold(layout.title&&layout.title.font);
 axis_titles_bold.checked=fontIsBold(layout.xaxis&&layout.xaxis.title&&layout.xaxis.title.font)||fontIsBold(layout.yaxis&&layout.yaxis.title&&layout.yaxis.title.font);
 axis_numbers_bold.checked=fontIsBold(layout.xaxis&&layout.xaxis.tickfont)||fontIsBold(layout.yaxis&&layout.yaxis.tickfont);
 x_grid.checked=!(layout.xaxis&&layout.xaxis.showgrid===false); y_grid.checked=!(layout.yaxis&&layout.yaxis.showgrid===false); y2_grid.checked=!!(layout.yaxis2&&layout.yaxis2.showgrid===true);
 if(!(layout.yaxis2)){y2_grid.disabled=true;y2_grid.parentElement.style.opacity='0.5';}
 const lg=layout.legend||{};
 legend_orientation.value=lg.orientation||'h'; legend_x.value=(lg.x===undefined?0.5:lg.x); legend_y.value=(lg.y===undefined?-0.2:lg.y);
 legend_font_size.value=(lg.font&&lg.font.size)||12; legend_border_width.value=(lg.borderwidth===undefined?1:lg.borderwidth);
 legend_show.checked=(layout.showlegend!==false); legend_height.value=Math.round((lg.maxheight||0.35)*100); legend_width.value=(lg.entrywidth||170)*3;
 const bgParsed=parseColorWithAlpha(lg.bgcolor,'#ffffff',0.9); legend_bg.value=bgParsed.hex; legend_bg_opacity.value=bgParsed.alpha.toFixed(2);
 legend_border.value=parseColorWithAlpha(lg.bordercolor,'#000000',1).hex;
 const legendPresets={'Horizontal rectangle':['h',520,35],'Vertical rectangle':['v',240,70],'Compact square':['v',260,45],'Wide rectangle':['h',900,28]};
 legend_shape.onchange=function(){const p=legendPresets[legend_shape.value];if(p){legend_orientation.value=p[0];legend_width.value=p[1];legend_height.value=p[2];}};
 apply_legend_settings.onclick=function(){
  const orient=legend_orientation.value,w=Math.max(80,parseInt(legend_width.value||'520')),h=Math.max(10,Math.min(100,parseInt(legend_height.value||'35'))),lx=parseFloat(legend_x.value),ly=parseFloat(legend_y.value),lfs=parseInt(legend_font_size.value||'12'),bw=parseFloat(legend_border_width.value||'0'),op=parseFloat(legend_bg_opacity.value);
  const u={'showlegend':legend_show.checked,'legend.orientation':orient,'legend.x':Number.isNaN(lx)?0.5:lx,'legend.y':Number.isNaN(ly)?-0.2:ly,'legend.xanchor':'center','legend.yanchor':'top','legend.font.size':lfs,'legend.bgcolor':hexToRgba(legend_bg.value,op),'legend.bordercolor':legend_border.value,'legend.borderwidth':bw,'legend.maxheight':h/100,'legend.itemsizing':'constant'};
  if(orient==='h'){u['legend.entrywidth']=Math.max(40,Math.round(w/3));u['legend.entrywidthmode']='pixels';}
  Plotly.relayout(plot,u);
 };
 reset_legend_settings.onclick=function(){
  legend_shape.value='Horizontal rectangle';legend_orientation.value='h';legend_x.value='0.5';legend_y.value='-0.2';legend_width.value='520';legend_height.value='35';legend_font_size.value='12';legend_border_width.value='1';legend_bg.value='#ffffff';legend_bg_opacity.value='0.90';legend_border.value='#000000';legend_show.checked=true;apply_legend_settings.click();
 };
 apply_graph_settings.onclick=function(){
  const xmin=parseFloat(x_min.value),xmax=parseFloat(x_max.value),ymin=parseFloat(y_min.value),ymax=parseFloat(y_max.value),family=font_family.value,size=parseInt(font_size.value||'12');
  const tw=chart_title_bold.checked?700:400,atw=axis_titles_bold.checked?700:400,anw=axis_numbers_bold.checked?700:400;
  const u={'font.family':family,'font.size':size,'title.font.family':family,'title.font.size':size,'title.font.weight':tw,'legend.font.family':family,'xaxis.tickfont.family':family,'xaxis.tickfont.size':size,'xaxis.tickfont.weight':anw,'xaxis.title.font.family':family,'xaxis.title.font.size':size,'xaxis.title.font.weight':atw,'yaxis.tickfont.family':family,'yaxis.tickfont.size':size,'yaxis.tickfont.weight':anw,'yaxis.title.font.family':family,'yaxis.title.font.size':size,'yaxis.title.font.weight':atw,'xaxis.showgrid':x_grid.checked,'yaxis.showgrid':y_grid.checked};
  if(layout.yaxis2){u['yaxis2.showgrid']=y2_grid.checked;u['yaxis2.tickfont.family']=family;u['yaxis2.tickfont.size']=size;u['yaxis2.tickfont.weight']=anw;u['yaxis2.title.font.family']=family;u['yaxis2.title.font.size']=size;u['yaxis2.title.font.weight']=atw;}
  if(!Number.isNaN(xmin)&&!Number.isNaN(xmax)&&xmin<xmax)u['xaxis.range']=[xmin,xmax]; if(!Number.isNaN(ymin)&&!Number.isNaN(ymax)&&ymin<ymax)u['yaxis.range']=[ymin,ymax]; Plotly.relayout(plot,u);
 };
 auto_scale.onclick=function(){Plotly.relayout(plot,{'xaxis.autorange':true,'yaxis.autorange':true});x_min.value='';x_max.value='';y_min.value='';y_max.value='';};
});
</script>
"""
    injected = re.sub(r"<body[^>]*>", lambda m: m.group(0) + controls, html, count=1, flags=re.IGNORECASE)
    return injected.encode("utf-8")


def _write_styled_sheet(writer, frame, sheet_name):
    safe_sheet = sheet_name[:31]
    frame.to_excel(writer, safe_sheet, index=False)
    ws = writer.book[safe_sheet]
    ws.freeze_panes = "A2"
    ws.sheet_view.showGridLines = False
    if ws.max_row >= 1 and ws.max_column >= 1:
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.font = cell.font.copy(bold=True, color="FFFFFF")
            cell.fill = cell.fill.copy(fill_type="solid", fgColor="1F4E78")

    sample = frame.head(EXCEL_WIDTH_SAMPLE_ROWS)
    for col_idx, col_name in enumerate(frame.columns, start=1):
        header_len = len(str(col_name))
        data_len = int(sample[col_name].astype(str).str.len().max()) if not sample.empty else 0
        ws.column_dimensions[ws.cell(row=1, column=col_idx).column_letter].width = min(max(header_len, data_len) + 2, 40)


def make_excel(
    batch, overview, summaries, settings, datalog, diagnostics, rejected,
    process_ranges, wetting_rise_table, mixing_pressure_table,
    blending_pressure_table, premix_prepared, premix_blocks, premix_pairs,
    premix_prediction, premix_summary,
    premix_updated_prepared, premix_updated_blocks, premix_updated_pairs,
    premix_updated_prediction, premix_updated_summary,
    premix_attempt_comparison, premix_summary_comparison,
):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        sheets = [
            ("Batch Details", pd.DataFrame([batch])),
            ("Process Overview", overview),
            ("Process Summary", summaries),
            ("Recipe Settings", settings),
            ("Process Page Ranges", process_ranges),
            ("Wetting Rise Time", wetting_rise_table),
            ("Mixing Max Pressure", mixing_pressure_table),
            ("Blending Max Pressure", blending_pressure_table),
            ("Premix Calculated Datalog", premix_prepared),
            ("Premix Direction Blocks", premix_blocks),
            ("Premix Bidirectional", premix_pairs),
            ("Premix Prediction", premix_prediction),
            ("Premix Volume Summary", premix_summary),
            ("Premix Upd Calculated Datalog", premix_updated_prepared),
            ("Premix Upd Direction Blocks", premix_updated_blocks),
            ("Premix Upd Bidirectional", premix_updated_pairs),
            ("Premix Upd Prediction", premix_updated_prediction),
            ("Premix Upd Volume Summary", premix_updated_summary),
            ("Premix Diff Attempts", premix_attempt_comparison),
            ("Premix Diff Summary", premix_summary_comparison),
            ("Datalog Diagnostics", diagnostics),
            ("Rejected Rows", rejected),
        ]
        for stage in STAGES:
            sheets.append((f"{stage.title()} Datalog", datalog[datalog["Stage"].eq(stage)] if not datalog.empty else pd.DataFrame()))
        for sheet_name, frame in sheets:
            _write_styled_sheet(writer, frame, sheet_name)
    return output.getvalue()


@st.cache_data(show_spinner=False, ttl=CACHE_TTL_SECONDS, max_entries=CACHE_MAX_REPORTS)
def process_uploaded_report(file_name, pdf_bytes, schema_version, extraction_engine):
    _ = schema_version
    overall_start = time.perf_counter()
    stage_timings = []

    def record_timing(stage_name, stage_start, details=""):
        elapsed = time.perf_counter() - stage_start
        stage_timings.append({
            "Processing Stage": stage_name, "Elapsed Time (s)": round(elapsed, 3),
            "Elapsed Time": f"{elapsed / 60:.2f} min" if elapsed >= 60 else f"{elapsed:.2f} sec",
            "Details": details,
        })

    stage_start = time.perf_counter()
    pages = extract_pages(pdf_bytes, extraction_engine)
    page_count = len(pages)
    record_timing("PDF text extraction", stage_start, f"{page_count:,} pages | {extraction_engine}")

    stage_start = time.perf_counter()
    batch = parse_batch_details(pages)
    overview = parse_process_overview(pages)
    summaries = parse_process_summaries(pages)
    settings = parse_recipe_settings(pages, summaries)
    premixing_recipe_values = get_premixing_recipe_values(settings)
    record_timing("Report headers and recipe settings", stage_start, f"{len(summaries):,} process runs | {len(settings):,} settings")

    stage_start = time.perf_counter()
    datalog, diagnostics, rejected_rows, process_ranges = parse_datalogs(pages, summaries)
    del pages
    record_timing("Datalog extraction", stage_start, f"{len(datalog):,} rows | {len(rejected_rows):,} rejected")

    stage_start = time.perf_counter()
    wetting_data = datalog[datalog["Stage"].eq("WETTING")].copy() if not datalog.empty else pd.DataFrame()
    wetting_rise_table = build_wetting_rise_time_table(wetting_data)
    record_timing("Wetting calculations", stage_start, f"{len(wetting_data):,} input rows | {len(wetting_rise_table):,} results")

    stage_start = time.perf_counter()
    mixing_data = datalog[datalog["Stage"].eq("MIXING")].copy() if not datalog.empty else pd.DataFrame()
    mixing_pressure_table = build_mixing_max_pressure_table(assign_mixing_runs_from_summaries(mixing_data, summaries))
    record_timing("Mixing calculations", stage_start, f"{len(mixing_data):,} input rows | {len(mixing_pressure_table):,} cycle results")

    stage_start = time.perf_counter()
    blending_data = datalog[datalog["Stage"].eq("BLENDING")].copy() if not datalog.empty else pd.DataFrame()
    blending_pressure_table = build_blending_max_pressure_table(blending_data)
    record_timing("Blending calculations", stage_start, f"{len(blending_data):,} input rows | {len(blending_pressure_table):,} cycle results")

    premixing_data = datalog[datalog["Stage"].eq("PREMIXING")].copy() if not datalog.empty else pd.DataFrame()

    # 1) Present Premixing pipeline
    stage_start = time.perf_counter()
    premix_prepared = prepare_premixing_engineering_data(premixing_data)
    premix_blocks = summarize_premixing_directional_blocks(premix_prepared)
    premix_pairs = pair_premixing_bidirectional_attempts(premix_blocks)
    premix_prediction = reverse_predict_premixing_volume_step(
        premix_pairs, premixing_recipe_values["volume_step_ml"],
        premixing_recipe_values["pressure_step_bar"], premixing_recipe_values["repeat_cycles"],
    )
    if not premix_pairs.empty and not premix_prediction.empty:
        vmap = premix_prediction[["Extruder", "Run Number", "Bidirectional Attempt ID", "Volume step size (mL)", "Volume Step Rule"]].drop_duplicates(["Extruder", "Run Number", "Bidirectional Attempt ID"])
        premix_pairs = premix_pairs.merge(vmap, on=["Extruder", "Run Number", "Bidirectional Attempt ID"], how="left")
    premix_summary = build_premixing_volume_step_summary(premix_prediction)
    record_timing("Premixing calculations (present)", stage_start, f"{len(premixing_data):,} input rows | {len(premix_prediction):,} attempts")

    # 2) Updated Appendix E PLC state-machine Premixing pipeline
    stage_start = time.perf_counter()
    premix_updated_prepared = prepare_premixing_engineering_data_updated(premixing_data)
    premix_updated_blocks = summarize_premixing_directional_blocks_updated(premix_updated_prepared)
    premix_updated_pairs = pair_premixing_bidirectional_attempts_updated(premix_updated_blocks)
    premix_updated_pairs = attach_premixing_plc_step_flags(premix_updated_pairs, premix_updated_prepared)
    premix_updated_prediction = reverse_predict_premixing_volume_step_updated(
        premix_updated_pairs, premixing_recipe_values["volume_step_ml"],
        premixing_recipe_values["pressure_step_bar"], premixing_recipe_values["repeat_cycles"],
        profiles_by_run=premixing_recipe_values.get("profiles_by_run"),
        initial_pressure_bar=premixing_recipe_values.get("initial_pressure_bar"),
        max_pressure_bar=premixing_recipe_values.get("max_pressure_bar"),
    )
    if not premix_updated_pairs.empty and not premix_updated_prediction.empty:
        umap = premix_updated_prediction[["Extruder", "Run Number", "Bidirectional Attempt ID", "Volume step size (mL)", "Pressure Step (bar)", "Volume Step Rule"]].drop_duplicates(["Extruder", "Run Number", "Bidirectional Attempt ID"])
        premix_updated_pairs = premix_updated_pairs.merge(umap, on=["Extruder", "Run Number", "Bidirectional Attempt ID"], how="left")
    premix_updated_summary = build_premixing_volume_step_summary(premix_updated_prediction)
    premix_attempt_comparison = build_premixing_attempt_comparison(premix_prediction, premix_updated_prediction)
    premix_summary_comparison = build_premixing_summary_comparison(premix_summary, premix_updated_summary)
    record_timing("Premixing calculations (updated + diff)", stage_start, f"{len(premix_updated_prediction):,} attempts | {len(premix_attempt_comparison):,} compared")

    total_elapsed = time.perf_counter() - overall_start
    stage_timings.append({
        "Processing Stage": "TOTAL PROCESSING TIME", "Elapsed Time (s)": round(total_elapsed, 3),
        "Elapsed Time": f"{total_elapsed / 60:.2f} min" if total_elapsed >= 60 else f"{total_elapsed:.2f} sec",
        "Details": f"{page_count:,} PDF pages processed",
    })
    return {
        "file_name": file_name, "page_count": page_count, "batch": batch,
        "overview": overview, "summaries": summaries, "settings": settings,
        "datalog": datalog, "diagnostics": diagnostics, "rejected_rows": rejected_rows,
        "process_ranges": process_ranges, "wetting_rise_table": wetting_rise_table,
        "mixing_pressure_table": mixing_pressure_table, "blending_pressure_table": blending_pressure_table,
        "premix_prepared": premix_prepared, "premix_blocks": premix_blocks,
        "premix_pairs": premix_pairs, "premix_prediction": premix_prediction, "premix_summary": premix_summary,
        "premix_updated_prepared": premix_updated_prepared, "premix_updated_blocks": premix_updated_blocks,
        "premix_updated_pairs": premix_updated_pairs, "premix_updated_prediction": premix_updated_prediction,
        "premix_updated_summary": premix_updated_summary,
        "premix_attempt_comparison": premix_attempt_comparison,
        "premix_summary_comparison": premix_summary_comparison,
        "premixing_recipe_values": premixing_recipe_values,
        "premixing_step_volume_ml": float(premixing_recipe_values["volume_step_ml"]),
        "processing_timings": pd.DataFrame(stage_timings),
        "total_processing_seconds": round(total_elapsed, 3),
    }


def result_to_excel(result):
    return make_excel(
        result["batch"], result["overview"], result["summaries"],
        result["settings"], result["datalog"], result["diagnostics"],
        result["rejected_rows"], result["process_ranges"],
        result["wetting_rise_table"], result["mixing_pressure_table"],
        result["blending_pressure_table"], result["premix_prepared"],
        result["premix_blocks"], result["premix_pairs"],
        result["premix_prediction"], result["premix_summary"],
        result["premix_updated_prepared"], result["premix_updated_blocks"],
        result["premix_updated_pairs"], result["premix_updated_prediction"],
        result["premix_updated_summary"],
        result["premix_attempt_comparison"], result["premix_summary_comparison"],
    )


def safe_output_name(value):
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._")
    return cleaned or "batch"


def uploaded_report_fingerprint(uploaded_file):
    cache = st.session_state.setdefault("upload_fingerprints", {})
    cache_key = getattr(uploaded_file, "file_id", None) or (uploaded_file.name, uploaded_file.size)
    if cache_key not in cache:
        digest = hashlib.sha256(uploaded_file.getvalue()).hexdigest()[:16]
        cache[cache_key] = f"{safe_output_name(Path(uploaded_file.name).stem)}_{digest}"
    return cache[cache_key]


def main():
    if st.session_state.get("active_app_schema_version") != APP_SCHEMA_VERSION:
        st.cache_data.clear()
        st.session_state["active_app_schema_version"] = APP_SCHEMA_VERSION
        for state_key in ("pdf_processing_status", "pdf_processing_errors", "upload_fingerprints"):
            st.session_state.pop(state_key, None)

    st.title("🧪 Complete Batch Process Report Extractor")
    st.caption(
        "Upload and analyze one or more batch-cycle PDF reports. Each file is "
        "processed independently so a failure in one report does not stop the others."
    )
    graph_font_family, graph_font_size = graph_display_controls()
    style_sig = graph_style_signature(graph_font_family, graph_font_size)

    extraction_engine = st.selectbox(
        "PDF extraction engine",
        options=["Fastest - Poppler pdftotext", "Ultra Fast - PyMuPDF text", "Layout - PyMuPDF words", "Compatibility - pypdf"],
        index=0,
        help="Fastest Poppler is recommended for very large reports. Automatically falls back to PyMuPDF if unavailable.",
    )
    if extraction_engine == "Compatibility - pypdf":
        st.warning("Compatibility - pypdf is very slow for large reports. Prefer Poppler or PyMuPDF.")

    uploaded_files = st.file_uploader("Upload Batch Cycle Report PDFs", type=["pdf"], accept_multiple_files=True)
    if not uploaded_files:
        st.info("Upload one or more batch-report PDFs to begin.")
        st.stop()
    if len(uploaded_files) > MAX_UPLOAD_FILES:
        st.error(f"Upload a maximum of {MAX_UPLOAD_FILES} PDF reports per processing run.")
        st.stop()

    st.session_state.setdefault("pdf_processing_status", {})
    st.session_state.setdefault("pdf_processing_errors", {})

    inventory_rows, file_options, file_fingerprints, file_status_keys = [], {}, {}, {}
    for file_index, uploaded_file in enumerate(uploaded_files, start=1):
        display_label = f"{file_index:02d}. {uploaded_file.name}"
        fingerprint = uploaded_report_fingerprint(uploaded_file)
        status_key = f"{fingerprint}|{extraction_engine}|{APP_SCHEMA_VERSION}"
        file_options[display_label] = uploaded_file
        file_fingerprints[display_label] = fingerprint
        file_status_keys[display_label] = status_key
        inventory_rows.append({
            "No.": file_index, "File Name": uploaded_file.name,
            "File Size (MB)": round(uploaded_file.size / (1024 * 1024), 2),
            "Status": st.session_state["pdf_processing_status"].get(status_key, "Ready to process"),
        })

    st.markdown("### Uploaded file inventory")
    st.dataframe(pd.DataFrame(inventory_rows), width="stretch", hide_index=True)

    selected_label = st.selectbox("Select one PDF to process", options=list(file_options), key="selected_pdf_to_process")
    selected_upload = file_options[selected_label]
    selected_fingerprint = file_fingerprints[selected_label]
    selected_status_key = file_status_keys[selected_label]
    selected_status = st.session_state["pdf_processing_status"].get(selected_status_key, "Ready to process")

    status_col, action_col, guidance_col = st.columns([1.1, 1.1, 2.2])
    if selected_status == "Processed":
        status_col.success("Status: Processed")
    elif selected_status == "Failed":
        status_col.error("Status: Failed")
    elif selected_status == "Processing":
        status_col.warning("Status: Processing")
    else:
        status_col.info("Status: Ready")

    action_hash = hashlib.sha256(selected_status_key.encode()).hexdigest()[:12]
    retry_requested = action_col.button("Retry Failed PDF", type="primary", width="stretch", key=f"retry_{action_hash}") if selected_status == "Failed" else False
    process_requested = action_col.button("Process Selected Report", type="primary", width="stretch", key=f"process_{action_hash}") if selected_status != "Failed" else False
    guidance_col.info("Only the selected PDF is processed. Switching back to an already-processed PDF restores cached results automatically.")

    selected_error = st.session_state["pdf_processing_errors"].get(selected_status_key)
    if selected_status == "Failed" and selected_error:
        st.error(f"Previous failure: {selected_error}")

    pdf_bytes = selected_upload.getvalue()
    selected_result_key = f"{selected_fingerprint}_{APP_SCHEMA_VERSION}_{extraction_engine}"

    if process_requested or retry_requested:
        st.session_state["pdf_processing_status"][selected_status_key] = "Processing"
        st.session_state["pdf_processing_errors"].pop(selected_status_key, None)
        processing_progress = st.progress(10, text=f"Reading {selected_upload.name} with {extraction_engine}...")
        with st.status(f"Processing {selected_upload.name}...", expanded=True) as status:
            try:
                selected_result = process_uploaded_report(selected_upload.name, pdf_bytes, APP_SCHEMA_VERSION, extraction_engine)
                st.session_state["pdf_processing_status"][selected_status_key] = "Processed"
                processing_progress.progress(100, text=f"Completed: {selected_upload.name}")
                status.update(label=f"Completed: {selected_upload.name}", state="complete", expanded=False)
            except Exception as error:
                error_message = f"{type(error).__name__}: {error}"
                st.session_state["pdf_processing_status"][selected_status_key] = "Failed"
                st.session_state["pdf_processing_errors"][selected_status_key] = error_message
                processing_progress.progress(100, text=f"Failed: {selected_upload.name}")
                status.update(label=f"Failed: {selected_upload.name}", state="error", expanded=True)
                st.error(error_message)
                gc.collect()
                st.stop()
            finally:
                gc.collect()
    elif selected_status == "Processed":
        with st.spinner(f"Loading processed report {selected_upload.name}..."):
            try:
                selected_result = process_uploaded_report(selected_upload.name, pdf_bytes, APP_SCHEMA_VERSION, extraction_engine)
            except Exception as error:
                st.session_state["pdf_processing_status"][selected_status_key] = "Failed"
                st.session_state["pdf_processing_errors"][selected_status_key] = f"{type(error).__name__}: {error}"
                st.error(f"{type(error).__name__}: {error}")
                st.stop()
    else:
        st.info("Click **Retry Failed PDF** to process again." if selected_status == "Failed" else "Select a PDF and click **Process Selected Report**.")
        st.stop()

    batch = selected_result["batch"]
    overview = selected_result["overview"]
    summaries = selected_result["summaries"]
    settings = selected_result["settings"]
    datalog = selected_result["datalog"]
    diagnostics = selected_result["diagnostics"]
    rejected_rows = selected_result["rejected_rows"]
    process_ranges = selected_result["process_ranges"]
    wetting_rise_table = selected_result["wetting_rise_table"]
    mixing_pressure_table = selected_result["mixing_pressure_table"]
    blending_pressure_table = selected_result["blending_pressure_table"]
    premix_blocks = selected_result["premix_blocks"]
    premix_pairs = selected_result["premix_pairs"]
    premix_prediction = selected_result["premix_prediction"]
    premix_summary = selected_result["premix_summary"]
    premix_updated_blocks = selected_result["premix_updated_blocks"]
    premix_updated_pairs = selected_result["premix_updated_pairs"]
    premix_updated_prediction = selected_result["premix_updated_prediction"]
    premix_updated_summary = selected_result["premix_updated_summary"]
    premix_attempt_comparison = selected_result["premix_attempt_comparison"]
    premix_summary_comparison = selected_result["premix_summary_comparison"]
    recipe_values = selected_result["premixing_recipe_values"]
    selected_premixing_step_volume_ml = recipe_values["volume_step_ml"]

    st.markdown("### Processed report summary")
    st.dataframe(pd.DataFrame([{
        "File Name": selected_result["file_name"],
        "Batch No.": batch.get("Batch no.") or "Batch number not found",
        "PDF Pages": selected_result["page_count"],
        "Process Runs": len(summaries), "Datalog Rows": len(datalog),
        "Rejected Rows": len(rejected_rows),
        "Volume Step (mL)": recipe_values["volume_step_ml"],
        "Pressure Step (bar)": recipe_values["pressure_step_bar"],
        "Repeat Cycles": recipe_values["repeat_cycles"],
        "Status": "Processed",
    }]), width="stretch", hide_index=True)

    timing_table = selected_result.get("processing_timings", pd.DataFrame())
    if not timing_table.empty:
        total_seconds = float(selected_result.get("total_processing_seconds", 0.0))
        t1, t2, t3 = st.columns(3)
        t1.metric("Total processing time", f"{total_seconds / 60:.2f} min" if total_seconds >= 60 else f"{total_seconds:.2f} sec")
        ext_s = timing_table.loc[timing_table["Processing Stage"].eq("PDF text extraction"), "Elapsed Time (s)"]
        dl_s = timing_table.loc[timing_table["Processing Stage"].eq("Datalog extraction"), "Elapsed Time (s)"]
        t2.metric("PDF extraction", f"{float(ext_s.iloc[0]):.2f} sec" if not ext_s.empty else "N/A")
        t3.metric("Datalog extraction", f"{float(dl_s.iloc[0]):.2f} sec" if not dl_s.empty else "N/A")
        with st.expander("Processing time by stage", expanded=False):
            st.dataframe(timing_table, width="stretch", hide_index=True)

    st.markdown("### Premixing values used in calculations")
    rc1, rc2, rc3 = st.columns(3)
    rc1.metric("Volume step size", f"{recipe_values['volume_step_ml']:g} mL")
    rc2.metric("Pressure step size", f"{recipe_values['pressure_step_bar']:g} bar")
    rc3.metric("Repeat cycle", f"{recipe_values['repeat_cycles']}")
    st.caption(recipe_values["source"])
    if recipe_values.get("selection_warning"):
        st.warning(recipe_values["selection_warning"])

    st.markdown(f"### Selected report: {selected_result['file_name']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PDF pages", f"{selected_result['page_count']:,}")
    c2.metric("Overview operations", f"{len(overview):,}")
    c3.metric("Target process runs", f"{len(summaries):,}")
    c4.metric("Datalog rows", f"{len(datalog):,}")
    st.subheader("Batch Details")
    st.dataframe(pd.DataFrame([batch]), width="stretch", hide_index=True)
    st.subheader("Process Overview Times")
    st.dataframe(overview, width="stretch", hide_index=True)
    st.subheader("Process Summary")
    st.dataframe(summaries, width="stretch", hide_index=True)

    analysis_sections = [
        "Recipe Settings",
        "Datalog Explorer",
        "Wetting Rise-Time Plot",
        "Mixing Max-Pressure Plots",
        "Blending Max-Pressure Plots",
        "Premixing Engineering Analysis",
        "premixing_updated",
        "Diagnostics",
    ]
    active_section = st.radio("Analysis section", options=analysis_sections, horizontal=True, key="active_analysis_section")

    if active_section == "Recipe Settings":
        st.dataframe(settings, width="stretch", hide_index=True, height=520)
        st.download_button("Download Recipe Settings CSV", settings.to_csv(index=False).encode("utf-8"), "recipe_settings.csv", "text/csv")

    elif active_section == "Datalog Explorer":
        if datalog.empty:
            st.warning("No datalog rows were extracted.")
        else:
            stage = st.selectbox("Stage", [x for x in STAGES if x in set(datalog["Stage"])])
            stage_data = datalog[datalog["Stage"].eq(stage)]
            extruders = sorted(stage_data["Extruder"].dropna().astype(int).unique())
            extruder = st.selectbox("Extruder", extruders) if len(extruders) else None
            view = stage_data[stage_data["Extruder"].eq(extruder)] if extruder is not None else stage_data
            available_runs = sorted(pd.to_numeric(view.get("Run Number", pd.Series(dtype="int64")), errors="coerce").dropna().astype(int).unique())
            if len(available_runs) > 1:
                selected_runs = st.multiselect("Run Number", available_runs, default=available_runs, format_func=lambda v: f"Run {v}")
                view = view[view["Run Number"].isin(selected_runs)]
            steps = sorted(view["Step Name"].dropna().unique())
            selected_steps = st.multiselect("Step Name", steps, default=steps)
            view = view[view["Step Name"].isin(selected_steps)].copy()
            stage_columns = ["Stage", "Machine", "Extruder", "Run Number", "Date & Time", "Step Name", "Source Page"] + DATALOG_COLUMNS[stage]
            view = view[[c for c in stage_columns if c in view.columns]].sort_values(["Run Number", "Date & Time", "Source Page"], kind="stable").reset_index(drop=True)
            view.insert(0, "Record No.", range(1, len(view) + 1))
            st.dataframe(view, width="stretch", hide_index=True, height=560)
            st.download_button("Download Filtered Datalog CSV", view.to_csv(index=False).encode("utf-8"), f"{stage.lower()}_extruder_{extruder}.csv", "text/csv")

    elif active_section == "Wetting Rise-Time Plot":
        st.markdown("#### Wetting Vacuum Rise-Time Analysis")
        limit = st.number_input("Rise time limit (Sec)", min_value=0.0, value=600.0, step=10.0)
        if wetting_rise_table.empty:
            st.warning("No Wetting timer-event table was generated.")
        else:
            available = sorted(wetting_rise_table["Extruder"].unique())
            selected = st.multiselect("Extruders", available, default=available)
            table_view = wetting_rise_table[wetting_rise_table["Extruder"].isin(selected)].copy()
            available_runs = sorted(table_view["Run Number"].dropna().astype(int).unique())
            if len(available_runs) > 1:
                selected_runs = st.multiselect("Wetting runs", available_runs, default=available_runs, format_func=lambda v: f"Run {v}", key="wetting_plot_runs")
                table_view = table_view[table_view["Run Number"].isin(selected_runs)].copy()
            else:
                selected_runs = available_runs
            st.dataframe(table_view, width="stretch", hide_index=True, height=430)
            batch_number = batch.get("Batch no.") or "Batch"
            fig = apply_graph_style(create_wetting_rise_time_plot(table_view, batch_number, limit), graph_font_family, graph_font_size)
            st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "scrollZoom": True, "toImageButtonOptions": {"format": "png", "filename": f"{batch_number}_wetting_rise_time", "height": 700, "width": 1200, "scale": 2}})
            x1, x2 = st.columns(2)
            x1.download_button("Download Rise-Time Table CSV", table_view.to_csv(index=False).encode("utf-8"), f"{batch_number}_wetting_rise_time.csv", "text/csv")
            wkey = f"generated_html_wetting_{APP_SCHEMA_VERSION}_{selected_fingerprint}_{style_sig}_{limit:.2f}_{','.join(map(str, selected))}_r{','.join(map(str, selected_runs))}"
            if x2.button("Prepare Interactive Plot HTML", key=f"prepare_{wkey}"):
                st.session_state[wkey] = create_editable_interactive_html(fig)
            if wkey in st.session_state:
                x2.download_button("Download Interactive Plot HTML", st.session_state[wkey], f"{batch_number}_wetting_rise_time_interactive.html", "text/html", key=f"download_{wkey}", on_click="ignore")

    elif active_section == "Mixing Max-Pressure Plots":
        st.markdown("#### Mixing Maximum Pressure by Extrusion Cycle")
        mixing_pressure_table = ensure_mixing_pressure_schema(mixing_pressure_table, datalog, summaries)
        if mixing_pressure_table.empty:
            st.warning("No directional Mixing pressure-cycle data were generated.")
        else:
            mixing_extruders = sorted(mixing_pressure_table["Extruder"].unique().astype(int))
            sel_ext = st.selectbox("Mixing extruder", mixing_extruders, key="mixing_plot_extruder")
            available_runs = sorted(pd.to_numeric(mixing_pressure_table.loc[mixing_pressure_table["Extruder"].eq(sel_ext), "Run Number"], errors="coerce").dropna().astype(int).unique()) or [1]
            sel_runs = st.multiselect("Mixing runs", options=available_runs, default=available_runs, format_func=lambda v: f"Run {v}", key="mixing_plot_runs")
            if not sel_runs:
                st.warning("Select at least one Mixing run to display the results.")
            else:
                avail_orifices = [o for o in ["5 mm", "3.8 mm", "2 mm", "1.5 mm"] if o in set(mixing_pressure_table.loc[mixing_pressure_table["Extruder"].eq(sel_ext) & mixing_pressure_table["Run Number"].isin(sel_runs), "Orifice"])]
                sel_orifices = st.multiselect("Extrusion stages", avail_orifices, default=avail_orifices, key="mixing_plot_orifices")
                mixing_view = mixing_pressure_table[mixing_pressure_table["Extruder"].eq(sel_ext) & mixing_pressure_table["Run Number"].isin(sel_runs) & mixing_pressure_table["Orifice"].isin(sel_orifices)].copy()
                st.dataframe(mixing_view, width="stretch", hide_index=True, height=360)

                bn = batch.get("Batch no.") or "Batch"
                combined_figs = {}
                orifice_styles = {
                    "5 mm": ("#0057B8", "#D62728", "circle", "diamond", "solid", "dash"),
                    "3.8 mm": ("#2E8B57", "#C2185B", "square", "triangle-up", "solid", "dot"),
                    "2 mm": ("#008B8B", "#8B4513", "cross", "triangle-down", "dashdot", "longdash"),
                    "1.5 mm": ("#7030A0", "#FF8C00", "star", "hexagon", "longdashdot", "dot"),
                }
                for orifice in sel_orifices:
                    stage_runs, combined_rows, offset = [], [], 0
                    for rn in sel_runs:
                        rd = mixing_pressure_table[mixing_pressure_table["Extruder"].eq(sel_ext) & mixing_pressure_table["Run Number"].eq(rn) & mixing_pressure_table["Orifice"].eq(orifice)].sort_values("Cycle").copy()
                        if rd.empty:
                            continue
                        stage_runs.append(rn)
                        rd["Original Cycle"] = rd["Cycle"].astype(int)
                        rd["Combined Cycle"] = rd["Original Cycle"] + offset
                        combined_rows.append(rd)
                        offset += int(rd["Original Cycle"].max())
                    if not combined_rows:
                        continue
                    sdata = pd.concat(combined_rows, ignore_index=True).sort_values(["Combined Cycle", "Run Number", "Original Cycle"], kind="stable")
                    rc, lc, rs, ls, rdsh, ldsh = orifice_styles.get(orifice, orifice_styles["5 mm"])
                    sfig = go.Figure()
                    for col, name, color, sym, dash, dcols in [
                        ("Max Pressure Left - Move Right (bar)", f"{orifice} | Loadcell Left Max | movement to accumulator right", rc, rs, rdsh, ["Run Number", "Original Cycle", "Move Right Start", "Move Right End", "Move Right Source Pages"]),
                        ("Max Pressure Right - Move Left (bar)", f"{orifice} | Loadcell Right Max | movement to accumulator left", lc, ls, ldsh, ["Run Number", "Original Cycle", "Move Left Start", "Move Left End", "Move Left Source Pages"]),
                    ]:
                        vals = sdata.dropna(subset=[col]).copy()
                        if vals.empty:
                            continue
                        custom = vals[dcols].copy()
                        for dc in dcols[2:4]:
                            custom[dc] = pd.to_datetime(custom[dc], errors="coerce").dt.strftime("%d-%m-%Y %H:%M:%S")
                        sfig.add_trace(go.Scatter(
                            x=vals["Combined Cycle"], y=vals[col], mode="lines+markers", name=name, customdata=custom.to_numpy(),
                            line={"color": color, "width": 3, "dash": dash}, marker={"color": color, "size": 9, "symbol": sym},
                            hovertemplate=f"<b>{name}</b><br>Combined cycle: %{{x}}<br>Run: %{{customdata[0]}}<br>Original cycle: %{{customdata[1]}}<br>Maximum pressure: %{{y:.2f}} bar<br>Start: %{{customdata[2]}}<br>End: %{{customdata[3]}}<br>Page(s): %{{customdata[4]}}<extra></extra>",
                        ))
                    max_c = int(sdata["Combined Cycle"].max())
                    max_p = sdata[["Max Pressure Left - Move Right (bar)", "Max Pressure Right - Move Left (bar)"]].max().max()
                    y_max = max(200, float(max_p) * 1.12) if pd.notna(max_p) else 200
                    boff = 0
                    for rn in stage_runs[:-1]:
                        boff += int(sdata.loc[sdata["Run Number"].eq(rn), "Original Cycle"].max())
                        sfig.add_vline(x=boff + 0.5, line_width=1, line_dash="dot", line_color="#808080")
                    rtext = ", ".join(f"Run {r}" for r in stage_runs)
                    sfig.update_layout(
                        title={"text": f"{bn}<br>EXTRUDER - {int(sel_ext)} | {rtext} | MIXING: Extrusion {orifice} cycles", "x": 0.5, "xanchor": "center"},
                        xaxis_title="<b>Combined Cycles Across Selected Runs</b>", yaxis_title="<b>Maximum Pressure (bar)</b>",
                        xaxis={"dtick": 1, "range": [0.5, max_c + 0.5]}, yaxis={"range": [0, y_max]},
                        hovermode="closest", height=700, margin={"l": 70, "r": 30, "t": 110, "b": 140},
                    )
                    apply_graph_style(sfig, graph_font_family, graph_font_size)
                    combined_figs[orifice] = sfig
                    st.markdown(f"##### Extruder {sel_ext} | {orifice} | {rtext}")
                    st.plotly_chart(sfig, width="stretch", config={"displaylogo": False, "scrollZoom": True}, key=f"mixing_chart_{sel_ext}_{'_'.join(map(str, stage_runs))}_{orifice}")

                mhtml = go.Figure()
                for orifice in sel_orifices:
                    if orifice in combined_figs:
                        for tr in combined_figs[orifice].data:
                            mhtml.add_trace(tr)
                mhtml.update_layout(title=f"{bn} | Extruder {sel_ext} | Mixing Max Pressure", xaxis_title="<b>Cycles</b>", yaxis_title="<b>Maximum Pressure (bar)</b>", hovermode="closest", height=700)
                apply_graph_style(mhtml, graph_font_family, graph_font_size)
                m1, m2 = st.columns(2)
                rtag = "_".join(map(str, sel_runs))
                m1.download_button("Download Mixing Max-Pressure Table CSV", mixing_view.to_csv(index=False).encode("utf-8"), f"{bn}_extruder_{sel_ext}_runs_{rtag}_mixing_max_pressure.csv", "text/csv")
                mkey = f"generated_html_mixing_{APP_SCHEMA_VERSION}_{selected_fingerprint}_{style_sig}_{sel_ext}_runs_{rtag}_{'_'.join(sel_orifices)}"
                if m2.button("Prepare Interactive Mixing HTML", key=f"prepare_{mkey}"):
                    st.session_state[mkey] = create_editable_interactive_html(mhtml)
                if mkey in st.session_state:
                    m2.download_button("Download Interactive Mixing Plot HTML", st.session_state[mkey], f"{bn}_extruder_{sel_ext}_runs_{rtag}_mixing_max_pressure.html", "text/html", key=f"download_{mkey}", on_click="ignore")

    elif active_section == "Blending Max-Pressure Plots":
        st.markdown("#### Blending Maximum Pressure by Cycle")
        if blending_pressure_table.empty:
            st.warning("No directional Blending pressure-cycle data were generated.")
        else:
            b_exts = sorted(blending_pressure_table["Extruder"].dropna().astype(int).unique())
            sel_b_ext = st.selectbox("Blending extruder", b_exts, key="blending_plot_extruder")
            b_runs = sorted(blending_pressure_table.loc[blending_pressure_table["Extruder"].eq(sel_b_ext), "Run Number"].dropna().astype(int).unique()) or [1]
            sel_b_run = st.selectbox("Blending run", b_runs, format_func=lambda v: f"Run {v}", key="blending_plot_run")
            avail_phases = [p for p in ["Pre-pH Blending", "Post-pH Blending"] if p in set(blending_pressure_table.loc[blending_pressure_table["Extruder"].eq(sel_b_ext) & blending_pressure_table["Run Number"].eq(sel_b_run), "Blending Phase"].astype(str))]
            sel_phases = st.multiselect("Blending phases", avail_phases, default=avail_phases, key="blending_plot_phases")
            bview = blending_pressure_table[blending_pressure_table["Extruder"].eq(sel_b_ext) & blending_pressure_table["Run Number"].eq(sel_b_run) & blending_pressure_table["Blending Phase"].astype(str).isin(sel_phases)].copy()
            st.dataframe(bview, width="stretch", hide_index=True, height=380)

            bn = batch.get("Batch no.") or "Batch"
            comb_b = go.Figure()
            bcolors, bsyms, bdashes, bidx = ["#0057B8", "#D62728", "#2E8B57", "#FF8C00"], ["circle", "diamond", "triangle-up", "square"], ["solid", "dash", "dot", "dashdot"], 0
            for phase in sel_phases:
                bfig = apply_graph_style(create_blending_pressure_plot(blending_pressure_table, sel_b_ext, sel_b_run, phase, bn), graph_font_family, graph_font_size)
                st.plotly_chart(bfig, width="stretch", config={"displaylogo": False, "scrollZoom": True}, key=f"blending_chart_{sel_b_ext}_{sel_b_run}_{phase}")
                for tr in create_blending_pressure_plot(blending_pressure_table, sel_b_ext, sel_b_run, phase, bn).data:
                    tr.name = f"{phase} | {tr.name}"
                    tr.line.color, tr.line.dash, tr.line.width = bcolors[bidx % 4], bdashes[bidx % 4], 3
                    tr.marker.color, tr.marker.symbol, tr.marker.size = bcolors[bidx % 4], bsyms[bidx % 4], 9
                    comb_b.add_trace(tr)
                    bidx += 1
            comb_b.update_layout(title=f"{bn} | Extruder {sel_b_ext} | Run {sel_b_run} | Blending Max Pressure", xaxis_title="<b>Cycles</b>", yaxis_title="<b>Maximum Pressure (bar)</b>", hovermode="closest", height=700)
            apply_graph_style(comb_b, graph_font_family, graph_font_size)
            b1, b2 = st.columns(2)
            b1.download_button("Download Blending Max-Pressure Table CSV", bview.to_csv(index=False).encode("utf-8"), f"{bn}_extruder_{sel_b_ext}_run_{sel_b_run}_blending_max_pressure.csv", "text/csv")
            bkey = f"generated_html_blending_{APP_SCHEMA_VERSION}_{selected_fingerprint}_{style_sig}_{sel_b_ext}_r{sel_b_run}_{'_'.join(sel_phases)}"
            if b2.button("Prepare Interactive Blending HTML", key=f"prepare_{bkey}"):
                st.session_state[bkey] = create_editable_interactive_html(comb_b)
            if bkey in st.session_state:
                b2.download_button("Download Interactive Blending Plot HTML", st.session_state[bkey], f"{bn}_extruder_{sel_b_ext}_run_{sel_b_run}_blending_max_pressure.html", "text/html", key=f"download_{bkey}", on_click="ignore")

    elif active_section == "Premixing Engineering Analysis":
        pressure_step_val = recipe_values["pressure_step_bar"]
        st.markdown("#### Premixing Predicted Volume-Step Analysis (Present Logic)")
        if premix_summary.empty:
            st.warning("No Premixing bidirectional volume-step analysis was generated.")
        else:
            p_exts = sorted(premix_summary["Extruder"].unique().astype(int))
            sel_p_ext = st.selectbox("Premixing extruder", p_exts, key="premixing_analysis_extruder")
            p_runs = sorted(premix_summary.loc[premix_summary["Extruder"].eq(sel_p_ext), "Run Number"].dropna().astype(int).unique()) or [1]
            sel_p_run = st.selectbox("Premixing run", p_runs, format_func=lambda v: f"Run {v}", key="premixing_analysis_run")
            sview = premix_summary[premix_summary["Extruder"].eq(sel_p_ext) & premix_summary["Run Number"].eq(sel_p_run)].copy()
            pmode = st.radio("Pressure to plot", options=["Actual Max Pressure", "Pressure Step"], horizontal=True, key="premixing_pressure_plot_mode")
            bn = batch.get("Batch no.") or "Batch"
            pfig = apply_graph_style(
                create_premixing_volume_step_plot(premix_summary, sel_p_ext, sel_p_run, bn, pmode, selected_premixing_step_volume_ml, pressure_step_val, "PRE-MIXING"),
                graph_font_family, graph_font_size,
            )
            st.plotly_chart(pfig, width="stretch", config={"displaylogo": False, "scrollZoom": True}, key=f"premix_chart_{sel_p_ext}_{sel_p_run}")
            st.dataframe(sview, width="stretch", hide_index=True, height=360)
            with st.expander("Directional movement blocks"):
                st.dataframe(premix_blocks[premix_blocks["Extruder"].eq(sel_p_ext) & premix_blocks["Run Number"].eq(sel_p_run)], width="stretch", hide_index=True, height=420)
            with st.expander("Improved bidirectional pairing"):
                st.dataframe(premix_pairs[premix_pairs["Extruder"].eq(sel_p_ext) & premix_pairs["Run Number"].eq(sel_p_run)], width="stretch", hide_index=True, height=420)
            with st.expander("Reverse-predicted volume and pressure sequence"):
                st.dataframe(premix_prediction[premix_prediction["Extruder"].eq(sel_p_ext) & premix_prediction["Run Number"].eq(sel_p_run)], width="stretch", hide_index=True, height=450)
            p1, p2 = st.columns(2)
            p1.download_button("Download Premixing Volume-Step Summary CSV", sview.to_csv(index=False).encode("utf-8"), f"{bn}_extruder_{sel_p_ext}_run_{sel_p_run}_premixing_summary.csv", "text/csv")
            pkey = f"generated_html_premix_{APP_SCHEMA_VERSION}_{selected_fingerprint}_{style_sig}_{sel_p_ext}_r{sel_p_run}_{pmode}_{selected_premixing_step_volume_ml}"
            if p2.button("Prepare Interactive Premixing HTML", key=f"prepare_{pkey}"):
                st.session_state[pkey] = create_editable_interactive_html(pfig)
            if pkey in st.session_state:
                p2.download_button("Download Interactive Premixing Plot HTML", st.session_state[pkey], f"{bn}_extruder_{sel_p_ext}_run_{sel_p_run}_premixing_plot.html", "text/html", key=f"download_{pkey}", on_click="ignore")

    elif active_section == "premixing_updated":
        st.markdown("#### premixing_updated (Appendix E 028500-SDS-06 PLC State-Machine Logic)")
        st.caption(
            f"Cylinder diameter = {PREMIXING_CYLINDER_DIAMETER_MM:g} mm. Step 0 initializes "
            "Actual set volume = Volume step size, Actual set pressure = Pressure step size, CurrentCycle = 1. "
            "Step 30/35 moves L-to-R by 1xV; Step 60/65 moves R-to-L by 2xV; Step 90 branches to Step 110 "
            "(Volume += dV, Cycle = 1) when both positions are reached, or Step 100 (Repeat or Pressure += dP & Cycle = 1)."
        )
        if premix_updated_summary.empty:
            st.warning("No updated Premixing volume-step analysis was generated.")
        else:
            upd_extruders = sorted(premix_updated_summary["Extruder"].unique().astype(int))
            sel_u_ext = st.selectbox("Premixing extruder (updated)", upd_extruders, key="premixing_updated_extruder")
            upd_runs = sorted(premix_updated_summary.loc[premix_updated_summary["Extruder"].eq(sel_u_ext), "Run Number"].dropna().astype(int).unique()) or [1]
            sel_u_run = st.selectbox("Premixing run (updated)", upd_runs, format_func=lambda v: f"Run {v}", key="premixing_updated_run")

            active_prof = recipe_values.get("profiles_by_run", {}).get((int(sel_u_ext), int(sel_u_run)))
            run_vol_step_ml = active_prof["volume_step_ml"] if active_prof else selected_premixing_step_volume_ml
            run_press_step_bar = active_prof["pressure_step_bar"] if active_prof else recipe_values["pressure_step_bar"]
            run_repeat_cycles = active_prof["repeat_cycles"] if active_prof else recipe_values["repeat_cycles"]

            u_c1, u_c2, u_c3 = st.columns(3)
            u_c1.metric("Run Volume Step", f"{run_vol_step_ml:g} mL")
            u_c2.metric("Run Pressure Step", f"{run_press_step_bar:g} bar")
            u_c3.metric("Run Repeat Cycles", f"{run_repeat_cycles}")

            upd_sview = premix_updated_summary[premix_updated_summary["Extruder"].eq(sel_u_ext) & premix_updated_summary["Run Number"].eq(sel_u_run)].copy()
            umode = st.radio("Pressure to plot (updated)", options=["Actual Max Pressure", "Pressure Step"], horizontal=True, key="premixing_updated_pressure_plot_mode")
            bn = batch.get("Batch no.") or "Batch"
            ufig = apply_graph_style(
                create_premixing_volume_step_plot(premix_updated_summary, sel_u_ext, sel_u_run, bn, umode, run_vol_step_ml, run_press_step_bar, "PRE-MIXING (UPDATED)"),
                graph_font_family, graph_font_size,
            )
            st.plotly_chart(ufig, width="stretch", config={"displaylogo": False, "scrollZoom": True}, key=f"premix_updated_chart_{sel_u_ext}_{sel_u_run}")
            st.dataframe(upd_sview, width="stretch", hide_index=True, height=360)

            st.markdown("---")
            st.markdown("#### Side-by-Side Comparison: Present vs. Updated (Appendix E) Logic")
            st.caption(
                "Yellow = Volume Step / Attempt count difference | Red = Pressure Step difference | "
                "Blue = Attempt/Step present in only one method | Green = Exact match."
            )
            att_diff_view = premix_attempt_comparison[
                premix_attempt_comparison["Extruder"].eq(sel_u_ext) & premix_attempt_comparison["Run Number"].eq(sel_u_run)
            ].copy()
            sum_diff_view = premix_summary_comparison[
                premix_summary_comparison["Extruder"].eq(sel_u_ext) & premix_summary_comparison["Run Number"].eq(sel_u_run)
            ].copy()

            if att_diff_view.empty:
                st.info("No comparable attempts available for this Extruder and Run.")
            else:
                total_att = len(att_diff_view)
                vol_diffs = int(att_diff_view["Difference Type"].str.contains("Volume", na=False).sum())
                press_diffs = int(att_diff_view["Difference Type"].str.contains("Pressure", na=False).sum())
                unmatched = int(att_diff_view["Difference Type"].isin(["Present Only", "Updated Only"]).sum())
                d1, d2, d3, d4 = st.columns(4)
                d1.metric("Aligned Attempts", f"{total_att}")
                d2.metric("Volume Step Diffs", f"{vol_diffs}")
                d3.metric("Pressure Step Diffs", f"{press_diffs}")
                d4.metric("Unmatched Attempts", f"{unmatched}")

                only_diffs = st.checkbox("Show only divergent rows", value=False, key="premix_diff_only_divergent")
                att_display = att_diff_view[att_diff_
