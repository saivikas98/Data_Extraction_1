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
APP_SCHEMA_VERSION = "2026.12.15-premixing-updated-v49"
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
PREMIXING_MIN_BLOCK_VOLUME_ML = 0.5  # Ignore servo-noise micro-movements in updated logic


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


def extract_page_layout_pymupdf(page):
    """Reconstruct layout-like text quickly from PyMuPDF word coordinates."""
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
        parts = []
        previous_x1 = None
        for x0, x1, _word_no, text in line_words:
            if previous_x1 is None:
                leading_spaces = max(0, int(round(x0 / 4.0)))
                parts.append(" " * leading_spaces + text)
            else:
                gap_points = max(0.0, x0 - previous_x1)
                spaces = max(1, int(round(gap_points / 4.0)))
                parts.append(" " * spaces + text)
            previous_x1 = x1
        output_lines.append("".join(parts).rstrip())
    return "\n".join(output_lines)


def extract_pages_poppler(pdf_bytes):
    """Extract all pages through native Poppler pdftotext for maximum speed."""
    with tempfile.TemporaryDirectory(prefix="batch_pdf_") as temp_dir:
        pdf_path = Path(temp_dir) / "input.pdf"
        text_path = Path(temp_dir) / "output.txt"
        pdf_path.write_bytes(pdf_bytes)
        command = [
            "pdftotext",
            "-layout",
            "-enc", "UTF-8",
            str(pdf_path),
            str(text_path),
        ]
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        if completed.returncode != 0 or not text_path.exists():
            message = completed.stderr.strip() or "pdftotext extraction failed"
            raise RuntimeError(message)
        extracted_text = text_path.read_text(encoding="utf-8", errors="replace")
        pages = extracted_text.split("\f")
        if pages and pages[-1] == "":
            pages.pop()
        return pages


def extract_pages(pdf_bytes, extraction_engine="Fastest - Poppler pdftotext"):
    """Extract all PDF pages using native Poppler, PyMuPDF, or pypdf."""
    if extraction_engine == "Fastest - Poppler pdftotext":
        try:
            return extract_pages_poppler(pdf_bytes)
        except (FileNotFoundError, RuntimeError, subprocess.TimeoutExpired):
            extraction_engine = "Ultra Fast - PyMuPDF text"

    if extraction_engine in {
        "Ultra Fast - PyMuPDF text",
        "Layout - PyMuPDF words",
    }:
        try:
            document = fitz.open(stream=pdf_bytes, filetype="pdf")
            try:
                if extraction_engine == "Ultra Fast - PyMuPDF text":
                    return [
                        document.load_page(page_index).get_text("text", sort=True)
                        for page_index in range(document.page_count)
                    ]
                return [
                    extract_page_layout_pymupdf(document.load_page(page_index))
                    for page_index in range(document.page_count)
                ]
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
        value = value_after_label(text, label)
        if value is not None:
            return value
    return None


def stage_heading_pattern(stage, suffix):
    """Regex for stage headings, including split-run suffixes like [1/2]."""
    return (
        rf"(?mi)^\s*{stage}\s+{suffix}"
        rf"(?:\s*\[\s*\d+\s*/\s*\d+\s*\])?\s*$"
    )


def identify_stage(text, suffix):
    """Identify stage headings, including split-run suffixes such as [1/2]."""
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
        "Batch start date & time", "Batch end date & time",
        "Duration (D.HH:MM:SS)",
    ]
    return {label: value_after_label(text, label) for label in labels}


def parse_process_overview(pages):
    rows, active, empty_pages = [], False, 0
    pattern = re.compile(
        rf"^\s*(.*?)\s{{2,}}(.*?)\s{{2,}}({DATE}\s+{TIME})\s+"
        rf"({DATE}\s+{TIME})\s+(\d+)\s+(\d+)\s*$"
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
        (
            "Water accumulator ID Right",
            ("Water accumulator ID Right", "Water accumulatorID Right"),
        ),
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
    frame["Run Number"] = (
        frame.groupby(["Stage", "Extruder"], dropna=False).cumcount() + 1
    )
    return frame


def parse_recipe_settings(pages, summaries):
    """Parse recipe settings tolerating single-space layouts, decimal commas, NA bounds, and unitless values."""
    columns = [
        "Stage", "Extruder", "Run Number", "Machine", "Summary Page",
        "Parameter", "Minimum", "Set Value", "Maximum", "Unit", "Source Page",
    ]
    if summaries.empty:
        return pd.DataFrame(columns=columns)

    process_heading_pages = [
        page_number
        for page_number, text in enumerate(pages, start=1)
        if identify_stage(text, "PROCESS")
    ]

    num_or_na = r"(?:-?\d+(?:[.,]\d+)?|NA|N/A|-)"
    num_only = r"-?\d+(?:[.,]\d+)?"
    pattern = re.compile(
        rf"^\s*(.+?)\s+({num_or_na})\s+({num_only})\s+({num_or_na})(?:\s+(\S+))?\s*$",
        re.IGNORECASE,
    )

    rows = []
    ordered_summaries = summaries.sort_values("Source Page").reset_index(drop=True)
    for _, summary in ordered_summaries.iterrows():
        stage = summary["Stage"]
        summary_page = int(summary["Source Page"])
        run_number = int(summary.get("Run Number", 1))
        first = summary_page - 1

        process_position = bisect.bisect_right(process_heading_pages, summary_page)
        next_process_page = (
            process_heading_pages[process_position]
            if process_position < len(process_heading_pages)
            else len(pages) + 1
        )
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
                upper_line = line.upper()
                if "RECIPE SETTINGS" in upper_line or re.match(rf"^\s*{DATE}\s+{TIME}", line):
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
                    "Stage": stage,
                    "Extruder": summary["Extruder"],
                    "Run Number": run_number,
                    "Machine": summary["Machine"],
                    "Summary Page": summary_page,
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
        .drop_duplicates([
            "Stage", "Extruder", "Run Number", "Machine",
            "Summary Page", "Parameter", "Source Page",
        ])
        .reset_index(drop=True)
    )


def normalize_mixing_step_name(step_name):
    """Normalize decimal-comma and spacing variations in Mixing step names."""
    text = str(step_name)
    text = re.sub(r"(?i)3\s*[,.]\s*8\s*mm", "3.8mm", text)
    text = re.sub(r"(?i)1\s*[,.]\s*5\s*mm", "1.5mm", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_datalogs(pages, summaries):
    """Parse datalogs using a pre-built page index that supports split-run headings."""
    extracted_frames = []
    diagnostic_rows = []
    rejected_rows = []
    process_ranges = []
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
        ordered_summaries["Run Number"] = (
            ordered_summaries.groupby(["Stage", "Extruder"], dropna=False).cumcount() + 1
        )

    for _, summary in ordered_summaries.iterrows():
        stage = summary["Stage"]
        machine = summary["Machine"]
        extruder = summary["Extruder"]
        run_number = int(summary.get("Run Number", 1))
        process_start = summary.get("Process start")
        summary_page = int(summary["Source Page"])
        expected = len(DATALOG_COLUMNS[stage])
        row_pattern = re.compile(
            rf"^\s*({DATE})\s+({TIME})\s+(.+?)\s+"
            rf"((?:\S+\s+){{{expected - 1}}}\S+)\s*$"
        )

        process_position = bisect.bisect_right(process_heading_pages, summary_page)
        next_process_page = (
            process_heading_pages[process_position]
            if process_position < len(process_heading_pages)
            else len(pages) + 1
        )

        stage_datalog_pages = datalog_pages_by_stage.get(stage, [])
        first_position = bisect.bisect_left(stage_datalog_pages, summary_page)
        candidate_pages = []
        for page_number in stage_datalog_pages[first_position:]:
            if page_number >= next_process_page:
                break
            candidate_pages.append(page_number)

        first_page = candidate_pages[0] if candidate_pages else None
        last_page = candidate_pages[-1] if candidate_pages else None
        parsed_page_count = 0
        terminal_found = False
        terminal_name = None
        run_frames = []

        for page_number in candidate_pages:
            parsed_page_count += 1
            text = pages[page_number - 1]
            records = []
            candidates = 0
            rejected = 0

            for line_number, line in enumerate(text.splitlines(), start=1):
                if not timestamp_start.match(line):
                    continue
                candidates += 1
                match = row_pattern.match(line)
                if not match:
                    rejected += 1
                    rejected_rows.append({
                        "Stage": stage,
                        "Machine": machine,
                        "Extruder": extruder,
                        "Run Number": run_number,
                        "Source Page": page_number,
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
                for value in raw:
                    if value.upper() == "NA":
                        values.append(None)
                    else:
                        try:
                            values.append(float(value))
                        except ValueError:
                            values.append(value)

                raw_step_name = match.group(3).strip()
                corrected_step_name = (
                    normalize_mixing_step_name(raw_step_name)
                    if stage == "MIXING" else raw_step_name
                )
                record = {
                    "Stage": stage,
                    "Machine": machine,
                    "Extruder": extruder,
                    "Run Number": run_number,
                    "Process Start": process_start,
                    "Date & Time": parse_dt(
                        f"{match.group(1)} {match.group(2)}"
                    ),
                    "Step Name": corrected_step_name,
                    "Source Page": page_number,
                    "Source Line": line_number,
                }
                record.update(dict(zip(DATALOG_COLUMNS[stage], values)))
                records.append(record)

                normalized = re.sub(
                    r"\s+", " ", record["Step Name"]
                ).strip().casefold()
                if stage == "BLENDING" and normalized in {
                    "blending is done",
                    "blending is completed",
                    "blending completed",
                }:
                    terminal_found = True
                    terminal_name = record["Step Name"]
                    break

            diagnostic_rows.append({
                "Stage": stage,
                "Machine": machine,
                "Extruder": extruder,
                "Run Number": run_number,
                "Summary Page": summary_page,
                "Source Page": page_number,
                "Expected Fields": expected,
                "Candidate Timestamp Rows": candidates,
                "Extracted Rows": len(records),
                "Rejected/Missing Rows": rejected,
                "Extraction Rate (%)": (
                    round(100 * len(records) / candidates, 2)
                    if candidates else 100.0
                ),
                "Status": "OK" if rejected == 0 else "REVIEW",
            })
            if records:
                run_frames.append(pd.DataFrame(records))
            if terminal_found:
                last_page = page_number
                break

        process_ranges.append({
            "Stage": stage,
            "Machine": machine,
            "Extruder": extruder,
            "Run Number": run_number,
            "Summary Page": summary_page,
            "First Datalog Page": first_page,
            "Last Datalog Page": last_page,
            "Datalog Pages": parsed_page_count,
            "Terminal Step Found": terminal_found,
            "Terminal Step Name": terminal_name,
            "Status": (
                "OK"
                if first_page and (stage != "BLENDING" or terminal_found)
                else "DATALOG NOT FOUND"
                if not first_page
                else "TERMINAL STEP NOT FOUND"
            ),
        })
        if run_frames:
            extracted_frames.append(pd.concat(run_frames, ignore_index=True))

    datalog = (
        pd.concat(extracted_frames, ignore_index=True)
        .drop_duplicates()
        .sort_values(
            ["Stage", "Extruder", "Run Number", "Source Page", "Source Line"],
            kind="stable",
        )
        .reset_index(drop=True)
        if extracted_frames else pd.DataFrame()
    )
    if not datalog.empty:
        preferred = [
            "Stage", "Machine", "Extruder", "Run Number", "Process Start",
            "Date & Time", "Step Name", "Source Page", "Source Line",
        ]
        datalog = datalog[
            preferred + [column for column in datalog.columns if column not in preferred]
        ]
    return (
        datalog,
        pd.DataFrame(diagnostic_rows),
        pd.DataFrame(rejected_rows),
        pd.DataFrame(process_ranges),
    )


# =============================================================================
# SHARED PREMIXING RECIPE & HELPER FUNCTIONS
# =============================================================================

def premixing_movement_direction(left_speed, right_speed):
    """Infer direction from the two servo-speed signs."""
    if pd.isna(left_speed) or pd.isna(right_speed):
        return ""
    left_speed = float(left_speed)
    right_speed = float(right_speed)
    tolerance = PREMIXING_SPEED_DIRECTION_TOLERANCE
    if left_speed > tolerance and right_speed < -tolerance:
        return "L-to-R"
    if left_speed < -tolerance and right_speed > tolerance:
        return "R-to-L"
    return ""


def get_premixing_recipe_values(settings):
    """Extract per-run Premixing recipe profiles with graceful fallback."""
    defaults = {
        "volume_step_ml": PREMIXING_VOLUME_STEP_ML,
        "pressure_step_bar": PREMIXING_PRESSURE_STEP_BAR,
        "repeat_cycles": PREMIXING_REPEAT_CYCLES,
        "initial_pressure_bar": None,
        "max_pressure_bar": PREMIXING_MAX_PRESSURE_BAR,
    }
    fallback_result = {
        **defaults,
        "source": "Code defaults: complete Premixing recipe profile unavailable",
        "selection_warning": "",
        "available_profiles": [],
        "profiles_by_run": {},
    }
    if settings.empty:
        return fallback_result

    premix = settings[
        settings["Stage"].astype(str).str.upper().eq("PREMIXING")
    ].copy()
    if premix.empty:
        return fallback_result

    premix["Normalized Parameter"] = (
        premix["Parameter"].astype(str)
        .str.replace(r"[^a-zA-Z0-9]+", " ", regex=True)
        .str.strip()
        .str.casefold()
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

    group_cols = [
        c for c in ("Summary Page", "Run Number", "Extruder", "Machine")
        if c in premix.columns
    ]
    if not group_cols:
        group_cols = ["Source Page"]

    available_profiles = []
    profiles_by_run = {}
    for _, profile_rows in premix.groupby(group_cols, dropna=False, sort=True):
        profile = {}
        for key, pattern in {**required_patterns, **optional_patterns}.items():
            matching = profile_rows[
                profile_rows["Normalized Parameter"].str.match(pattern, na=False)
            ]
            numeric = pd.to_numeric(matching.get("Set Value"), errors="coerce").dropna()
            if not numeric.empty:
                profile[key] = float(numeric.iloc[-1])

        if not set(required_patterns).issubset(profile):
            continue

        repeat_val = int(round(profile["repeat_cycles"]))
        if (
            profile["volume_step_ml"] <= 0
            or profile["pressure_step_bar"] <= 0
            or repeat_val < 1
        ):
            continue

        source_pages = sorted(
            profile_rows["Source Page"].dropna().astype(int).unique().tolist()
        )
        summary_page = (
            int(profile_rows["Summary Page"].dropna().iloc[0])
            if "Summary Page" in profile_rows.columns
            and not profile_rows["Summary Page"].dropna().empty
            else source_pages[0]
        )
        run_number = (
            int(profile_rows["Run Number"].dropna().iloc[0])
            if "Run Number" in profile_rows.columns
            and not profile_rows["Run Number"].dropna().empty
            else 1
        )
        extruder = (
            int(profile_rows["Extruder"].dropna().iloc[0])
            if "Extruder" in profile_rows.columns
            and not profile_rows["Extruder"].dropna().empty
            else None
        )
        machine = (
            str(profile_rows["Machine"].dropna().iloc[0])
            if "Machine" in profile_rows.columns
            and not profile_rows["Machine"].dropna().empty
            else ""
        )
        pages_label = (
            f"{source_pages[0]}"
            if len(source_pages) == 1
            else f"{source_pages[0]}-{source_pages[-1]}"
        )
        entry = {
            "volume_step_ml": float(profile["volume_step_ml"]),
            "pressure_step_bar": float(profile["pressure_step_bar"]),
            "repeat_cycles": repeat_val,
            "initial_pressure_bar": profile.get("initial_pressure_bar"),
            "max_pressure_bar": float(
                profile.get("max_pressure_bar") or PREMIXING_MAX_PRESSURE_BAR
            ),
            "summary_page": summary_page,
            "source_pages": pages_label,
            "run_number": run_number,
            "extruder": extruder,
            "machine": machine,
        }
        available_profiles.append(entry)
        if extruder is not None:
            profiles_by_run[(extruder, run_number)] = entry

    if not available_profiles:
        fallback_result["selection_warning"] = (
            "Complete Premixing recipe settings (Volume step size, Pressure step size, "
            "Repeat cycle) were not found in the PDF; code defaults were applied."
        )
        return fallback_result

    selected = max(
        available_profiles,
        key=lambda item: (item["summary_page"], item["run_number"], item.get("extruder") or 0),
    )
    selection_warning = ""
    distinct_recipes = {
        (p["volume_step_ml"], p["pressure_step_bar"], p["repeat_cycles"])
        for p in available_profiles
    }
    if len(distinct_recipes) > 1:
        profile_text = "; ".join(
            f"Ext {p['extruder']} Run {p['run_number']} (p.{p['source_pages']}): "
            f"vol={p['volume_step_ml']:g} mL, press={p['pressure_step_bar']:g} bar, "
            f"repeat={p['repeat_cycles']}"
            for p in available_profiles
        )
        selection_warning = (
            "Different Premixing recipe profiles were detected across runs. "
            "The latest profile is used in Premixing Engineering Analysis; "
            "premixing_updated matches each run to its own profile. Profiles: "
            + profile_text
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
    """Normalize pressure: decimal <= 0.5 rounds down; > 0.5 rounds up."""
    if pd.isna(actual_pressure):
        return np.nan
    pressure = float(actual_pressure)
    lower_bar = math.floor(pressure)
    return int(lower_bar if pressure - lower_bar <= 0.5 else lower_bar + 1)


def expected_premixing_left_volume(volume_step_ml, step_volume_ml):
    """Standard left-pushed volume for a cumulative Premixing volume step."""
    if pd.isna(volume_step_ml):
        return np.nan
    return 2 * float(volume_step_ml) - float(step_volume_ml)


def premixing_recipe_pressure_step(
    actual_pressure,
    pressure_step_bar,
    initial_pressure_bar=None,
    max_pressure_bar=PREMIXING_MAX_PRESSURE_BAR,
):
    """Map actual maximum pressure to the nearest recipe pressure step."""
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
# PRESENT PREMIXING CALCULATIONS (KEPT FOR "Premixing Engineering Analysis" TAB)
# =============================================================================

def prepare_premixing_engineering_data(premixing_data):
    """Present Premixing preparation: servo-speed sign direction per extruder run."""
    if premixing_data.empty:
        return pd.DataFrame()
    data = premixing_data.copy()
    if "Run Number" not in data.columns:
        data["Run Number"] = 1
    data["Run Number"] = pd.to_numeric(data["Run Number"], errors="coerce").fillna(1).astype(int)

    numeric_columns = [
        "Current Cycle", "Loadcell Left (bar)", "Loadcell Right (bar)",
        "Servo Position Left (mm)", "Servo Position Right (mm)",
        "Servo Speed Left (mm/s)", "Servo Speed Right (mm/s)",
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.sort_values(
        ["Extruder", "Run Number", "Source Page", "Source Line"], kind="stable"
    ).reset_index(drop=True)
    data["Elapsed Time (min)"] = data.groupby(["Extruder", "Run Number"])["Date & Time"].transform(
        lambda values: (values - values.min()).dt.total_seconds() / 60
    )
    data["Direction"] = [
        premixing_movement_direction(left, right)
        for left, right in zip(
            data["Servo Speed Left (mm/s)"],
            data["Servo Speed Right (mm/s)"],
        )
    ]
    context = (
        data["Step Name"].fillna("").astype(str).str.casefold()
        .str.contains(r"premix|accumulator|void reduction", regex=True)
    )
    data.loc[~context, "Direction"] = ""

    all_ids = []
    for _, group in data.groupby(["Extruder", "Run Number"], sort=False):
        block_id = 0
        prior_direction = ""
        active = False
        for direction in group["Direction"]:
            if direction:
                if not active or direction != prior_direction:
                    block_id += 1
                all_ids.append(block_id)
                active = True
                prior_direction = direction
            else:
                all_ids.append(pd.NA)
                active = False
                prior_direction = ""
    data["Directional Block ID"] = pd.array(all_ids, dtype="Int64")
    return data


def summarize_premixing_directional_blocks(prepared_data):
    """Present Premixing directional block summary per extruder run."""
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
    for (extruder, run_number), run_data in prepared_data.groupby(
        ["Extruder", "Run Number"], sort=True
    ):
        moving = run_data.dropna(subset=["Directional Block ID"])
        for block_id, group in moving.groupby("Directional Block ID", sort=True):
            group = group.sort_values(["Source Page", "Source Line"], kind="stable")
            direction = group["Direction"].iloc[0]
            first_index = group.index[0]
            previous_index = run_data.index[run_data.index < first_index]
            start = (
                run_data.loc[previous_index[-1]]
                if len(previous_index) else group.iloc[0]
            )
            end = group.iloc[-1]
            left_delta = float(end["Servo Position Left (mm)"] - start["Servo Position Left (mm)"])
            right_delta = float(end["Servo Position Right (mm)"] - start["Servo Position Right (mm)"])
            left_volume = abs(left_delta) * PREMIXING_VOLUME_PER_MM_ML
            right_volume = abs(right_delta) * PREMIXING_VOLUME_PER_MM_ML
            if direction == "L-to-R":
                pushed, received = left_volume, right_volume
                max_push = group["Loadcell Left (bar)"].max()
                max_receive = group["Loadcell Right (bar)"].max()
            else:
                pushed, received = right_volume, left_volume
                max_push = group["Loadcell Right (bar)"].max()
                max_receive = group["Loadcell Left (bar)"].max()
            duration = (end["Date & Time"] - start["Date & Time"]).total_seconds()
            cycles = group["Current Cycle"].dropna()
            logged_cycle = int(cycles.mode().iloc[0]) if not cycles.empty else pd.NA
            output.append({
                "Extruder": int(extruder),
                "Run Number": int(run_number),
                "Directional Block ID": int(block_id),
                "Logged Cycle": logged_cycle,
                "Direction": direction,
                "Start Date & Time": start["Date & Time"],
                "End Date & Time": end["Date & Time"],
                "Duration (s)": duration,
                "Start Source Page": int(group["Source Page"].iloc[0]),
                "End Source Page": int(group["Source Page"].iloc[-1]),
                "Start Source Line": int(group["Source Line"].iloc[0]),
                "End Source Line": int(group["Source Line"].iloc[-1]),
                "Left Start Position (mm)": start["Servo Position Left (mm)"],
                "Left End Position (mm)": end["Servo Position Left (mm)"],
                "Right Start Position (mm)": start["Servo Position Right (mm)"],
                "Right End Position (mm)": end["Servo Position Right (mm)"],
                "Left Movement (mm)": left_delta,
                "Right Movement (mm)": right_delta,
                "Left Volume (mL)": left_volume,
                "Right Volume (mL)": right_volume,
                "Pushed Volume (mL)": pushed,
                "Received Volume (mL)": received,
                "Volume Difference (mL)": abs(pushed - received),
                "Average Actual Speed (mL/min)": (
                    pushed / duration * 60 if duration > 0 else np.nan
                ),
                "Maximum Push Pressure (bar)": max_push,
                "Maximum Receiving Pressure (bar)": max_receive,
            })
    return pd.DataFrame(output, columns=columns)


def pair_premixing_bidirectional_attempts(directional):
    """Present Premixing pairing: either L-to-R/R-to-L or R-to-L/L-to-R order."""
    columns = [
        "Extruder", "Run Number", "Bidirectional Attempt ID", "Pairing Status",
        "Start Date & Time", "End Date & Time",
        "First Direction", "Second Direction", "First Block ID", "Second Block ID",
        "Logged Cycle First", "Logged Cycle Second", "Actual Logged Cycle",
        "L-to-R Pushed Volume (mL)", "R-to-L Pushed Volume (mL)",
        "Representative Achieved Volume (mL)",
        "L-to-R Maximum Push Pressure (bar)",
        "R-to-L Maximum Push Pressure (bar)",
        "Maximum Actual Pressure (bar)",
        "L-to-R Average Speed (mL/min)", "R-to-L Average Speed (mL/min)",
    ]
    if directional.empty:
        return pd.DataFrame(columns=columns)

    output = []
    for (extruder, run_number), group in directional.groupby(
        ["Extruder", "Run Number"], sort=True
    ):
        data = group.sort_values("Start Date & Time", kind="stable").reset_index(drop=True)
        used = set()
        attempt_id = 0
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
                    pd.notna(first["Logged Cycle"])
                    and pd.notna(second["Logged Cycle"])
                    and int(first["Logged Cycle"]) == int(second["Logged Cycle"])
                )
                candidates.append((0 if same_cycle else 1, j, second))
            if not candidates:
                continue
            _, j, second = sorted(candidates, key=lambda item: (item[0], item[1]))[0]
            used.update({i, j})
            attempt_id += 1
            blocks = {first["Direction"]: first, second["Direction"]: second}
            ltr = blocks["L-to-R"]
            rtl = blocks["R-to-L"]
            same_cycle = (
                pd.notna(first["Logged Cycle"])
                and pd.notna(second["Logged Cycle"])
                and int(first["Logged Cycle"]) == int(second["Logged Cycle"])
            )
            actual_cycle = (
                int(first["Logged Cycle"])
                if pd.notna(first["Logged Cycle"])
                else int(second["Logged Cycle"]) if pd.notna(second["Logged Cycle"])
                else pd.NA
            )
            output.append({
                "Extruder": int(extruder),
                "Run Number": int(run_number),
                "Bidirectional Attempt ID": attempt_id,
                "Pairing Status": (
                    "Same logged cycle" if same_cycle else "Nearest opposite block - review"
                ),
                "Start Date & Time": min(first["Start Date & Time"], second["Start Date & Time"]),
                "End Date & Time": max(first["End Date & Time"], second["End Date & Time"]),
                "First Direction": first["Direction"],
                "Second Direction": second["Direction"],
                "First Block ID": int(first["Directional Block ID"]),
                "Second Block ID": int(second["Directional Block ID"]),
                "Logged Cycle First": first["Logged Cycle"],
                "Logged Cycle Second": second["Logged Cycle"],
                "Actual Logged Cycle": actual_cycle,
                "L-to-R Pushed Volume (mL)": ltr["Pushed Volume (mL)"],
                "R-to-L Pushed Volume (mL)": rtl["Pushed Volume (mL)"],
                "Representative Achieved Volume (mL)": _nan_safe_min(
                    ltr["Pushed Volume (mL)"], rtl["Pushed Volume (mL)"]
                ),
                "L-to-R Maximum Push Pressure (bar)": ltr["Maximum Push Pressure (bar)"],
                "R-to-L Maximum Push Pressure (bar)": rtl["Maximum Push Pressure (bar)"],
                "Maximum Actual Pressure (bar)": _nan_safe_max(
                    ltr["Maximum Push Pressure (bar)"], rtl["Maximum Push Pressure (bar)"]
                ),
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
    """Present Premixing prediction: cycle, normalized pressure, and left-volume rule."""
    if paired_attempts.empty:
        return pd.DataFrame()

    step_volume_ml = float(step_volume_ml)
    pressure_step_bar = float(pressure_step_bar)
    repeat_cycles = int(repeat_cycles)
    if step_volume_ml <= 0:
        raise ValueError("Premixing step volume must be greater than 0 mL.")
    if pressure_step_bar <= 0:
        raise ValueError("Premixing pressure step must be greater than 0 bar.")
    if repeat_cycles < 1:
        raise ValueError("Premixing repeat cycle must be at least 1.")

    output = []
    for _, attempts in paired_attempts.groupby(["Extruder", "Run Number"], sort=True):
        volume_step_number = 1
        volume_step_size = round(step_volume_ml, 4)
        highest_normalized_pressure = float(pressure_step_bar)
        established_recipe_pressure = float(pressure_step_bar)
        previous_cycle = None

        ordered = attempts.sort_values("Start Date & Time", kind="stable")
        for attempt_number, (_, row) in enumerate(ordered.iterrows(), start=1):
            actual_cycle = row["Actual Logged Cycle"]
            current_cycle = int(actual_cycle) if pd.notna(actual_cycle) else None
            actual_pressure = pd.to_numeric(
                row["Maximum Actual Pressure (bar)"], errors="coerce"
            )
            normalized_pressure = normalize_premixing_pressure(actual_pressure)
            previous_highest = highest_normalized_pressure
            pressure_increased = (
                pd.notna(normalized_pressure)
                and normalized_pressure > previous_highest
            )
            inferred_recipe_pressure = premixing_recipe_pressure_step(
                actual_pressure, pressure_step_bar
            )
            if pd.notna(inferred_recipe_pressure):
                established_recipe_pressure = max(
                    established_recipe_pressure, inferred_recipe_pressure
                )

            actual_left_volume = pd.to_numeric(
                row["L-to-R Pushed Volume (mL)"], errors="coerce"
            )
            eval_target_volume = round(
                expected_premixing_left_volume(volume_step_size, step_volume_ml), 4
            )
            pushed_volume_within_target = (
                pd.notna(actual_left_volume)
                and pd.notna(eval_target_volume)
                and actual_left_volume <= eval_target_volume + 1.0
            )

            if attempt_number == 1:
                rule = "Initial volume step"
            elif (
                current_cycle is not None
                and previous_cycle is not None
                and current_cycle > previous_cycle
            ):
                rule = "Same volume step: higher cycle repeat attempt"
            elif previous_cycle == repeat_cycles and current_cycle == 1:
                if pressure_increased:
                    rule = f"Same volume step: Cycle {repeat_cycles} to 1 pressure increase"
                elif pushed_volume_within_target:
                    rule = "Same volume step: L-to-R pushed volume <= target volume + 1"
                else:
                    volume_step_number += 1
                    volume_step_size = round(volume_step_number * step_volume_ml, 4)
                    rule = (
                        f"Advanced by {step_volume_ml:g} mL: "
                        "no pressure increase and L-to-R pushed volume > target volume + 1"
                    )
            elif current_cycle == 1:
                volume_step_number += 1
                volume_step_size = round(volume_step_number * step_volume_ml, 4)
                rule = f"Advanced by {step_volume_ml:g} mL: Cycle 1 did not increase"
            else:
                rule = "Same volume step: cycle sequence review"

            final_expected_left_volume = round(
                expected_premixing_left_volume(volume_step_size, step_volume_ml), 4
            )
            final_left_difference = (
                actual_left_volume - final_expected_left_volume
                if pd.notna(actual_left_volume) and pd.notna(final_expected_left_volume)
                else np.nan
            )

            if pd.notna(normalized_pressure):
                highest_normalized_pressure = max(
                    highest_normalized_pressure, normalized_pressure
                )

            output.append({
                **row.to_dict(),
                "Attempt Number": attempt_number,
                "Previous Logged Cycle": previous_cycle,
                "Volume step size (mL)": volume_step_size,
                "Volume Step Number": volume_step_number,
                "Selected Premixing Step Volume (mL)": step_volume_ml,
                "Selected Pressure Step (bar)": pressure_step_bar,
                "Selected Repeat Cycles": repeat_cycles,
                "Volume Step Rule": rule,
                "Actual Maximum Pressure (bar)": actual_pressure,
                "Normalized Maximum Pressure (bar)": normalized_pressure,
                "Pressure Step (bar)": established_recipe_pressure,
                "Previous Highest Normalized Pressure (bar)": previous_highest,
                "Highest Normalized Pressure Seen (bar)": highest_normalized_pressure,
                "Pressure Increased": "Yes" if pressure_increased else "No",
                "Evaluation Target Volume (mL)": eval_target_volume,
                "Expected Left Volume (mL)": final_expected_left_volume,
                "Actual Left Volume (mL)": actual_left_volume,
                "Left Volume Difference (mL)": final_left_difference,
                "L-to-R Pushed Volume <= Target Volume + 1": (
                    "Yes" if pushed_volume_within_target else "No"
                ),
            })
            if current_cycle is not None:
                previous_cycle = current_cycle

    return pd.DataFrame(output)


# =============================================================================
# UPDATED PREMIXING CALCULATIONS (PLC FLOWCHART STATE MACHINE FOR "premixing_updated")
# =============================================================================

def prepare_premixing_engineering_data_updated(premixing_data):
    """Identify Premixing Step 30 (L-to-R) and Step 60 (R-to-L) blocks per run.

    Uses explicit PLC step names ('Premix to accumulator Right' / 'Left') when
    present so pressure-hold slowdowns never split a stroke into multiple blocks,
    and excludes start-positioning and void-reduction steps.
    """
    if premixing_data.empty:
        return pd.DataFrame()
    data = premixing_data.copy()
    if "Run Number" not in data.columns:
        data["Run Number"] = 1
    data["Run Number"] = (
        pd.to_numeric(data["Run Number"], errors="coerce").fillna(1).astype(int)
    )

    numeric_columns = [
        "Current Cycle", "Loadcell Left (bar)", "Loadcell Right (bar)",
        "Servo Position Left (mm)", "Servo Position Right (mm)",
        "Servo Speed Left (mm/s)", "Servo Speed Right (mm/s)",
    ]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.sort_values(
        ["Extruder", "Run Number", "Source Page", "Source Line"], kind="stable"
    ).reset_index(drop=True)
    data["Elapsed Time (min)"] = data.groupby(["Extruder", "Run Number"])[
        "Date & Time"
    ].transform(lambda values: (values - values.min()).dt.total_seconds() / 60)

    normalized_step = (
        data["Step Name"].fillna("").astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.casefold()
    )
    excluded_step = normalized_step.str.contains(
        r"move to start|start premix|void reduction|premix done|premix completed",
        regex=True,
    )
    explicit_ltr = normalized_step.str.contains(
        r"premix\s+to\s+accumulator\s+right", regex=True
    )
    explicit_rtl = normalized_step.str.contains(
        r"premix\s+to\s+accumulator\s+left", regex=True
    )

    directions = np.full(len(data), "", dtype=object)
    if (explicit_ltr | explicit_rtl).any():
        directions[explicit_ltr.to_numpy()] = "L-to-R"
        directions[explicit_rtl.to_numpy()] = "R-to-L"
    else:
        speed_dirs = np.array([
            premixing_movement_direction(left, right)
            for left, right in zip(
                data["Servo Speed Left (mm/s)"],
                data["Servo Speed Right (mm/s)"],
            )
        ], dtype=object)
        valid_context = (
            normalized_step.str.contains(r"premix|accumulator", regex=True)
            & ~excluded_step
        )
        directions[valid_context.to_numpy()] = speed_dirs[valid_context.to_numpy()]

    directions[excluded_step.to_numpy()] = ""
    data["Direction"] = directions

    all_ids = []
    for _, group in data.groupby(["Extruder", "Run Number"], sort=False):
        block_id = 0
        prior_direction = ""
        active = False
        for direction in group["Direction"]:
            if direction:
                if not active or direction != prior_direction:
                    block_id += 1
                all_ids.append(block_id)
                active = True
                prior_direction = direction
            else:
                all_ids.append(pd.NA)
                active = False
                prior_direction = ""
    data["Directional Block ID"] = pd.array(all_ids, dtype="Int64")
    return data


def summarize_premixing_directional_blocks_updated(prepared_data):
    """Summarize directional Premixing movements, dropping micro-jitter noise blocks."""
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
    for (extruder, run_number), run_data in prepared_data.groupby(
        ["Extruder", "Run Number"], sort=True
    ):
        moving = run_data.dropna(subset=["Directional Block ID"])
        clean_block_id = 0
        for _, group in moving.groupby("Directional Block ID", sort=True):
            group = group.sort_values(["Source Page", "Source Line"], kind="stable")
            direction = group["Direction"].iloc[0]
            first_index = group.index[0]
            previous_index = run_data.index[run_data.index < first_index]
            start = (
                run_data.loc[previous_index[-1]]
                if len(previous_index) else group.iloc[0]
            )
            end = group.iloc[-1]

            left_delta = float(end["Servo Position Left (mm)"] - start["Servo Position Left (mm)"])
            right_delta = float(end["Servo Position Right (mm)"] - start["Servo Position Right (mm)"])
            left_volume = abs(left_delta) * PREMIXING_VOLUME_PER_MM_ML if pd.notna(left_delta) else np.nan
            right_volume = abs(right_delta) * PREMIXING_VOLUME_PER_MM_ML if pd.notna(right_delta) else np.nan

            if direction == "L-to-R":
                pushed, received = left_volume, right_volume
                max_push = group["Loadcell Left (bar)"].max(skipna=True)
                max_receive = group["Loadcell Right (bar)"].max(skipna=True)
            else:
                pushed, received = right_volume, left_volume
                max_push = group["Loadcell Right (bar)"].max(skipna=True)
                max_receive = group["Loadcell Left (bar)"].max(skipna=True)

            max_vol = _nan_safe_max(pushed, received)
            if pd.notna(max_vol) and max_vol < PREMIXING_MIN_BLOCK_VOLUME_ML:
                continue

            clean_block_id += 1
            duration = (end["Date & Time"] - start["Date & Time"]).total_seconds()
            cycles = group["Current Cycle"].dropna()
            logged_cycle = int(cycles.mode().iloc[0]) if not cycles.empty else pd.NA
            vol_diff = (
                abs(pushed - received)
                if pd.notna(pushed) and pd.notna(received)
                else np.nan
            )
            output.append({
                "Extruder": int(extruder),
                "Run Number": int(run_number),
                "Directional Block ID": clean_block_id,
                "Logged Cycle": logged_cycle,
                "Direction": direction,
                "Start Date & Time": start["Date & Time"],
                "End Date & Time": end["Date & Time"],
                "Duration (s)": duration,
                "Start Source Page": int(group["Source Page"].iloc[0]),
                "End Source Page": int(group["Source Page"].iloc[-1]),
                "Start Source Line": int(group["Source Line"].iloc[0]),
                "End Source Line": int(group["Source Line"].iloc[-1]),
                "Left Start Position (mm)": start["Servo Position Left (mm)"],
                "Left End Position (mm)": end["Servo Position Left (mm)"],
                "Right Start Position (mm)": start["Servo Position Right (mm)"],
                "Right End Position (mm)": end["Servo Position Right (mm)"],
                "Left Movement (mm)": left_delta,
                "Right Movement (mm)": right_delta,
                "Left Volume (mL)": left_volume,
                "Right Volume (mL)": right_volume,
                "Pushed Volume (mL)": pushed,
                "Received Volume (mL)": received,
                "Volume Difference (mL)": vol_diff,
                "Average Actual Speed (mL/min)": (
                    pushed / duration * 60 if pd.notna(pushed) and duration > 0 else np.nan
                ),
                "Maximum Push Pressure (bar)": max_push,
                "Maximum Receiving Pressure (bar)": max_receive,
            })
    return pd.DataFrame(output, columns=columns)


def pair_premixing_bidirectional_attempts_updated(directional):
    """Pair Step 30 (L-to-R) with its following Step 60 (R-to-L) within each run."""
    columns = [
        "Extruder", "Run Number", "Bidirectional Attempt ID", "Pairing Status",
        "Start Date & Time", "End Date & Time",
        "First Direction", "Second Direction", "First Block ID", "Second Block ID",
        "Logged Cycle First", "Logged Cycle Second", "Actual Logged Cycle",
        "L-to-R Pushed Volume (mL)", "R-to-L Pushed Volume (mL)",
        "Representative Achieved Volume (mL)",
        "L-to-R Maximum Push Pressure (bar)",
        "R-to-L Maximum Push Pressure (bar)",
        "Maximum Actual Pressure (bar)",
        "L-to-R Average Speed (mL/min)", "R-to-L Average Speed (mL/min)",
    ]
    if directional.empty:
        return pd.DataFrame(columns=columns)

    output = []
    for (extruder, run_number), group in directional.groupby(
        ["Extruder", "Run Number"], sort=True
    ):
        data = group.sort_values(
            ["Start Source Page", "Start Source Line", "Start Date & Time"],
            kind="stable",
        ).reset_index(drop=True)

        enforce_ltr_first = (data["Direction"] == "L-to-R").any()
        used = set()
        attempt_id = 0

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
                    pd.notna(first["Logged Cycle"])
                    and pd.notna(second["Logged Cycle"])
                    and int(first["Logged Cycle"]) == int(second["Logged Cycle"])
                )
                candidates.append((0 if same_cycle else 1, j, second))
            if not candidates:
                continue

            _, j, second = sorted(candidates, key=lambda item: (item[0], item[1]))[0]
            used.update({i, j})
            attempt_id += 1
            blocks = {first["Direction"]: first, second["Direction"]: second}
            ltr = blocks["L-to-R"]
            rtl = blocks["R-to-L"]
            same_cycle = (
                pd.notna(first["Logged Cycle"])
                and pd.notna(second["Logged Cycle"])
                and int(first["Logged Cycle"]) == int(second["Logged Cycle"])
            )
            actual_cycle = (
                int(first["Logged Cycle"])
                if pd.notna(first["Logged Cycle"])
                else int(second["Logged Cycle"]) if pd.notna(second["Logged Cycle"])
                else pd.NA
            )
            output.append({
                "Extruder": int(extruder),
                "Run Number": int(run_number),
                "Bidirectional Attempt ID": attempt_id,
                "Pairing Status": (
                    "Same logged cycle" if same_cycle else "Nearest opposite block - review"
                ),
                "Start Date & Time": min(first["Start Date & Time"], second["Start Date & Time"]),
                "End Date & Time": max(first["End Date & Time"], second["End Date & Time"]),
                "First Direction": first["Direction"],
                "Second Direction": second["Direction"],
                "First Block ID": int(first["Directional Block ID"]),
                "Second Block ID": int(second["Directional Block ID"]),
                "Logged Cycle First": first["Logged Cycle"],
                "Logged Cycle Second": second["Logged Cycle"],
                "Actual Logged Cycle": actual_cycle,
                "L-to-R Pushed Volume (mL)": ltr["Pushed Volume (mL)"],
                "R-to-L Pushed Volume (mL)": rtl["Pushed Volume (mL)"],
                "Representative Achieved Volume (mL)": _nan_safe_min(
                    ltr["Pushed Volume (mL)"], rtl["Pushed Volume (mL)"]
                ),
                "L-to-R Maximum Push Pressure (bar)": ltr["Maximum Push Pressure (bar)"],
                "R-to-L Maximum Push Pressure (bar)": rtl["Maximum Push Pressure (bar)"],
                "Maximum Actual Pressure (bar)": _nan_safe_max(
                    ltr["Maximum Push Pressure (bar)"], rtl["Maximum Push Pressure (bar)"]
                ),
                "L-to-R Average Speed (mL/min)": ltr["Average Actual Speed (mL/min)"],
                "R-to-L Average Speed (mL/min)": rtl["Average Actual Speed (mL/min)"],
            })
    return pd.DataFrame(output, columns=columns)


def reverse_predict_premixing_volume_step_updated(
    paired_attempts,
    step_volume_ml=PREMIXING_VOLUME_STEP_ML,
    pressure_step_bar=PREMIXING_PRESSURE_STEP_BAR,
    repeat_cycles=PREMIXING_REPEAT_CYCLES,
    profiles_by_run=None,
    initial_pressure_bar=None,
    max_pressure_bar=PREMIXING_MAX_PRESSURE_BAR,
):
    """Exact PLC flowchart state-machine reconstruction of Volume Step and Pressure Step.

    Follows the 3-path PLC flowchart:
      Path 1 (Cycle increments):            Position unchanged, Pressure unchanged
      Path 2 (Positions NOT reached,
              Cycle >= Repeat Cycle -> 0):  Position unchanged, Pressure += dP
      Path 3 (Positions L+R reached -> 0):  Position += dV,     Pressure unchanged
    """
    if paired_attempts.empty:
        return pd.DataFrame()

    profiles_by_run = profiles_by_run or {}
    output = []

    for (extruder, run_number), attempts in paired_attempts.groupby(
        ["Extruder", "Run Number"], sort=True
    ):
        run_profile = profiles_by_run.get((int(extruder), int(run_number)))
        run_vol_step = float(
            run_profile["volume_step_ml"] if run_profile else step_volume_ml
        )
        run_press_step = float(
            run_profile["pressure_step_bar"] if run_profile else pressure_step_bar
        )
        run_repeats = int(
            run_profile["repeat_cycles"] if run_profile else repeat_cycles
        )
        run_init_press = (
            run_profile.get("initial_pressure_bar")
            if run_profile else initial_pressure_bar
        )
        run_max_press = float(
            (run_profile.get("max_pressure_bar") if run_profile else max_pressure_bar)
            or PREMIXING_MAX_PRESSURE_BAR
        )
        if run_vol_step <= 0 or run_press_step <= 0 or run_repeats < 1:
            raise ValueError(
                f"Invalid Premixing recipe parameters for Extruder {extruder} Run {run_number}."
            )

        ordered = attempts.sort_values(
            ["Start Date & Time", "Bidirectional Attempt ID"], kind="stable"
        ).reset_index(drop=True)

        valid_cycles = pd.to_numeric(
            ordered["Actual Logged Cycle"], errors="coerce"
        ).dropna().astype(int)
        cycle_base = 0 if (not valid_cycles.empty and int(valid_cycles.min()) == 0) else 1
        if cycle_base == 0:
            max_obs = int(valid_cycles.max()) if not valid_cycles.empty else 0
            repeat_limit = (
                run_repeats
                if max_obs >= run_repeats
                else max(0, run_repeats - 1)
            )
        else:
            repeat_limit = run_repeats

        vol_tol = max(2.0, 0.10 * run_vol_step)
        press_overshoot_tol = max(3.0, 0.30 * run_press_step)
        press_hit_tol = max(2.0, 0.20 * run_press_step)

        volume_step_number = 1
        volume_step_size = round(run_vol_step, 4)
        first_pressure = pd.to_numeric(
            ordered.loc[0, "Maximum Actual Pressure (bar)"], errors="coerce"
        )
        if run_init_press is not None:
            current_pressure_step = float(run_init_press)
        else:
            inferred_first = premixing_recipe_pressure_step(
                first_pressure, run_press_step, run_press_step, run_max_press
            )
            current_pressure_step = (
                max(run_press_step, float(inferred_first))
                if pd.notna(inferred_first) else run_press_step
            )

        prev_row_state = None
        for idx in range(len(ordered)):
            row = ordered.iloc[idx]
            attempt_number = idx + 1
            actual_cycle = row["Actual Logged Cycle"]
            current_cycle = int(actual_cycle) if pd.notna(actual_cycle) else None

            actual_pressure = pd.to_numeric(
                row["Maximum Actual Pressure (bar)"], errors="coerce"
            )
            actual_ltr = pd.to_numeric(row["L-to-R Pushed Volume (mL)"], errors="coerce")
            actual_rtl = pd.to_numeric(row["R-to-L Pushed Volume (mL)"], errors="coerce")

            pressure_stepped_up = False
            volume_stepped_up = False
            prev_positions_reached = None
            previous_cycle = prev_row_state["cycle"] if prev_row_state else None

            if attempt_number == 1:
                rule = "Initial state: Volume step 1, initial pressure"
            else:
                prev_v = prev_row_state["volume_step_size"]
                prev_p = prev_row_state["pressure_step"]
                prev_rtl = prev_row_state["rtl_vol"]
                prev_ltr = prev_row_state["ltr_vol"]
                prev_max_p = prev_row_state["max_pressure"]

                expected_prev_rtl = 2.0 * prev_v
                if pd.notna(prev_rtl):
                    prev_positions_reached = bool(prev_rtl >= expected_prev_rtl - vol_tol)
                elif pd.notna(prev_ltr):
                    prev_positions_reached = bool(
                        prev_ltr >= (2.0 * prev_v - run_vol_step) - vol_tol
                    )

                prev_hit_pressure = (
                    pd.notna(prev_max_p) and prev_max_p >= (prev_p - press_hit_tol)
                )
                curr_exceeds_pressure_cap = (
                    pd.notna(actual_pressure)
                    and prev_p < run_max_press
                    and actual_pressure > (prev_p + press_overshoot_tol)
                )
                curr_exceeds_old_volume = (
                    (pd.notna(actual_rtl) and actual_rtl > expected_prev_rtl + vol_tol)
                    or (pd.notna(actual_ltr) and actual_ltr > expected_prev_rtl + vol_tol)
                )

                cycle_incremented = (
                    current_cycle is not None
                    and previous_cycle is not None
                    and current_cycle > previous_cycle
                )
                cycle_reset = (
                    current_cycle is not None
                    and previous_cycle is not None
                    and current_cycle == cycle_base
                    and previous_cycle >= cycle_base
                )

                if cycle_incremented:
                    rule = (
                        f"Path 1 (Repeat): Cycle {previous_cycle} -> {current_cycle}; "
                        "volume and pressure unchanged"
                    )
                elif cycle_reset and previous_cycle < repeat_limit:
                    volume_step_number += 1
                    volume_step_size = round(volume_step_number * run_vol_step, 4)
                    volume_stepped_up = True
                    rule = (
                        f"Path 3 (Volume +{run_vol_step:g} mL): Cycle {previous_cycle} -> "
                        f"{current_cycle} before repeat limit ({repeat_limit}); pressure unchanged"
                    )
                elif cycle_reset and previous_cycle >= repeat_limit:
                    if curr_exceeds_pressure_cap and not curr_exceeds_old_volume:
                        take_path_2 = True
                        reason = (
                            f"next pressure {actual_pressure:.1f} bar > "
                            f"prior setpoint {prev_p:g} bar"
                        )
                    elif curr_exceeds_old_volume and not curr_exceeds_pressure_cap:
                        take_path_2 = False
                        reason = f"next stroke exceeded prior 2*V ({expected_prev_rtl:g} mL)"
                    elif prev_positions_reached is True:
                        take_path_2 = False
                        if pd.notna(prev_rtl):
                            reason = (
                                f"prior R-to-L ({prev_rtl:.1f} mL) reached "
                                f"2*V ({expected_prev_rtl:g} mL)"
                            )
                        else:
                            reason = (
                                f"prior L-to-R ({prev_ltr:.1f} mL) reached target volume"
                            )
                    elif not prev_hit_pressure and pd.notna(prev_max_p):
                        take_path_2 = False
                        reason = (
                            f"prior pressure ({prev_max_p:.1f} bar) did not reach "
                            f"setpoint ({prev_p:g} bar)"
                        )
                    else:
                        take_path_2 = True
                        reason = (
                            f"prior positions not reached at repeat limit ({repeat_limit})"
                        )

                    if take_path_2:
                        current_pressure_step = min(
                            round(current_pressure_step + run_press_step, 4),
                            run_max_press,
                        )
                        pressure_stepped_up = True
                        rule = (
                            f"Path 2 (Pressure +{run_press_step:g} bar -> "
                            f"{current_pressure_step:g} bar): {reason}"
                        )
                    else:
                        volume_step_number += 1
                        volume_step_size = round(volume_step_number * run_vol_step, 4)
                        volume_stepped_up = True
                        rule = (
                            f"Path 3 (Volume +{run_vol_step:g} mL -> "
                            f"{volume_step_size:g} mL): {reason}"
                        )
                else:
                    if curr_exceeds_pressure_cap and not curr_exceeds_old_volume:
                        current_pressure_step = min(
                            round(current_pressure_step + run_press_step, 4),
                            run_max_press,
                        )
                        pressure_stepped_up = True
                        rule = "Path 2 (Fallback - pressure exceeded prior setpoint)"
                    elif prev_positions_reached is True or curr_exceeds_old_volume:
                        volume_step_number += 1
                        volume_step_size = round(volume_step_number * run_vol_step, 4)
                        volume_stepped_up = True
                        rule = "Path 3 (Fallback - prior positions reached)"
                    else:
                        rule = "Same volume and pressure step (cycle sequence review)"

            expected_ltr = round(
                expected_premixing_left_volume(volume_step_size, run_vol_step), 4
            )
            expected_rtl = round(2.0 * volume_step_size, 4)
            rtl_difference = (
                actual_rtl - expected_rtl
                if pd.notna(actual_rtl) and pd.notna(expected_rtl)
                else np.nan
            )
            ltr_difference = (
                actual_ltr - expected_ltr
                if pd.notna(actual_ltr) and pd.notna(expected_ltr)
                else np.nan
            )
            curr_positions_reached = (
                "Yes" if (pd.notna(actual_rtl) and actual_rtl >= expected_rtl - vol_tol)
                else "No" if pd.notna(actual_rtl)
                else "Unknown"
            )

            output.append({
                **row.to_dict(),
                "Attempt Number": attempt_number,
                "Previous Logged Cycle": previous_cycle,
                "Detected Cycle Base": cycle_base,
                "Volume step size (mL)": volume_step_size,
                "Volume Step Number": volume_step_number,
                "Pressure Step (bar)": current_pressure_step,
                "Selected Premixing Step Volume (mL)": run_vol_step,
                "Selected Pressure Step (bar)": run_press_step,
                "Selected Repeat Cycles": run_repeats,
                "Volume Step Rule": rule,
                "Volume Stepped Up": "Yes" if volume_stepped_up else "No",
                "Pressure Stepped Up": "Yes" if pressure_stepped_up else "No",
                "Actual Maximum Pressure (bar)": actual_pressure,
                "Normalized Maximum Pressure (bar)": normalize_premixing_pressure(actual_pressure),
                "Expected Left Volume (mL)": expected_ltr,
                "Actual Left Volume (mL)": actual_ltr,
                "Left Volume Difference (mL)": ltr_difference,
                "Expected Full R-to-L Volume (mL)": expected_rtl,
                "Actual R-to-L Volume (mL)": actual_rtl,
                "R-to-L Volume Difference (mL)": rtl_difference,
                "Positions Left + Right Reached": curr_positions_reached,
            })

            prev_row_state = {
                "cycle": current_cycle,
                "volume_step_size": volume_step_size,
                "pressure_step": current_pressure_step,
                "ltr_vol": actual_ltr,
                "rtl_vol": actual_rtl,
                "max_pressure": actual_pressure,
            }

    return pd.DataFrame(output)


def build_premixing_volume_step_summary(prediction):
    """Summarize attempts, actual pressures, and recipe pressure step by run and volume step."""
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
            "Extruder": int(extruder),
            "Run Number": int(run_number),
            "Volume Step (mL)": float(volume_step),
            "Attempts": len(group),
            "Max Loadcell Left (bar)": group["L-to-R Maximum Push Pressure (bar)"].max(),
            "Max Loadcell Right (bar)": group["R-to-L Maximum Push Pressure (bar)"].max(),
            "Pressure Step (bar)": group["Pressure Step (bar)"].max(),
            "First Attempt": group["Start Date & Time"].min(),
            "Last Attempt": group["End Date & Time"].max(),
        })
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["Extruder", "Run Number", "Volume Step (mL)"]
    ).reset_index(drop=True)


def create_premixing_volume_step_plot(
    summary, extruder, run_number, batch_number,
    pressure_mode="Actual Max Pressure",
    step_volume_ml=PREMIXING_VOLUME_STEP_ML,
    pressure_step_bar=PREMIXING_PRESSURE_STEP_BAR,
    title_suffix="PRE-MIXING",
):
    """Create Premixing pressure/attempt plot with dynamic non-clipping axes."""
    data = summary[
        summary["Extruder"].eq(extruder)
        & summary["Run Number"].eq(run_number)
    ].sort_values("Volume Step (mL)").copy()
    figure = go.Figure()

    date_details = data[["First Attempt", "Last Attempt"]].copy()
    for column in date_details.columns:
        date_details[column] = pd.to_datetime(
            date_details[column], errors="coerce"
        ).dt.strftime("%d-%m-%Y %H:%M:%S")

    figure.add_trace(go.Bar(
        x=data["Volume Step (mL)"], y=data["Attempts"],
        name="Attempts", yaxis="y2",
        width=float(step_volume_ml) * 0.62,
        marker={
            "color": "rgba(181, 211, 143, 0.55)",
            "line": {"color": "rgba(123, 158, 83, 0.85)", "width": 1},
        },
        customdata=date_details.to_numpy(),
        hovertemplate=(
            "<b>Attempts</b><br>Volume step: %{x:.1f} mL<br>"
            "Number of attempts: %{y:.0f}<br>First attempt: %{customdata[0]}<br>"
            "Last attempt: %{customdata[1]}<extra></extra>"
        ),
    ))

    if pressure_mode == "Pressure Step":
        figure.add_trace(go.Scatter(
            x=data["Volume Step (mL)"], y=data["Pressure Step (bar)"],
            mode="lines+markers", name="Pressure Step (bar)",
            line={"color": "#7030A0", "width": 4, "shape": "hv"},
            marker={"size": 9, "color": "#7030A0", "symbol": "square"},
            hovertemplate=(
                "<b>Pressure Step</b><br>Volume step: %{x:.1f} mL<br>"
                "Recipe pressure step: %{y:.0f} bar<extra></extra>"
            ),
        ))
    else:
        figure.add_trace(go.Scatter(
            x=data["Volume Step (mL)"], y=data["Max Loadcell Left (bar)"],
            mode="lines+markers", name="Max Loadcell Left (bar)",
            line={"color": "#0057B8", "width": 4, "shape": "hv"},
            marker={"size": 9, "color": "#0057B8", "symbol": "circle"},
            hovertemplate=(
                "<b>Max Loadcell Left</b><br>Volume step: %{x:.1f} mL<br>"
                "Maximum pressure: %{y:.2f} bar<extra></extra>"
            ),
        ))
        figure.add_trace(go.Scatter(
            x=data["Volume Step (mL)"], y=data["Max Loadcell Right (bar)"],
            mode="lines+markers", name="Max Loadcell Right (bar)",
            line={"color": "#D62728", "width": 4, "shape": "hv"},
            marker={"size": 9, "color": "#D62728", "symbol": "diamond"},
            hovertemplate=(
                "<b>Max Loadcell Right</b><br>Volume step: %{x:.1f} mL<br>"
                "Maximum pressure: %{y:.2f} bar<extra></extra>"
            ),
        ))

    attempts_max_val = data["Attempts"].max(skipna=True) if not data.empty else 1
    max_attempts = int(attempts_max_val) if pd.notna(attempts_max_val) else 1
    vol_max_val = data["Volume Step (mL)"].max(skipna=True) if not data.empty else 0.0
    max_volume_step = float(vol_max_val) if pd.notna(vol_max_val) else 0.0
    x_max = max(float(step_volume_ml) * 12, max_volume_step + float(step_volume_ml))

    if not data.empty:
        pressure_max_val = (
            data["Pressure Step (bar)"].max(skipna=True)
            if pressure_mode == "Pressure Step"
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
        xaxis={
            "title": {"text": "<b>VOLUME STEP (mL)</b>", "standoff": 18},
            "range": [0, x_max], "dtick": float(step_volume_ml),
            "showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1,
        },
        yaxis={
            "title": {"text": "<b>PRESSURE (bar)</b>", "standoff": 12},
            "range": [0, y_max],
            "dtick": float(pressure_step_bar) if pressure_mode == "Pressure Step" else 20,
            "showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1,
        },
        yaxis2={
            "title": {"text": "<b>ATTEMPTS</b>", "standoff": 12},
            "overlaying": "y", "side": "right",
            "range": [0, max(4, max_attempts + 1)], "dtick": 1,
            "showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1,
        },
        barmode="overlay", hovermode="x unified",
        legend={
            "orientation": "h", "x": 0.5, "xanchor": "center",
            "y": 1.03, "yanchor": "bottom",
            "font": {"family": "Times New Roman", "size": 12},
            "bgcolor": "rgba(255,255,255,0.9)",
        },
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
    work["Normalized Step"] = (
        work["Step Name"].astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.casefold()
    )
    work = work[work["Normalized Step"].isin({
        "start timeout timer", "vacuum timers", "stop vacuum timer", "revacuum"
    })]
    work = work.sort_values(
        ["Extruder", "Run Number", "Source Page", "Source Line"], kind="stable"
    ).drop_duplicates(["Extruder", "Run Number", "Date & Time", "Normalized Step"])

    output = []
    for (extruder, run_number), group in work.groupby(["Extruder", "Run Number"], sort=True):
        starts = group[group["Normalized Step"].eq("start timeout timer")]
        if starts.empty:
            continue
        time_zero = starts.iloc[0]["Date & Time"]
        last_timer = None
        for _, row in group.iterrows():
            event_time, step = row["Date & Time"], row["Normalized Step"]
            if pd.isna(event_time) or event_time < time_zero:
                continue
            rise, paired_start = pd.NA, pd.NaT
            if step == "vacuum timers":
                last_timer = event_time
            elif step == "stop vacuum timer" and last_timer is not None and last_timer <= event_time:
                rise = (event_time - last_timer).total_seconds()
                paired_start = last_timer
            output.append({
                "Extruder": int(extruder),
                "Run Number": int(run_number),
                "Date & Time": event_time,
                "Step Name": row["Step Name"],
                "Time taken to reach vacuum rise (min)": (event_time - time_zero).total_seconds() / 60,
                "Rise time (Sec)": rise,
                "Vacuum Timer Start": paired_start,
                "Source Page": row["Source Page"],
            })
    result = pd.DataFrame(output, columns=columns)
    if not result.empty:
        result["Rise time (Sec)"] = pd.to_numeric(result["Rise time (Sec)"], errors="coerce")
    return result


def assign_mixing_runs_from_summaries(mixing_data, summaries):
    """Recover Mixing run numbers using process start/end windows."""
    data = mixing_data.copy()
    if data.empty:
        return data
    if "Run Number" in data.columns and data["Run Number"].notna().any():
        return data
    data["Run Number"] = pd.NA
    data["Process Start"] = pd.NaT
    mixing_summaries = summaries[summaries["Stage"].eq("MIXING")].copy()
    if mixing_summaries.empty:
        data["Run Number"] = 1
        return data
    mixing_summaries = mixing_summaries.sort_values("Source Page")
    if "Run Number" not in mixing_summaries.columns:
        mixing_summaries["Run Number"] = (
            mixing_summaries.groupby("Extruder", dropna=False).cumcount() + 1
        )
    for _, run in mixing_summaries.iterrows():
        start = run.get("Process start")
        end = run.get("Process end")
        mask = data["Extruder"].eq(run["Extruder"])
        if pd.notna(start):
            mask &= data["Date & Time"].ge(start)
        if pd.notna(end):
            mask &= data["Date & Time"].le(end)
        data.loc[mask, "Run Number"] = int(run["Run Number"])
        data.loc[mask, "Process Start"] = start
    data["Run Number"] = pd.to_numeric(
        data["Run Number"], errors="coerce"
    ).fillna(1).astype(int)
    return data


def ensure_mixing_pressure_schema(mixing_pressure_table, datalog, summaries):
    """Return a Mixing pressure table with the current split-run schema."""
    required_columns = {
        "Extruder", "Run Number", "Process Start", "Orifice", "Cycle",
        "Max Pressure Left - Move Right (bar)",
        "Max Pressure Right - Move Left (bar)",
    }
    table = (
        mixing_pressure_table.copy()
        if isinstance(mixing_pressure_table, pd.DataFrame)
        else pd.DataFrame()
    )
    if not table.empty and required_columns.issubset(table.columns):
        table["Run Number"] = pd.to_numeric(
            table["Run Number"], errors="coerce"
        ).fillna(1).astype(int)
        return table

    mixing_data = (
        datalog[datalog["Stage"].eq("MIXING")].copy()
        if isinstance(datalog, pd.DataFrame)
        and not datalog.empty
        and "Stage" in datalog.columns
        else pd.DataFrame()
    )
    if mixing_data.empty:
        return build_mixing_max_pressure_table(mixing_data)

    mixing_data = assign_mixing_runs_from_summaries(mixing_data, summaries)
    rebuilt = build_mixing_max_pressure_table(mixing_data)
    if "Run Number" not in rebuilt.columns:
        rebuilt["Run Number"] = 1
    if "Process Start" not in rebuilt.columns:
        rebuilt["Process Start"] = pd.NaT
    rebuilt["Run Number"] = pd.to_numeric(
        rebuilt["Run Number"], errors="coerce"
    ).fillna(1).astype(int)
    return rebuilt


def build_mixing_max_pressure_table(mixing_data):
    """Calculate directional maximum pressure for each extrusion cycle."""
    columns = [
        "Extruder", "Run Number", "Process Start", "Orifice", "Cycle",
        "Max Pressure Left - Move Right (bar)",
        "Max Pressure Right - Move Left (bar)",
        "Move Right Start", "Move Right End",
        "Move Left Start", "Move Left End",
        "Move Right Source Pages", "Move Left Source Pages",
    ]
    if mixing_data.empty:
        return pd.DataFrame(columns=columns)

    work = mixing_data.copy()
    work["Current Cycle"] = pd.to_numeric(work["Current Cycle"], errors="coerce")
    work["Loadcell Left (bar)"] = pd.to_numeric(work["Loadcell Left (bar)"], errors="coerce")
    work["Loadcell Right (bar)"] = pd.to_numeric(work["Loadcell Right (bar)"], errors="coerce")
    work["Step Name"] = work["Step Name"].map(normalize_mixing_step_name)
    work["Normalized Step"] = (
        work["Step Name"].astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.casefold()
    )

    patterns = {
        "5 mm": r"extrusion\s*:?\s*5\s*mm\s+to\s+accumulator\s+(?:right|left)",
        "3.8 mm": r"extrusion\s*:?\s*3[.,]8\s*mm\s+to\s+accumulator\s+(?:right|left)",
        "2 mm": r"extrusion\s*:?\s*2\s*mm\s+to\s+accumulator\s+(?:right|left)",
        "1.5 mm": r"extrusion\s*:?\s*1[.,]5\s*mm\s+to\s+accumulator\s+(?:right|left)",
    }
    output = []

    if "Run Number" not in work.columns:
        work["Run Number"] = 1
    if "Process Start" not in work.columns:
        work["Process Start"] = pd.NaT

    for (extruder, run_number), extruder_data in work.groupby(
        ["Extruder", "Run Number"], sort=True, dropna=False
    ):
        process_start = extruder_data["Process Start"].dropna().min()
        for orifice, pattern in patterns.items():
            stage_data = extruder_data[
                extruder_data["Normalized Step"].str.contains(pattern, regex=True, na=False)
            ].copy()
            stage_data = stage_data[stage_data["Current Cycle"].gt(0)]
            if stage_data.empty:
                continue

            for cycle, cycle_data in stage_data.groupby("Current Cycle", sort=True):
                right_move = cycle_data[
                    cycle_data["Normalized Step"].str.endswith("accumulator right")
                ]
                left_move = cycle_data[
                    cycle_data["Normalized Step"].str.endswith("accumulator left")
                ]

                output.append({
                    "Extruder": int(extruder),
                    "Run Number": int(run_number) if pd.notna(run_number) else 1,
                    "Process Start": process_start,
                    "Orifice": orifice,
                    "Cycle": int(cycle),
                    "Max Pressure Left - Move Right (bar)": (
                        right_move["Loadcell Left (bar)"].max()
                        if not right_move.empty else pd.NA
                    ),
                    "Max Pressure Right - Move Left (bar)": (
                        left_move["Loadcell Right (bar)"].max()
                        if not left_move.empty else pd.NA
                    ),
                    "Move Right Start": right_move["Date & Time"].min() if not right_move.empty else pd.NaT,
                    "Move Right End": right_move["Date & Time"].max() if not right_move.empty else pd.NaT,
                    "Move Left Start": left_move["Date & Time"].min() if not left_move.empty else pd.NaT,
                    "Move Left End": left_move["Date & Time"].max() if not left_move.empty else pd.NaT,
                    "Move Right Source Pages": (
                        ", ".join(map(str, sorted(right_move["Source Page"].dropna().astype(int).unique())))
                        if not right_move.empty else ""
                    ),
                    "Move Left Source Pages": (
                        ", ".join(map(str, sorted(left_move["Source Page"].dropna().astype(int).unique())))
                        if not left_move.empty else ""
                    ),
                })

    result = pd.DataFrame(output, columns=columns)
    if result.empty:
        return result
    pressure_columns = [
        "Max Pressure Left - Move Right (bar)",
        "Max Pressure Right - Move Left (bar)",
    ]
    result[pressure_columns] = result[pressure_columns].apply(pd.to_numeric, errors="coerce")
    return result.sort_values(["Extruder", "Run Number", "Orifice", "Cycle"]).reset_index(drop=True)


def build_blending_max_pressure_table(blending_data):
    """Calculate directional maximum pressure for Pre- and Post-pH blending cycles per run."""
    columns = [
        "Extruder", "Run Number", "Blending Phase", "Cycle",
        "Max Pressure Left - Move Right (bar)",
        "Max Pressure Right - Move Left (bar)",
        "Move Right Start", "Move Right End",
        "Move Left Start", "Move Left End",
        "Move Right Source Pages", "Move Left Source Pages",
    ]
    if blending_data.empty:
        return pd.DataFrame(columns=columns)

    work = blending_data.copy()
    if "Run Number" not in work.columns:
        work["Run Number"] = 1
    work["Run Number"] = pd.to_numeric(work["Run Number"], errors="coerce").fillna(1).astype(int)
    work["Current Cycle"] = pd.to_numeric(work["Current Cycle"], errors="coerce")
    work["Loadcell Left (bar)"] = pd.to_numeric(work["Loadcell Left (bar)"], errors="coerce")
    work["Loadcell Right (bar)"] = pd.to_numeric(work["Loadcell Right (bar)"], errors="coerce")
    work["Normalized Step"] = (
        work["Step Name"].astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.casefold()
    )
    work = work[
        work["Normalized Step"].str.match(
            r"^blending to accumulator (?:right|left)$", na=False
        )
        & work["Current Cycle"].gt(0)
    ].sort_values(["Extruder", "Run Number", "Source Page", "Source Line"], kind="stable")

    phase_frames = []
    for _, group in work.groupby(["Extruder", "Run Number"], sort=True):
        group = group.copy()
        phase = "Pre-pH Blending"
        previous_cycle = None
        phases = []
        for cycle in group["Current Cycle"]:
            if (
                phase == "Pre-pH Blending"
                and previous_cycle is not None
                and cycle < previous_cycle
                and cycle <= 5
            ):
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
        right_move = cycle_data[
            cycle_data["Normalized Step"].eq("blending to accumulator right")
        ]
        left_move = cycle_data[
            cycle_data["Normalized Step"].eq("blending to accumulator left")
        ]
        output.append({
            "Extruder": int(extruder),
            "Run Number": int(run_number),
            "Blending Phase": phase,
            "Cycle": int(cycle),
            "Max Pressure Left - Move Right (bar)": (
                right_move["Loadcell Left (bar)"].max()
                if not right_move.empty else pd.NA
            ),
            "Max Pressure Right - Move Left (bar)": (
                left_move["Loadcell Right (bar)"].max()
                if not left_move.empty else pd.NA
            ),
            "Move Right Start": right_move["Date & Time"].min() if not right_move.empty else pd.NaT,
            "Move Right End": right_move["Date & Time"].max() if not right_move.empty else pd.NaT,
            "Move Left Start": left_move["Date & Time"].min() if not left_move.empty else pd.NaT,
            "Move Left End": left_move["Date & Time"].max() if not left_move.empty else pd.NaT,
            "Move Right Source Pages": (
                ", ".join(map(str, sorted(right_move["Source Page"].dropna().astype(int).unique())))
                if not right_move.empty else ""
            ),
            "Move Left Source Pages": (
                ", ".join(map(str, sorted(left_move["Source Page"].dropna().astype(int).unique())))
                if not left_move.empty else ""
            ),
        })

    result = pd.DataFrame(output, columns=columns)
    pressure_columns = [
        "Max Pressure Left - Move Right (bar)",
        "Max Pressure Right - Move Left (bar)",
    ]
    result[pressure_columns] = result[pressure_columns].apply(pd.to_numeric, errors="coerce")
    phase_order = pd.CategoricalDtype(
        ["Pre-pH Blending", "Post-pH Blending"], ordered=True
    )
    result["Blending Phase"] = result["Blending Phase"].astype(phase_order)
    return result.sort_values(
        ["Extruder", "Run Number", "Blending Phase", "Cycle"]
    ).reset_index(drop=True)


def create_blending_pressure_plot(table, extruder, run_number, phase, batch_number):
    """Create an interactive maximum-pressure plot for one Blending run and phase."""
    data = table[
        table["Extruder"].eq(extruder)
        & table["Run Number"].eq(run_number)
        & table["Blending Phase"].astype(str).eq(phase)
    ].sort_values("Cycle").copy()

    figure = go.Figure()
    series = [
        (
            "Max Pressure Left - Move Right (bar)",
            "Loadcell Left Max - movement to accumulator right",
            "#9BBB59", "triangle-up",
            ["Move Right Start", "Move Right End", "Move Right Source Pages"],
        ),
        (
            "Max Pressure Right - Move Left (bar)",
            "Loadcell Right Max - movement to accumulator left",
            "#4F81BD", "diamond",
            ["Move Left Start", "Move Left End", "Move Left Source Pages"],
        ),
    ]
    for column, name, color, symbol, detail_columns in series:
        values = data.dropna(subset=[column]).copy()
        if values.empty:
            continue
        custom = values[detail_columns].copy()
        for date_column in detail_columns[:2]:
            custom[date_column] = pd.to_datetime(
                custom[date_column], errors="coerce"
            ).dt.strftime("%d-%m-%Y %H:%M:%S")
        figure.add_trace(go.Scatter(
            x=values["Cycle"], y=values[column],
            mode="lines+markers", name=name,
            customdata=custom.to_numpy(),
            line={"color": color, "width": 2},
            marker={"color": color, "size": 8, "symbol": symbol},
            hovertemplate=(
                f"<b>{name}</b><br>"
                f"Run: {int(run_number)}<br>"
                f"Phase: {phase}<br>"
                "Cycle: %{x}<br>"
                "Maximum pressure: %{y:.2f} bar<br>"
                "Movement start: %{customdata[0]}<br>"
                "Movement end: %{customdata[1]}<br>"
                "Source page(s): %{customdata[2]}"
                "<extra></extra>"
            ),
        ))

    expected_cycles = 60 if phase == "Pre-pH Blending" else 100
    max_cycle = int(data["Cycle"].max()) if not data.empty else expected_cycles
    x_max = max(expected_cycles, max_cycle) + 2
    max_pressure = data[[
        "Max Pressure Left - Move Right (bar)",
        "Max Pressure Right - Move Left (bar)",
    ]].max().max() if not data.empty else 160
    y_max = max(160, float(max_pressure) * 1.12) if pd.notna(max_pressure) else 160
    figure.update_layout(
        title={
            "text": f"{batch_number}<br>EXTRUDER - {int(extruder)} | RUN {int(run_number)} | {phase}",
            "x": 0.5, "xanchor": "center",
        },
        xaxis_title="Cycles", yaxis_title="Maximum Pressure (bar)",
        xaxis={"range": [0, x_max], "showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1},
        yaxis={"range": [0, y_max], "showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1},
        hovermode="closest",
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.20},
        height=620,
        margin={"l": 70, "r": 30, "t": 100, "b": 120},
    )
    return figure


def create_wetting_rise_time_plot(table, batch_number, limit):
    """Create an interactive Plotly chart with point-level hover details per extruder run."""
    normalized_steps = (
        table["Step Name"].astype(str)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
        .str.casefold()
    )
    plot_data = table[normalized_steps.eq("stop vacuum timer")].dropna(
        subset=["Time taken to reach vacuum rise (min)", "Rise time (Sec)"]
    ).copy()
    if "Run Number" not in plot_data.columns:
        plot_data["Run Number"] = 1

    figure = go.Figure()
    styles = {
        1: {"symbol": "triangle-up", "color": "#9BBB59"},
        2: {"symbol": "x", "color": "#35A9D6"},
        3: {"symbol": "circle", "color": "#4F81BD"},
    }
    run_symbols = ["triangle-up", "x", "circle", "square", "diamond", "star"]

    runs_per_extruder = (
        plot_data.groupby("Extruder")["Run Number"].nunique().to_dict()
        if not plot_data.empty else {}
    )

    for (extruder, run_number), values in plot_data.groupby(["Extruder", "Run Number"], sort=True):
        values = values.sort_values("Time taken to reach vacuum rise (min)", kind="stable")
        base_style = styles.get(
            int(extruder),
            {"symbol": "circle", "color": "#666666"},
        )
        has_multiple_runs = runs_per_extruder.get(extruder, 1) > 1
        label = (
            f"EXTRUDER - {int(extruder):02d} (Run {int(run_number)})"
            if has_multiple_runs
            else f"EXTRUDER - {int(extruder):02d}"
        )
        symbol = (
            run_symbols[(int(run_number) - 1) % len(run_symbols)]
            if has_multiple_runs
            else base_style["symbol"]
        )
        custom_data = values[[
            "Date & Time", "Step Name", "Vacuum Timer Start", "Source Page", "Run Number"
        ]].copy()
        custom_data["Date & Time"] = custom_data["Date & Time"].dt.strftime("%d-%m-%Y %H:%M:%S")
        custom_data["Vacuum Timer Start"] = custom_data["Vacuum Timer Start"].dt.strftime("%d-%m-%Y %H:%M:%S")

        figure.add_trace(go.Scatter(
            x=values["Time taken to reach vacuum rise (min)"],
            y=values["Rise time (Sec)"],
            mode="markers",
            name=label,
            customdata=custom_data.to_numpy(),
            marker={
                "symbol": symbol,
                "color": base_style["color"],
                "size": 9,
                "line": {"width": 1, "color": base_style["color"]},
            },
            hovertemplate=(
                "<b>%{fullData.name}</b><br>"
                "Run: %{customdata[4]}<br>"
                "Date & Time: %{customdata[0]}<br>"
                "Step Name: %{customdata[1]}<br>"
                "Elapsed time: %{x:.3f} min<br>"
                "Rise time: %{y:.0f} sec<br>"
                "Vacuum Timer Start: %{customdata[2]}<br>"
                "Source Page: %{customdata[3]}"
                "<extra></extra>"
            ),
        ))

    x_max = max(
        10.0,
        float(plot_data["Time taken to reach vacuum rise (min)"].max()) * 1.08
        if not plot_data.empty else 10.0,
    )
    figure.add_hline(
        y=limit,
        line_color="#C0504D",
        line_width=3,
        annotation_text="RISE TIME LIMIT",
        annotation_position="top right",
        annotation_font_color="#C0504D",
    )
    figure.update_layout(
        title={"text": str(batch_number), "x": 0.5, "xanchor": "center"},
        xaxis_title="Time taken to reach vacuum rise (min)",
        yaxis_title="Rise time (Sec)",
        xaxis={"range": [0, x_max], "showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1},
        yaxis={"range": [0, max(700.0, limit * 1.15)], "showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1},
        hovermode="closest",
        legend={"x": 0.72, "y": 0.45, "bgcolor": "rgba(255,255,255,0.65)"},
        height=700,
        margin={"l": 70, "r": 30, "t": 80, "b": 70},
    )
    return figure


# =============================================================================
# GRAPH STYLING, INTERACTIVE HTML EXPORT, AND EXCEL GENERATION
# =============================================================================

def _hex_to_rgba(hex_color, opacity):
    """Convert #RRGGBB to an rgba() string accepted by Plotly."""
    color = str(hex_color).lstrip("#")
    if len(color) != 6:
        color = "FFFFFF"
    red, green, blue = (int(color[index:index + 2], 16) for index in (0, 2, 4))
    return f"rgba({red},{green},{blue},{float(opacity):.3f})"


def _legend_layout_from_state(font_family, default_font_size):
    """Translate sidebar controls into Plotly legend layout properties."""
    preset = st.session_state.get("legend_box_preset", "Horizontal rectangle")
    position = st.session_state.get("legend_position_preset", "Bottom center")

    preset_values = {
        "Horizontal rectangle": ("h", 520, 35),
        "Vertical rectangle": ("v", 240, 70),
        "Compact square": ("v", 260, 45),
        "Wide rectangle": ("h", 900, 28),
    }
    if preset in preset_values:
        orientation, width, height_percent = preset_values[preset]
    else:
        orientation = (
            "h" if st.session_state.get("legend_orientation", "Horizontal")
            == "Horizontal" else "v"
        )
        width = int(st.session_state.get("legend_box_width", 520))
        height_percent = int(st.session_state.get("legend_box_height_percent", 35))

    positions = {
        "Bottom center": (0.5, -0.20, "center", "top"),
        "Top center": (0.5, 1.02, "center", "bottom"),
        "Right": (1.02, 0.5, "left", "middle"),
        "Left": (-0.02, 0.5, "right", "middle"),
    }
    if position == "Custom":
        x_value = float(st.session_state.get("legend_custom_x", 0.5))
        y_value = float(st.session_state.get("legend_custom_y", -0.20))
        x_anchor, y_anchor = "center", "top"
    else:
        x_value, y_value, x_anchor, y_anchor = positions[position]

    background = _hex_to_rgba(
        st.session_state.get("legend_background_color", "#FFFFFF"),
        st.session_state.get("legend_background_opacity", 0.90),
    )
    legend = {
        "visible": bool(st.session_state.get("legend_visible", True)),
        "orientation": orientation,
        "x": x_value,
        "y": y_value,
        "xanchor": x_anchor,
        "yanchor": y_anchor,
        "bgcolor": background,
        "bordercolor": st.session_state.get("legend_border_color", "#000000"),
        "borderwidth": float(st.session_state.get("legend_border_width", 1.0)),
        "font": {
            "family": font_family,
            "size": int(st.session_state.get("legend_font_size", default_font_size)),
            "color": "#000000",
        },
        "maxheight": max(0.10, min(1.0, height_percent / 100.0)),
        "itemsizing": "constant",
        "tracegroupgap": 6,
    }
    if orientation == "h":
        legend["entrywidth"] = max(40, width // 3)
        legend["entrywidthmode"] = "pixels"
    return legend


def graph_style_signature(font_family, font_size):
    """Hash current graph typography and legend settings to prevent stale HTML exports."""
    parts = [
        str(font_family),
        str(int(font_size)),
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
    """Apply typography, grids, borders, and Excel-style legend settings."""
    size = int(font_size)
    figure.update_layout(
        font={"family": font_family, "size": size, "color": "#000000"},
        title_font={"family": font_family, "size": size, "color": "#000000"},
        paper_bgcolor="white", plot_bgcolor="white",
        showlegend=bool(st.session_state.get("legend_visible", True)),
        legend=_legend_layout_from_state(font_family, size),
    )
    figure.update_xaxes(
        showgrid=True, gridcolor="#C7C7C7", gridwidth=1,
        showline=True, mirror=True, linewidth=1.5,
        linecolor="#000000", ticks="outside",
        tickfont={"family": font_family, "size": size, "color": "#000000"},
        title_font={"family": font_family, "size": size, "color": "#000000"},
    )
    figure.update_yaxes(
        showgrid=True, gridcolor="#C7C7C7", gridwidth=1,
        showline=True, mirror=True, linewidth=1.5,
        linecolor="#000000", ticks="outside",
        tickfont={"family": font_family, "size": size, "color": "#000000"},
        title_font={"family": font_family, "size": size, "color": "#000000"},
    )
    return figure


def graph_display_controls():
    """Sidebar controls shared by every graph, including Excel-style legends."""
    with st.sidebar:
        st.markdown("### Application Controls")
        if st.button("Clear processed reports and cache", width="stretch"):
            st.cache_data.clear()
            generated_prefixes = ("generated_excel_", "generated_html_")
            for state_key in list(st.session_state):
                if state_key.startswith(generated_prefixes):
                    del st.session_state[state_key]
            for state_key in (
                "pdf_processing_status",
                "pdf_processing_errors",
                "upload_fingerprints",
            ):
                st.session_state.pop(state_key, None)
            gc.collect()
            st.rerun()
        st.caption(
            "Use this before uploading a completely new report set if the app "
            "becomes slow."
        )

        st.markdown("### Graph Controls")
        family = st.selectbox(
            "Graph font",
            ["Times New Roman", "Arial", "Calibri", "Georgia"],
            index=0,
            key="graph_font_family",
        )
        preset = st.selectbox(
            "Graph font size",
            ["10 pt", "12 pt", "14 pt", "16 pt", "18 pt", "20 pt", "Custom"],
            index=1,
            key="graph_font_size_preset",
        )
        if preset == "Custom":
            size = int(st.number_input(
                "Custom font size", min_value=8, max_value=30,
                value=12, step=1, key="graph_custom_font_size",
            ))
        else:
            size = int(preset.split()[0])

        with st.expander("Legend Box Controls", expanded=False):
            box_preset = st.selectbox(
                "Legend box preset",
                [
                    "Horizontal rectangle", "Vertical rectangle",
                    "Compact square", "Wide rectangle", "Custom",
                ],
                index=0,
                key="legend_box_preset",
            )
            position_preset = st.selectbox(
                "Legend position",
                ["Bottom center", "Top center", "Right", "Left", "Custom"],
                index=0,
                key="legend_position_preset",
            )
            custom_box_disabled = box_preset != "Custom"
            custom_pos_disabled = position_preset != "Custom"

            st.radio(
                "Legend orientation",
                ["Horizontal", "Vertical"],
                horizontal=True,
                key="legend_orientation",
                disabled=custom_box_disabled,
            )
            legend_col1, legend_col2 = st.columns(2)
            legend_col1.number_input(
                "Custom X", min_value=-1.0, max_value=2.0,
                value=0.5, step=0.05, key="legend_custom_x",
                disabled=custom_pos_disabled,
            )
            legend_col2.number_input(
                "Custom Y", min_value=-1.0, max_value=2.0,
                value=-0.20, step=0.05, key="legend_custom_y",
                disabled=custom_pos_disabled,
            )
            size_col1, size_col2 = st.columns(2)
            size_col1.number_input(
                "Box width (px)", min_value=80, max_value=1200,
                value=520, step=20, key="legend_box_width",
                disabled=custom_box_disabled,
            )
            size_col2.number_input(
                "Box height (%)", min_value=10, max_value=100,
                value=35, step=5, key="legend_box_height_percent",
                disabled=custom_box_disabled,
            )
            style_col1, style_col2 = st.columns(2)
            style_col1.number_input(
                "Border width", min_value=0.0, max_value=10.0,
                value=1.0, step=0.5, key="legend_border_width",
            )
            style_col2.number_input(
                "Legend font size", min_value=8, max_value=30,
                value=12, step=1, key="legend_font_size",
            )
            color_col1, color_col2 = st.columns(2)
            color_col1.color_picker(
                "Background", value="#FFFFFF", key="legend_background_color",
            )
            color_col2.color_picker(
                "Border", value="#000000", key="legend_border_color",
            )
            st.slider(
                "Background opacity", min_value=0.0, max_value=1.0,
                value=0.90, step=0.05, key="legend_background_opacity",
            )
            st.checkbox(
                "Show legend", value=True, key="legend_visible",
            )
            st.caption(
                "Switch Legend box preset or Legend position to Custom to edit "
                "orientation, box dimensions, or X/Y coordinates directly."
            )
    return family, size


def create_editable_interactive_html(figure):
    """Export HTML with movable labels, manual X/Y limits, and preserved legend controls."""
    html_figure = go.Figure(figure)
    html_figure.update_xaxes(rangeslider={"visible": False}, fixedrange=False)
    html_figure.update_yaxes(fixedrange=False)
    apply_graph_style(
        html_figure,
        html_figure.layout.font.family or "Times New Roman",
        html_figure.layout.font.size or 12,
    )
    config = {
        "editable": True,
        "edits": {
            "annotationPosition": True, "annotationText": True,
            "axisTitleText": True, "legendPosition": True,
            "legendText": True, "shapePosition": True, "titleText": True,
        },
        "displaylogo": False, "scrollZoom": True, "responsive": True,
        "toImageButtonOptions": {"format": "png", "scale": 2},
    }
    html = pio.to_html(
        html_figure, include_plotlyjs=True, full_html=True,
        config=config, div_id="editable_plot",
    )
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
  if(m){
   const toHex=function(n){return Math.max(0,Math.min(255,parseInt(n,10))).toString(16).padStart(2,'0');};
   return{hex:'#'+toHex(m[1])+toHex(m[2])+toHex(m[3]),alpha:m[4]!==undefined?parseFloat(m[4]):1};
  }
  return{hex:fallbackHex,alpha:fallbackAlpha};
 };
 const hexToRgba=function(hex,alpha){
  const clean=String(hex||'#ffffff').replace('#','');
  const r=parseInt(clean.slice(0,2),16); const g=parseInt(clean.slice(2,4),16); const b=parseInt(clean.slice(4,6),16);
  const a=Math.max(0,Math.min(1,Number.isNaN(alpha)?0.9:alpha));
  return 'rgba('+(Number.isNaN(r)?255:r)+','+(Number.isNaN(g)?255:g)+','+(Number.isNaN(b)?255:b)+','+a.toFixed(3)+')';
 };
 chart_title_bold.checked=fontIsBold(layout.title&&layout.title.font);
 axis_titles_bold.checked=fontIsBold(layout.xaxis&&layout.xaxis.title&&layout.xaxis.title.font)||fontIsBold(layout.yaxis&&layout.yaxis.title&&layout.yaxis.title.font);
 axis_numbers_bold.checked=fontIsBold(layout.xaxis&&layout.xaxis.tickfont)||fontIsBold(layout.yaxis&&layout.yaxis.tickfont);
 x_grid.checked = !(layout.xaxis && layout.xaxis.showgrid === false);
 y_grid.checked = !(layout.yaxis && layout.yaxis.showgrid === false);
 y2_grid.checked = !!(layout.yaxis2 && layout.yaxis2.showgrid === true);
 if (!(layout.yaxis2)) { y2_grid.disabled = true; y2_grid.parentElement.style.opacity = '0.5'; }
 const lg=layout.legend||{};
 legend_orientation.value=lg.orientation||'h';
 legend_x.value=(lg.x===undefined?0.5:lg.x); legend_y.value=(lg.y===undefined?-0.2:lg.y);
 legend_font_size.value=(lg.font&&lg.font.size)||12;
 legend_border_width.value=(lg.borderwidth===undefined?1:lg.borderwidth);
 legend_show.checked=(layout.showlegend!==false);
 legend_height.value=Math.round((lg.maxheight||0.35)*100);
 legend_width.value=(lg.entrywidth||170)*3;
 const bgParsed=parseColorWithAlpha(lg.bgcolor,'#ffffff',0.9);
 legend_bg.value=bgParsed.hex; legend_bg_opacity.value=bgParsed.alpha.toFixed(2);
 const borderParsed=parseColorWithAlpha(lg.bordercolor,'#000000',1);
 legend_border.value=borderParsed.hex;
 const legendPresets={'Horizontal rectangle':['h',520,35],'Vertical rectangle':['v',240,70],'Compact square':['v',260,45],'Wide rectangle':['h',900,28]};
 legend_shape.onchange=function(){ const p=legendPresets[legend_shape.value]; if(p){legend_orientation.value=p[0];legend_width.value=p[1];legend_height.value=p[2];} };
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
  const titleWeight=chart_title_bold.checked?700:400,axisTitleWeight=axis_titles_bold.checked?700:400,axisNumberWeight=axis_numbers_bold.checked?700:400;
  const u={'font.family':family,'font.size':size,'title.font.family':family,'title.font.size':size,'title.font.weight':titleWeight,'legend.font.family':family,'xaxis.tickfont.family':family,'xaxis.tickfont.size':size,'xaxis.tickfont.weight':axisNumberWeight,'xaxis.title.font.family':family,'xaxis.title.font.size':size,'xaxis.title.font.weight':axisTitleWeight,'yaxis.tickfont.family':family,'yaxis.tickfont.size':size,'yaxis.tickfont.weight':axisNumberWeight,'yaxis.title.font.family':family,'yaxis.title.font.size':size,'yaxis.title.font.weight':axisTitleWeight,'xaxis.showgrid':x_grid.checked,'yaxis.showgrid':y_grid.checked};
  if(layout.yaxis2){u['yaxis2.showgrid']=y2_grid.checked;u['yaxis2.tickfont.family']=family;u['yaxis2.tickfont.size']=size;u['yaxis2.tickfont.weight']=axisNumberWeight;u['yaxis2.title.font.family']=family;u['yaxis2.title.font.size']=size;u['yaxis2.title.font.weight']=axisTitleWeight;}
  if(!Number.isNaN(xmin)&&!Number.isNaN(xmax)&&xmin<xmax)u['xaxis.range']=[xmin,xmax]; if(!Number.isNaN(ymin)&&!Number.isNaN(ymax)&&ymin<ymax)u['yaxis.range']=[ymin,ymax]; Plotly.relayout(plot,u);
 };
 auto_scale.onclick=function(){Plotly.relayout(plot,{'xaxis.autorange':true,'yaxis.autorange':true});x_min.value='';x_max.value='';y_min.value='';y_max.value='';};
});
</script>
"""
    injected = re.sub(
        r"<body[^>]*>",
        lambda match: match.group(0) + controls,
        html,
        count=1,
        flags=re.IGNORECASE,
    )
    return injected.encode("utf-8")


def _write_styled_sheet(writer, frame, sheet_name):
    """Write a DataFrame to Excel and size columns quickly from a bounded sample."""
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
        if not sample.empty:
            data_len = int(sample[col_name].astype(str).str.len().max())
        else:
            data_len = 0
        col_letter = ws.cell(row=1, column=col_idx).column_letter
        ws.column_dimensions[col_letter].width = min(max(header_len, data_len) + 2, 40)


def make_excel(
    batch, overview, summaries, settings, datalog, diagnostics, rejected,
    process_ranges, wetting_rise_table, mixing_pressure_table,
    blending_pressure_table, premix_prepared, premix_blocks, premix_pairs,
    premix_prediction, premix_summary,
    premix_updated_prepared, premix_updated_blocks, premix_updated_pairs,
    premix_updated_prediction, premix_updated_summary,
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
            ("Datalog Diagnostics", diagnostics),
            ("Rejected Rows", rejected),
        ]
        for stage in STAGES:
            stage_frame = (
                datalog[datalog["Stage"].eq(stage)]
                if not datalog.empty else pd.DataFrame()
            )
            sheets.append((f"{stage.title()} Datalog", stage_frame))

        for sheet_name, frame in sheets:
            _write_styled_sheet(writer, frame, sheet_name)
    return output.getvalue()


@st.cache_data(
    show_spinner=False,
    ttl=CACHE_TTL_SECONDS,
    max_entries=CACHE_MAX_REPORTS,
)
def process_uploaded_report(file_name, pdf_bytes, schema_version, extraction_engine):
    """Extract one PDF and run all stage analyses, including both Premixing engines."""
    _ = schema_version
    overall_start = time.perf_counter()
    stage_timings = []

    def record_timing(stage_name, stage_start, details=""):
        elapsed = time.perf_counter() - stage_start
        stage_timings.append({
            "Processing Stage": stage_name,
            "Elapsed Time (s)": round(elapsed, 3),
            "Elapsed Time": (
                f"{elapsed / 60:.2f} min" if elapsed >= 60
                else f"{elapsed:.2f} sec"
            ),
            "Details": details,
        })

    stage_start = time.perf_counter()
    pages = extract_pages(pdf_bytes, extraction_engine)
    page_count = len(pages)
    record_timing(
        "PDF text extraction", stage_start,
        f"{page_count:,} pages | {extraction_engine}",
    )

    stage_start = time.perf_counter()
    batch = parse_batch_details(pages)
    overview = parse_process_overview(pages)
    summaries = parse_process_summaries(pages)
    settings = parse_recipe_settings(pages, summaries)
    premixing_recipe_values = get_premixing_recipe_values(settings)
    record_timing(
        "Report headers and recipe settings", stage_start,
        f"{len(summaries):,} process runs | {len(settings):,} settings",
    )

    stage_start = time.perf_counter()
    datalog, diagnostics, rejected_rows, process_ranges = parse_datalogs(
        pages, summaries
    )
    del pages
    record_timing(
        "Datalog extraction", stage_start,
        f"{len(datalog):,} rows | {len(rejected_rows):,} rejected",
    )

    stage_start = time.perf_counter()
    wetting_data = (
        datalog[datalog["Stage"].eq("WETTING")].copy()
        if not datalog.empty else pd.DataFrame()
    )
    wetting_rise_table = build_wetting_rise_time_table(wetting_data)
    record_timing(
        "Wetting calculations", stage_start,
        f"{len(wetting_data):,} input rows | {len(wetting_rise_table):,} results",
    )

    stage_start = time.perf_counter()
    mixing_data = (
        datalog[datalog["Stage"].eq("MIXING")].copy()
        if not datalog.empty else pd.DataFrame()
    )
    mixing_data = assign_mixing_runs_from_summaries(mixing_data, summaries)
    mixing_pressure_table = build_mixing_max_pressure_table(mixing_data)
    record_timing(
        "Mixing calculations", stage_start,
        f"{len(mixing_data):,} input rows | {len(mixing_pressure_table):,} cycle results",
    )

    stage_start = time.perf_counter()
    blending_data = (
        datalog[datalog["Stage"].eq("BLENDING")].copy()
        if not datalog.empty else pd.DataFrame()
    )
    blending_pressure_table = build_blending_max_pressure_table(blending_data)
    record_timing(
        "Blending calculations", stage_start,
        f"{len(blending_data):,} input rows | {len(blending_pressure_table):,} cycle results",
    )

    premixing_data = (
        datalog[datalog["Stage"].eq("PREMIXING")].copy()
        if not datalog.empty else pd.DataFrame()
    )

    # 1) Present Premixing calculation pipeline
    stage_start = time.perf_counter()
    premix_prepared = prepare_premixing_engineering_data(premixing_data)
    premix_blocks = summarize_premixing_directional_blocks(premix_prepared)
    premix_pairs = pair_premixing_bidirectional_attempts(premix_blocks)
    premix_prediction = reverse_predict_premixing_volume_step(
        premix_pairs,
        premixing_recipe_values["volume_step_ml"],
        premixing_recipe_values["pressure_step_bar"],
        premixing_recipe_values["repeat_cycles"],
    )
    if not premix_pairs.empty and not premix_prediction.empty:
        volume_step_map = premix_prediction[[
            "Extruder", "Run Number", "Bidirectional Attempt ID",
            "Volume step size (mL)", "Volume Step Rule",
        ]].drop_duplicates(["Extruder", "Run Number", "Bidirectional Attempt ID"])
        premix_pairs = premix_pairs.merge(
            volume_step_map,
            on=["Extruder", "Run Number", "Bidirectional Attempt ID"],
            how="left",
        )
    premix_summary = build_premixing_volume_step_summary(premix_prediction)
    record_timing(
        "Premixing calculations (present)", stage_start,
        f"{len(premixing_data):,} input rows | {len(premix_prediction):,} attempts",
    )

    # 2) Updated PLC flowchart state-machine Premixing calculation pipeline
    stage_start = time.perf_counter()
    premix_updated_prepared = prepare_premixing_engineering_data_updated(premixing_data)
    premix_updated_blocks = summarize_premixing_directional_blocks_updated(premix_updated_prepared)
    premix_updated_pairs = pair_premixing_bidirectional_attempts_updated(premix_updated_blocks)
    premix_updated_prediction = reverse_predict_premixing_volume_step_updated(
        premix_updated_pairs,
        premixing_recipe_values["volume_step_ml"],
        premixing_recipe_values["pressure_step_bar"],
        premixing_recipe_values["repeat_cycles"],
        profiles_by_run=premixing_recipe_values.get("profiles_by_run"),
        initial_pressure_bar=premixing_recipe_values.get("initial_pressure_bar"),
        max_pressure_bar=premixing_recipe_values.get("max_pressure_bar"),
    )
    if not premix_updated_pairs.empty and not premix_updated_prediction.empty:
        upd_volume_step_map = premix_updated_prediction[[
            "Extruder", "Run Number", "Bidirectional Attempt ID",
            "Volume step size (mL)", "Pressure Step (bar)", "Volume Step Rule",
        ]].drop_duplicates(["Extruder", "Run Number", "Bidirectional Attempt ID"])
        premix_updated_pairs = premix_updated_pairs.merge(
            upd_volume_step_map,
            on=["Extruder", "Run Number", "Bidirectional Attempt ID"],
            how="left",
        )
    premix_updated_summary = build_premixing_volume_step_summary(premix_updated_prediction)
    record_timing(
        "Premixing calculations (updated)", stage_start,
        f"{len(premixing_data):,} input rows | {len(premix_updated_prediction):,} attempts",
    )

    stage_start = time.perf_counter()
    result = {
        "file_name": file_name,
        "page_count": page_count,
        "batch": batch,
        "overview": overview,
        "summaries": summaries,
        "settings": settings,
        "datalog": datalog,
        "diagnostics": diagnostics,
        "rejected_rows": rejected_rows,
        "process_ranges": process_ranges,
        "wetting_rise_table": wetting_rise_table,
        "mixing_pressure_table": mixing_pressure_table,
        "blending_pressure_table": blending_pressure_table,
        "premix_prepared": premix_prepared,
        "premix_blocks": premix_blocks,
        "premix_pairs": premix_pairs,
        "premix_prediction": premix_prediction,
        "premix_summary": premix_summary,
        "premix_updated_prepared": premix_updated_prepared,
        "premix_updated_blocks": premix_updated_blocks,
        "premix_updated_pairs": premix_updated_pairs,
        "premix_updated_prediction": premix_updated_prediction,
        "premix_updated_summary": premix_updated_summary,
        "premixing_recipe_values": premixing_recipe_values,
        "premixing_step_volume_ml": float(premixing_recipe_values["volume_step_ml"]),
    }
    record_timing("Result packaging", stage_start, "Prepared tables for review and export")

    total_elapsed = time.perf_counter() - overall_start
    stage_timings.append({
        "Processing Stage": "TOTAL PROCESSING TIME",
        "Elapsed Time (s)": round(total_elapsed, 3),
        "Elapsed Time": (
            f"{total_elapsed / 60:.2f} min" if total_elapsed >= 60
            else f"{total_elapsed:.2f} sec"
        ),
        "Details": f"{page_count:,} PDF pages processed",
    })
    result["processing_timings"] = pd.DataFrame(stage_timings)
    result["total_processing_seconds"] = round(total_elapsed, 3)
    return result


def result_to_excel(result):
    """Create the complete Excel workbook for one processed report."""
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
    )


def safe_output_name(value):
    """Create a filesystem-safe output name."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._")
    return cleaned or "batch"


def uploaded_report_fingerprint(uploaded_file):
    """Stable SHA-256 identifier cached per upload instance to prevent collisions."""
    cache = st.session_state.setdefault("upload_fingerprints", {})
    cache_key = getattr(uploaded_file, "file_id", None) or (
        uploaded_file.name, uploaded_file.size
    )
    if cache_key not in cache:
        digest = hashlib.sha256(uploaded_file.getvalue()).hexdigest()[:16]
        cache[cache_key] = f"{safe_output_name(Path(uploaded_file.name).stem)}_{digest}"
    return cache[cache_key]


def main():
    if st.session_state.get("active_app_schema_version") != APP_SCHEMA_VERSION:
        st.cache_data.clear()
        st.session_state["active_app_schema_version"] = APP_SCHEMA_VERSION
        for state_key in (
            "pdf_processing_status",
            "pdf_processing_errors",
            "upload_fingerprints",
        ):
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
        options=[
            "Fastest - Poppler pdftotext",
            "Ultra Fast - PyMuPDF text",
            "Layout - PyMuPDF words",
            "Compatibility - pypdf",
        ],
        index=0,
        help=(
            "Fastest Poppler is recommended for very large reports. The app "
            "automatically falls back to PyMuPDF if Poppler cannot read a file."
        ),
    )

    if extraction_engine == "Ultra Fast - PyMuPDF text":
        st.info(
            "PyMuPDF reduced the 4,874-page report to about 2.5 minutes. For "
            "additional improvement, use Fastest - Poppler pdftotext."
        )
    if extraction_engine == "Compatibility - pypdf":
        st.warning(
            "Compatibility - pypdf is very slow for large reports. Select "
            "Fastest - Poppler pdftotext or Ultra Fast - PyMuPDF text unless "
            "the fast output is incorrect."
        )

    st.markdown("### Premixing recipe configuration")
    st.info(
        "Volume step size, pressure step size, and repeat cycle are read directly "
        "from the extracted PREMIXING recipe settings for the selected report."
    )

    uploaded_files = st.file_uploader(
        "Upload Batch Cycle Report PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        help="Select one or more PDF batch reports.",
    )
    if not uploaded_files:
        st.info("Upload one or more batch-report PDFs to begin.")
        st.stop()

    if len(uploaded_files) > MAX_UPLOAD_FILES:
        st.error(
            f"Upload a maximum of {MAX_UPLOAD_FILES} PDF reports per processing run."
        )
        st.stop()

    st.caption(
        f"Selected {len(uploaded_files)} file(s). "
        f"Maximum allowed per processing run: {MAX_UPLOAD_FILES} files."
    )

    if "pdf_processing_status" not in st.session_state:
        st.session_state["pdf_processing_status"] = {}
    if "pdf_processing_errors" not in st.session_state:
        st.session_state["pdf_processing_errors"] = {}

    inventory_rows = []
    file_options = {}
    file_fingerprints = {}
    file_status_keys = {}
    for file_index, uploaded_file in enumerate(uploaded_files, start=1):
        display_label = f"{file_index:02d}. {uploaded_file.name}"
        fingerprint = uploaded_report_fingerprint(uploaded_file)
        status_key = f"{fingerprint}|{extraction_engine}|{APP_SCHEMA_VERSION}"
        file_options[display_label] = uploaded_file
        file_fingerprints[display_label] = fingerprint
        file_status_keys[display_label] = status_key
        current_status = st.session_state["pdf_processing_status"].get(
            status_key, "Ready to process"
        )
        inventory_rows.append({
            "No.": file_index,
            "File Name": uploaded_file.name,
            "File Size (MB)": round(uploaded_file.size / (1024 * 1024), 2),
            "Status": current_status,
        })

    st.markdown("### Uploaded file inventory")
    st.dataframe(
        pd.DataFrame(inventory_rows),
        width="stretch",
        hide_index=True,
    )

    selected_label = st.selectbox(
        "Select one PDF to process",
        options=list(file_options),
        key="selected_pdf_to_process",
    )
    selected_upload = file_options[selected_label]
    selected_fingerprint = file_fingerprints[selected_label]
    selected_status_key = file_status_keys[selected_label]
    selected_status = st.session_state["pdf_processing_status"].get(
        selected_status_key, "Ready to process"
    )

    status_col, action_col, guidance_col = st.columns([1.1, 1.1, 2.2])
    if selected_status == "Processed":
        status_col.success("Status: Processed")
    elif selected_status == "Failed":
        status_col.error("Status: Failed")
    elif selected_status == "Processing":
        status_col.warning("Status: Processing")
    else:
        status_col.info("Status: Ready")

    process_requested = False
    retry_requested = False
    action_hash = hashlib.sha256(selected_status_key.encode()).hexdigest()[:12]
    if selected_status == "Failed":
        retry_requested = action_col.button(
            "Retry Failed PDF",
            type="primary",
            width="stretch",
            key=f"retry_{action_hash}",
        )
    else:
        process_requested = action_col.button(
            "Process Selected Report",
            type="primary",
            width="stretch",
            key=f"process_{action_hash}",
        )

    guidance_col.info(
        "Only the selected PDF is processed. Switching back to an already-processed "
        "PDF restores its cached results automatically."
    )

    selected_error = st.session_state["pdf_processing_errors"].get(selected_status_key)
    if selected_status == "Failed" and selected_error:
        st.error(f"Previous failure: {selected_error}")

    pdf_bytes = selected_upload.getvalue()
    selected_result_key = f"{selected_fingerprint}_{APP_SCHEMA_VERSION}_{extraction_engine}"

    should_process = process_requested or retry_requested
    if should_process:
        st.session_state["pdf_processing_status"][selected_status_key] = "Processing"
        st.session_state["pdf_processing_errors"].pop(selected_status_key, None)
        processing_progress = st.progress(5, text=f"Preparing {selected_upload.name}...")
        processing_progress.progress(15, text=f"Reading PDF with {extraction_engine}...")

        with st.status(f"Processing {selected_upload.name}...", expanded=True) as status:
            try:
                processing_progress.progress(
                    30, text="Parsing process summaries, settings, and datalogs..."
                )
                selected_result = process_uploaded_report(
                    selected_upload.name,
                    pdf_bytes,
                    APP_SCHEMA_VERSION,
                    extraction_engine,
                )
                processing_progress.progress(
                    90, text="Finalizing calculations and report status..."
                )
                st.session_state["pdf_processing_status"][selected_status_key] = "Processed"
                st.session_state["pdf_processing_errors"].pop(selected_status_key, None)
                processing_progress.progress(100, text=f"Completed: {selected_upload.name}")
                status.update(
                    label=f"Completed: {selected_upload.name}",
                    state="complete",
                    expanded=False,
                )
            except Exception as error:
                error_message = f"{type(error).__name__}: {error}"
                st.session_state["pdf_processing_status"][selected_status_key] = "Failed"
                st.session_state["pdf_processing_errors"][selected_status_key] = error_message
                processing_progress.progress(100, text=f"Failed: {selected_upload.name}")
                status.update(
                    label=f"Failed: {selected_upload.name}",
                    state="error",
                    expanded=True,
                )
                st.error(error_message)
                st.info("Use **Retry Failed PDF** to run this file again.")
                gc.collect()
                st.stop()
            finally:
                gc.collect()
    elif selected_status == "Processed":
        with st.spinner(f"Loading processed report {selected_upload.name}..."):
            try:
                selected_result = process_uploaded_report(
                    selected_upload.name,
                    pdf_bytes,
                    APP_SCHEMA_VERSION,
                    extraction_engine,
                )
            except Exception as error:
                error_message = f"{type(error).__name__}: {error}"
                st.session_state["pdf_processing_status"][selected_status_key] = "Failed"
                st.session_state["pdf_processing_errors"][selected_status_key] = error_message
                st.error(error_message)
                st.stop()
    else:
        if selected_status == "Failed":
            st.info("Click **Retry Failed PDF** to process this report again.")
        else:
            st.info("Select a PDF and click **Process Selected Report**.")
        st.stop()

    st.markdown("### Processed report summary")
    batch_number_summary = (
        selected_result["batch"].get("Batch no.") or "Batch number not found"
    )
    st.dataframe(
        pd.DataFrame([{
            "File Name": selected_result["file_name"],
            "Batch No.": batch_number_summary,
            "PDF Pages": selected_result["page_count"],
            "Process Runs": len(selected_result["summaries"]),
            "Datalog Rows": len(selected_result["datalog"]),
            "Rejected Rows": len(selected_result["rejected_rows"]),
            "Volume Step (mL)": selected_result["premixing_recipe_values"]["volume_step_ml"],
            "Pressure Step (bar)": selected_result["premixing_recipe_values"]["pressure_step_bar"],
            "Repeat Cycles": selected_result["premixing_recipe_values"]["repeat_cycles"],
            "Status": "Processed",
        }]),
        width="stretch",
        hide_index=True,
    )

    timing_table = selected_result.get(
        "processing_timings",
        pd.DataFrame(columns=[
            "Processing Stage", "Elapsed Time (s)", "Elapsed Time", "Details"
        ]),
    )
    if not timing_table.empty:
        total_seconds = float(selected_result.get("total_processing_seconds", 0.0))
        timing_col1, timing_col2, timing_col3 = st.columns(3)
        timing_col1.metric(
            "Total processing time",
            f"{total_seconds / 60:.2f} min" if total_seconds >= 60
            else f"{total_seconds:.2f} sec",
        )
        extraction_seconds = timing_table.loc[
            timing_table["Processing Stage"].eq("PDF text extraction"),
            "Elapsed Time (s)",
        ]
        datalog_seconds = timing_table.loc[
            timing_table["Processing Stage"].eq("Datalog extraction"),
            "Elapsed Time (s)",
        ]
        timing_col2.metric(
            "PDF extraction",
            f"{float(extraction_seconds.iloc[0]):.2f} sec"
            if not extraction_seconds.empty else "N/A",
        )
        timing_col3.metric(
            "Datalog extraction",
            f"{float(datalog_seconds.iloc[0]):.2f} sec"
            if not datalog_seconds.empty else "N/A",
        )
        with st.expander("Processing time by stage", expanded=True):
            st.dataframe(timing_table, width="stretch", hide_index=True)
            st.download_button(
                "Download Processing Timings CSV",
                timing_table.to_csv(index=False).encode("utf-8"),
                f"{safe_output_name(selected_result['file_name'])}_processing_timings.csv",
                "text/csv",
                key=f"timing_csv_{action_hash}",
                on_click="ignore",
            )

    recipe_values = selected_result["premixing_recipe_values"]
    st.markdown("### Premixing values used in calculations")
    recipe_col1, recipe_col2, recipe_col3 = st.columns(3)
    recipe_col1.metric("Volume step size", f"{recipe_values['volume_step_ml']:g} mL")
    recipe_col2.metric("Pressure step size", f"{recipe_values['pressure_step_bar']:g} bar")
    recipe_col3.metric("Repeat cycle", f"{recipe_values['repeat_cycles']}")
    st.caption(recipe_values["source"])
    if recipe_values.get("selection_warning"):
        st.warning(recipe_values["selection_warning"])
        with st.expander("Available Premixing recipe profiles"):
            st.dataframe(
                pd.DataFrame(recipe_values.get("available_profiles", [])),
                width="stretch",
                hide_index=True,
            )

    page_count = selected_result["page_count"]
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
    selected_premixing_recipe_values = selected_result["premixing_recipe_values"]
    selected_premixing_step_volume_ml = selected_premixing_recipe_values["volume_step_ml"]

    st.markdown(f"### Selected report: {selected_result['file_name']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("PDF pages", f"{page_count:,}")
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
    active_section = st.radio(
        "Analysis section",
        options=analysis_sections,
        horizontal=True,
        key="active_analysis_section",
        help=(
            "The selected section is preserved when preparing or downloading files, "
            "so the page does not return to Recipe Settings."
        ),
    )

    if active_section == "Recipe Settings":
        st.dataframe(settings, width="stretch", hide_index=True, height=520)
        st.download_button(
            "Download Recipe Settings CSV",
            settings.to_csv(index=False).encode("utf-8"),
            "recipe_settings.csv",
            "text/csv",
        )

    elif active_section == "Datalog Explorer":
        if datalog.empty:
            st.warning("No datalog rows were extracted.")
        else:
            stage = st.selectbox("Stage", [x for x in STAGES if x in set(datalog["Stage"])])
            stage_data = datalog[datalog["Stage"].eq(stage)]
            extruders = sorted(stage_data["Extruder"].dropna().astype(int).unique())
            extruder = st.selectbox("Extruder", extruders) if len(extruders) else None
            view = stage_data[stage_data["Extruder"].eq(extruder)] if extruder is not None else stage_data
            available_runs = sorted(
                pd.to_numeric(view.get("Run Number", pd.Series(dtype="int64")), errors="coerce")
                .dropna().astype(int).unique()
            )
            if len(available_runs) > 1:
                selected_runs = st.multiselect(
                    "Run Number", available_runs, default=available_runs,
                    format_func=lambda v: f"Run {v}",
                )
                view = view[view["Run Number"].isin(selected_runs)]
            steps = sorted(view["Step Name"].dropna().unique())
            selected_steps = st.multiselect("Step Name", steps, default=steps)
            view = view[view["Step Name"].isin(selected_steps)].copy()
            stage_columns = [
                "Stage", "Machine", "Extruder", "Run Number",
                "Date & Time", "Step Name", "Source Page",
            ] + DATALOG_COLUMNS[stage]
            view = (
                view[[c for c in stage_columns if c in view.columns]]
                .sort_values(["Run Number", "Date & Time", "Source Page"], kind="stable")
                .reset_index(drop=True)
            )
            view.insert(0, "Record No.", range(1, len(view) + 1))
            st.dataframe(view, width="stretch", hide_index=True, height=560)
            st.download_button(
                "Download Filtered Datalog CSV",
                view.to_csv(index=False).encode("utf-8"),
                f"{stage.lower()}_extruder_{extruder}.csv",
                "text/csv",
            )

    elif active_section == "Wetting Rise-Time Plot":
        st.markdown("#### Wetting Vacuum Rise-Time Analysis")
        st.caption(
            "Elapsed time starts at the first 'Start Timeout timer' per run. "
            "Rise time is calculated from each 'Vacuum Timers' event to the "
            "following 'Stop vacuum timer' event."
        )
        limit = st.number_input("Rise time limit (Sec)", min_value=0.0, value=600.0, step=10.0)
        if wetting_rise_table.empty:
            st.warning("No Wetting timer-event table was generated.")
        else:
            available = sorted(wetting_rise_table["Extruder"].unique())
            selected = st.multiselect("Extruders", available, default=available)
            table_view = wetting_rise_table[wetting_rise_table["Extruder"].isin(selected)].copy()
            available_wetting_runs = sorted(table_view["Run Number"].dropna().astype(int).unique())
            if len(available_wetting_runs) > 1:
                selected_wetting_runs = st.multiselect(
                    "Wetting runs",
                    available_wetting_runs,
                    default=available_wetting_runs,
                    format_func=lambda v: f"Run {v}",
                    key="wetting_plot_runs",
                )
                table_view = table_view[table_view["Run Number"].isin(selected_wetting_runs)].copy()
            else:
                selected_wetting_runs = available_wetting_runs

            st.dataframe(table_view, width="stretch", hide_index=True, height=430)
            batch_number = batch.get("Batch no.") or "Batch"
            interactive_figure = create_wetting_rise_time_plot(table_view, batch_number, limit)
            apply_graph_style(interactive_figure, graph_font_family, graph_font_size)
            st.plotly_chart(
                interactive_figure,
                width="stretch",
                config={
                    "displaylogo": False,
                    "scrollZoom": True,
                    "modeBarButtonsToAdd": ["drawline", "eraseshape"],
                    "toImageButtonOptions": {
                        "format": "png",
                        "filename": f"{batch_number}_wetting_rise_time",
                        "height": 700,
                        "width": 1200,
                        "scale": 2,
                    },
                },
            )
            st.caption(
                "Move the cursor over any point to view Extruder, run, timestamp, Step Name, "
                "elapsed time, rise time, paired Vacuum Timer timestamp, and source page. "
                "Use the chart toolbar to zoom, pan, reset, or download a PNG."
            )
            x1, x2 = st.columns(2)
            x1.download_button(
                "Download Rise-Time Table CSV",
                table_view.to_csv(index=False).encode("utf-8"),
                f"{batch_number}_wetting_rise_time.csv",
                "text/csv",
            )
            wetting_html_key = (
                f"generated_html_wetting_{APP_SCHEMA_VERSION}_{selected_fingerprint}_"
                f"{style_sig}_{limit:.2f}_{','.join(map(str, selected))}_"
                f"r{','.join(map(str, selected_wetting_runs))}"
            )
            if x2.button("Prepare Interactive Plot HTML", key=f"prepare_{wetting_html_key}"):
                with st.spinner("Preparing interactive Wetting HTML..."):
                    st.session_state[wetting_html_key] = create_editable_interactive_html(
                        interactive_figure
                    )
            if wetting_html_key in st.session_state:
                x2.download_button(
                    "Download Interactive Plot HTML",
                    st.session_state[wetting_html_key],
                    f"{batch_number}_wetting_rise_time_interactive.html",
                    "text/html",
                    key=f"download_{wetting_html_key}",
                    on_click="ignore",
                )

    elif active_section == "Mixing Max-Pressure Plots":
        st.markdown("#### Mixing Maximum Pressure by Extrusion Cycle")
        original_mixing_columns = set(mixing_pressure_table.columns)
        mixing_pressure_table = ensure_mixing_pressure_schema(
            mixing_pressure_table, datalog, summaries
        )
        if (
            original_mixing_columns
            and "Run Number" not in original_mixing_columns
            and not mixing_pressure_table.empty
        ):
            st.info(
                "The Mixing table was automatically upgraded to separate repeated "
                "Extruder runs."
            )
        st.caption(
            "For movement to accumulator right, the maximum left-loadcell pressure is used. "
            "For movement to accumulator left, the maximum right-loadcell pressure is used. "
            "Each extrusion stage is shown in one graph, combining all selected runs. "
            "Run identity remains available in hover details, while each stage displays only two pressure lines. "
            "Cycle 0 is excluded."
        )
        if mixing_pressure_table.empty:
            st.warning("No directional Mixing pressure-cycle data were generated.")
        else:
            mixing_extruders = sorted(mixing_pressure_table["Extruder"].unique().astype(int))
            selected_mixing_extruder = st.selectbox(
                "Mixing extruder", mixing_extruders, key="mixing_plot_extruder"
            )
            run_series = mixing_pressure_table.get(
                "Run Number",
                pd.Series(1, index=mixing_pressure_table.index, dtype="int64"),
            )
            available_runs = sorted(
                pd.to_numeric(
                    run_series[
                        mixing_pressure_table["Extruder"].eq(selected_mixing_extruder)
                    ],
                    errors="coerce",
                ).dropna().astype(int).unique()
            ) or [1]
            selected_mixing_runs = st.multiselect(
                "Mixing runs",
                options=available_runs,
                default=available_runs,
                format_func=lambda value: f"Run {value}",
                key="mixing_plot_runs",
                help=(
                    "Select one or more runs. Data from the same extrusion stage "
                    "are combined into one graph."
                ),
            )
            if not selected_mixing_runs:
                st.warning("Select at least one Mixing run to display the results.")
            else:
                available_orifices = [
                    item for item in ["5 mm", "3.8 mm", "2 mm", "1.5 mm"]
                    if item in set(
                        mixing_pressure_table.loc[
                            mixing_pressure_table["Extruder"].eq(selected_mixing_extruder)
                            & mixing_pressure_table["Run Number"].isin(selected_mixing_runs),
                            "Orifice",
                        ]
                    )
                ]
                selected_orifices = st.multiselect(
                    "Extrusion stages", available_orifices,
                    default=available_orifices,
                    key="mixing_plot_orifices",
                )
                mixing_view = mixing_pressure_table[
                    mixing_pressure_table["Extruder"].eq(selected_mixing_extruder)
                    & mixing_pressure_table["Run Number"].isin(selected_mixing_runs)
                    & mixing_pressure_table["Orifice"].isin(selected_orifices)
                ].copy()
                st.dataframe(
                    mixing_view, width="stretch", hide_index=True, height=360
                )

                batch_number_for_mixing = batch.get("Batch no.") or "Batch"
                combined_stage_figures = {}
                orifice_styles = {
                    "5 mm": {
                        "right_color": "#0057B8", "left_color": "#D62728",
                        "right_symbol": "circle", "left_symbol": "diamond",
                        "right_dash": "solid", "left_dash": "dash",
                    },
                    "3.8 mm": {
                        "right_color": "#2E8B57", "left_color": "#C2185B",
                        "right_symbol": "square", "left_symbol": "triangle-up",
                        "right_dash": "solid", "left_dash": "dot",
                    },
                    "2 mm": {
                        "right_color": "#008B8B", "left_color": "#8B4513",
                        "right_symbol": "cross", "left_symbol": "triangle-down",
                        "right_dash": "dashdot", "left_dash": "longdash",
                    },
                    "1.5 mm": {
                        "right_color": "#7030A0", "left_color": "#FF8C00",
                        "right_symbol": "star", "left_symbol": "hexagon",
                        "right_dash": "longdashdot", "left_dash": "dot",
                    },
                }

                for orifice in selected_orifices:
                    stage_runs = []
                    combined_rows = []
                    cycle_offset = 0

                    for run_number in selected_mixing_runs:
                        run_data = mixing_pressure_table[
                            mixing_pressure_table["Extruder"].eq(selected_mixing_extruder)
                            & mixing_pressure_table["Run Number"].eq(run_number)
                            & mixing_pressure_table["Orifice"].eq(orifice)
                        ].sort_values("Cycle").copy()
                        if run_data.empty:
                            continue

                        stage_runs.append(run_number)
                        run_data["Original Cycle"] = run_data["Cycle"].astype(int)
                        run_data["Combined Cycle"] = (
                            run_data["Original Cycle"] + cycle_offset
                        )
                        combined_rows.append(run_data)
                        cycle_offset += int(run_data["Original Cycle"].max())

                    if not combined_rows:
                        continue

                    stage_data = pd.concat(combined_rows, ignore_index=True).sort_values(
                        ["Combined Cycle", "Run Number", "Original Cycle"],
                        kind="stable",
                    )
                    stage_run_text = ", ".join(
                        f"Run {run_number}" for run_number in stage_runs
                    )
                    style = orifice_styles.get(orifice, orifice_styles["5 mm"])
                    stage_figure = go.Figure()

                    series = [
                        (
                            "Max Pressure Left - Move Right (bar)",
                            f"{orifice} | Loadcell Left Max | movement to accumulator right",
                            style["right_color"], style["right_symbol"],
                            style["right_dash"],
                            ["Run Number", "Original Cycle", "Move Right Start",
                             "Move Right End", "Move Right Source Pages"],
                        ),
                        (
                            "Max Pressure Right - Move Left (bar)",
                            f"{orifice} | Loadcell Right Max | movement to accumulator left",
                            style["left_color"], style["left_symbol"],
                            style["left_dash"],
                            ["Run Number", "Original Cycle", "Move Left Start",
                             "Move Left End", "Move Left Source Pages"],
                        ),
                    ]

                    for column, name, color, symbol, dash, detail_columns in series:
                        values = stage_data.dropna(subset=[column]).copy()
                        if values.empty:
                            continue
                        custom = values[detail_columns].copy()
                        for date_column in detail_columns[2:4]:
                            custom[date_column] = pd.to_datetime(
                                custom[date_column], errors="coerce"
                            ).dt.strftime("%d-%m-%Y %H:%M:%S")
                        stage_figure.add_trace(go.Scatter(
                            x=values["Combined Cycle"],
                            y=values[column],
                            mode="lines+markers",
                            name=name,
                            customdata=custom.to_numpy(),
                            line={"color": color, "width": 3, "dash": dash},
                            marker={"color": color, "size": 9, "symbol": symbol},
                            hovertemplate=(
                                f"<b>{name}</b><br>"
                                "Combined cycle: %{x}<br>"
                                "Run: %{customdata[0]}<br>"
                                "Original cycle: %{customdata[1]}<br>"
                                "Maximum pressure: %{y:.2f} bar<br>"
                                "Movement start: %{customdata[2]}<br>"
                                "Movement end: %{customdata[3]}<br>"
                                "Source page(s): %{customdata[4]}"
                                "<extra></extra>"
                            ),
                        ))

                    max_cycle = int(stage_data["Combined Cycle"].max())
                    max_pressure = stage_data[[
                        "Max Pressure Left - Move Right (bar)",
                        "Max Pressure Right - Move Left (bar)",
                    ]].max().max()
                    y_max = (
                        max(200, float(max_pressure) * 1.12)
                        if pd.notna(max_pressure) else 200
                    )

                    boundary_offset = 0
                    for run_number in stage_runs[:-1]:
                        run_max = int(
                            stage_data.loc[
                                stage_data["Run Number"].eq(run_number),
                                "Original Cycle",
                            ].max()
                        )
                        boundary_offset += run_max
                        stage_figure.add_vline(
                            x=boundary_offset + 0.5,
                            line_width=1,
                            line_dash="dot",
                            line_color="#808080",
                        )

                    stage_figure.update_layout(
                        title={
                            "text": (
                                f"{batch_number_for_mixing}<br>EXTRUDER - "
                                f"{int(selected_mixing_extruder)} | {stage_run_text} | "
                                f"MIXING: Extrusion {orifice} cycles"
                            ),
                            "x": 0.5, "xanchor": "center",
                        },
                        xaxis_title="<b>Combined Cycles Across Selected Runs</b>",
                        yaxis_title="<b>Maximum Pressure (bar)</b>",
                        xaxis={
                            "dtick": 1, "range": [0.5, max_cycle + 0.5],
                            "showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1,
                        },
                        yaxis={
                            "range": [0, y_max],
                            "showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1,
                        },
                        hovermode="closest",
                        legend={
                            "orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.20,
                        },
                        height=700,
                        margin={"l": 70, "r": 30, "t": 110, "b": 140},
                    )
                    apply_graph_style(stage_figure, graph_font_family, graph_font_size)
                    combined_stage_figures[orifice] = stage_figure
                    st.markdown(
                        f"##### Extruder {selected_mixing_extruder} | {orifice} | "
                        f"{stage_run_text}"
                    )
                    st.plotly_chart(
                        stage_figure,
                        width="stretch",
                        config={
                            "displaylogo": False,
                            "scrollZoom": True,
                            "toImageButtonOptions": {
                                "format": "png",
                                "filename": (
                                    f"{batch_number_for_mixing}_extruder_"
                                    f"{selected_mixing_extruder}_runs_"
                                    f"{'_'.join(map(str, stage_runs))}_"
                                    f"{orifice.replace(' ', '_')}_max_pressure"
                                ),
                                "height": 700, "width": 1200, "scale": 2,
                            },
                        },
                        key=(
                            f"mixing_chart_{selected_mixing_extruder}_"
                            f"{'_'.join(map(str, stage_runs))}_{orifice}"
                        ),
                    )

                mixing_html_figure = go.Figure()
                for orifice in selected_orifices:
                    stage_figure = combined_stage_figures.get(orifice)
                    if stage_figure is None:
                        continue
                    for trace in stage_figure.data:
                        mixing_html_figure.add_trace(trace)
                selected_run_text = ", ".join(
                    f"Run {run_number}" for run_number in selected_mixing_runs
                )
                mixing_html_figure.update_layout(
                    title=(
                        f"{batch_number_for_mixing} | Extruder "
                        f"{selected_mixing_extruder} | {selected_run_text} | "
                        "Mixing Max Pressure"
                    ),
                    xaxis_title="<b>Cycles</b>",
                    yaxis_title="<b>Maximum Pressure (bar)</b>",
                    xaxis={"showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1},
                    yaxis={"showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1},
                    hovermode="closest", height=700,
                )
                apply_graph_style(mixing_html_figure, graph_font_family, graph_font_size)
                m1, m2 = st.columns(2)
                selected_runs_tag = "_".join(
                    str(run_number) for run_number in selected_mixing_runs
                )
                m1.download_button(
                    "Download Mixing Max-Pressure Table CSV",
                    mixing_view.to_csv(index=False).encode("utf-8"),
                    f"{batch_number_for_mixing}_extruder_{selected_mixing_extruder}_runs_{selected_runs_tag}_mixing_max_pressure.csv",
                    "text/csv",
                )
                mixing_html_key = (
                    f"generated_html_mixing_{APP_SCHEMA_VERSION}_{selected_fingerprint}_"
                    f"{style_sig}_{selected_mixing_extruder}_runs_{selected_runs_tag}_"
                    f"{'_'.join(selected_orifices)}"
                )
                if m2.button("Prepare Interactive Mixing HTML", key=f"prepare_{mixing_html_key}"):
                    with st.spinner("Preparing interactive Mixing HTML..."):
                        st.session_state[mixing_html_key] = create_editable_interactive_html(
                            mixing_html_figure
                        )
                if mixing_html_key in st.session_state:
                    m2.download_button(
                        "Download Interactive Mixing Plot HTML",
                        st.session_state[mixing_html_key],
                        f"{batch_number_for_mixing}_extruder_{selected_mixing_extruder}_runs_{selected_runs_tag}_{'_'.join(item.replace(' ', '_') for item in selected_orifices)}_mixing_max_pressure.html",
                        "text/html",
                        key=f"download_{mixing_html_key}",
                        on_click="ignore",
                    )

    elif active_section == "Blending Max-Pressure Plots":
        st.markdown("#### Blending Maximum Pressure by Cycle")
        st.caption(
            "Pre-pH Blending contains up to 60 cycles. Post-pH Blending begins when the "
            "cycle counter resets within the run and contains up to 100 cycles. "
            "Movement to accumulator right uses maximum Loadcell Left pressure; movement "
            "to accumulator left uses maximum Loadcell Right pressure."
        )
        if blending_pressure_table.empty:
            st.warning("No directional Blending pressure-cycle data were generated.")
        else:
            blending_extruders = sorted(
                blending_pressure_table["Extruder"].dropna().astype(int).unique()
            )
            selected_blending_extruder = st.selectbox(
                "Blending extruder", blending_extruders,
                key="blending_plot_extruder",
            )
            blending_runs = sorted(
                blending_pressure_table.loc[
                    blending_pressure_table["Extruder"].eq(selected_blending_extruder),
                    "Run Number",
                ].dropna().astype(int).unique()
            ) or [1]
            selected_blending_run = st.selectbox(
                "Blending run",
                blending_runs,
                format_func=lambda value: f"Run {value}",
                key="blending_plot_run",
            )
            available_phases = [
                phase for phase in ["Pre-pH Blending", "Post-pH Blending"]
                if phase in set(
                    blending_pressure_table.loc[
                        blending_pressure_table["Extruder"].eq(selected_blending_extruder)
                        & blending_pressure_table["Run Number"].eq(selected_blending_run),
                        "Blending Phase",
                    ].astype(str)
                )
            ]
            selected_phases = st.multiselect(
                "Blending phases", available_phases,
                default=available_phases,
                key="blending_plot_phases",
            )
            blending_view = blending_pressure_table[
                blending_pressure_table["Extruder"].eq(selected_blending_extruder)
                & blending_pressure_table["Run Number"].eq(selected_blending_run)
                & blending_pressure_table["Blending Phase"].astype(str).isin(selected_phases)
            ].copy()
            st.dataframe(
                blending_view, width="stretch", hide_index=True, height=380
            )

            batch_number_for_blending = batch.get("Batch no.") or "Batch"
            for phase in selected_phases:
                blending_figure = create_blending_pressure_plot(
                    blending_pressure_table,
                    selected_blending_extruder,
                    selected_blending_run,
                    phase,
                    batch_number_for_blending,
                )
                apply_graph_style(blending_figure, graph_font_family, graph_font_size)
                st.plotly_chart(
                    blending_figure,
                    width="stretch",
                    config={
                        "displaylogo": False,
                        "scrollZoom": True,
                        "toImageButtonOptions": {
                            "format": "png",
                            "filename": (
                                f"{batch_number_for_blending}_extruder_"
                                f"{selected_blending_extruder}_run_{selected_blending_run}_"
                                f"{phase.replace(' ', '_')}_max_pressure"
                            ),
                            "height": 620, "width": 1200, "scale": 2,
                        },
                    },
                    key=f"blending_chart_{selected_blending_extruder}_{selected_blending_run}_{phase}",
                )

            combined_blending_figure = go.Figure()
            blending_colors = ["#0057B8", "#D62728", "#2E8B57", "#FF8C00"]
            blending_symbols = ["circle", "diamond", "triangle-up", "square"]
            blending_dashes = ["solid", "dash", "dot", "dashdot"]
            blending_style_index = 0
            for phase in selected_phases:
                source_figure = create_blending_pressure_plot(
                    blending_pressure_table,
                    selected_blending_extruder,
                    selected_blending_run,
                    phase,
                    batch_number_for_blending,
                )
                for trace in source_figure.data:
                    color = blending_colors[blending_style_index % len(blending_colors)]
                    symbol = blending_symbols[blending_style_index % len(blending_symbols)]
                    dash = blending_dashes[blending_style_index % len(blending_dashes)]
                    trace.name = f"{phase} | {trace.name}"
                    trace.line.color = color
                    trace.line.dash = dash
                    trace.line.width = 3
                    trace.marker.color = color
                    trace.marker.symbol = symbol
                    trace.marker.size = 9
                    combined_blending_figure.add_trace(trace)
                    blending_style_index += 1
            combined_blending_figure.update_layout(
                title=(
                    f"{batch_number_for_blending} | Extruder "
                    f"{selected_blending_extruder} | Run {selected_blending_run} | "
                    "Blending Max Pressure"
                ),
                xaxis_title="<b>Cycles</b>",
                yaxis_title="<b>Maximum Pressure (bar)</b>",
                xaxis={"showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1},
                yaxis={"showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1},
                hovermode="closest", height=700,
            )
            apply_graph_style(combined_blending_figure, graph_font_family, graph_font_size)
            b1, b2 = st.columns(2)
            b1.download_button(
                "Download Blending Max-Pressure Table CSV",
                blending_view.to_csv(index=False).encode("utf-8"),
                f"{batch_number_for_blending}_extruder_{selected_blending_extruder}_run_{selected_blending_run}_blending_max_pressure.csv",
                "text/csv",
            )
            blending_html_key = (
                f"generated_html_blending_{APP_SCHEMA_VERSION}_{selected_fingerprint}_"
                f"{style_sig}_{selected_blending_extruder}_r{selected_blending_run}_"
                f"{'_'.join(selected_phases)}"
            )
            if b2.button("Prepare Interactive Blending HTML", key=f"prepare_{blending_html_key}"):
                with st.spinner("Preparing interactive Blending HTML..."):
                    st.session_state[blending_html_key] = create_editable_interactive_html(
                        combined_blending_figure
                    )
            if blending_html_key in st.session_state:
                b2.download_button(
                    "Download Interactive Blending Plot HTML",
                    st.session_state[blending_html_key],
                    f"{batch_number_for_blending}_extruder_{selected_blending_extruder}_run_{selected_blending_run}_blending_max_pressure.html",
                    "text/html",
                    key=f"download_{blending_html_key}",
                    on_click="ignore",
                )

    elif active_section == "Premixing Engineering Analysis":
        pressure_step_val = selected_premixing_recipe_values["pressure_step_bar"]
        st.markdown("#### Premixing Predicted Volume-Step Analysis (Present Logic)")
        st.caption(
            f"Cylinder diameter = {PREMIXING_CYLINDER_DIAMETER_MM:g} mm for all extruders. "
            "Direction is inferred from servo-speed signs within each run. Opposite movement "
            "blocks are paired using same-cycle preference. Select Actual Max Pressure or the "
            f"inferred {pressure_step_val:g}-bar Pressure Step."
        )
        if premix_summary.empty:
            st.warning("No Premixing bidirectional volume-step analysis was generated.")
        else:
            premix_extruders = sorted(premix_summary["Extruder"].unique().astype(int))
            selected_premix_extruder = st.selectbox(
                "Premixing extruder", premix_extruders,
                key="premixing_analysis_extruder",
            )
            premix_runs = sorted(
                premix_summary.loc[
                    premix_summary["Extruder"].eq(selected_premix_extruder),
                    "Run Number",
                ].dropna().astype(int).unique()
            ) or [1]
            selected_premix_run = st.selectbox(
                "Premixing run",
                premix_runs,
                format_func=lambda value: f"Run {value}",
                key="premixing_analysis_run",
            )
            summary_view = premix_summary[
                premix_summary["Extruder"].eq(selected_premix_extruder)
                & premix_summary["Run Number"].eq(selected_premix_run)
            ].copy()
            selected_premix_pressure_mode = st.radio(
                "Pressure to plot",
                options=["Actual Max Pressure", "Pressure Step"],
                horizontal=True,
                key="premixing_pressure_plot_mode",
                help=(
                    "Actual Max Pressure plots left and right loadcell maxima. "
                    f"Pressure Step plots the inferred {pressure_step_val:g}-bar recipe steps."
                ),
            )
            batch_number_for_premix = batch.get("Batch no.") or "Batch"
            premix_figure = create_premixing_volume_step_plot(
                premix_summary,
                selected_premix_extruder,
                selected_premix_run,
                batch_number_for_premix,
                selected_premix_pressure_mode,
                selected_premixing_step_volume_ml,
                pressure_step_val,
                title_suffix="PRE-MIXING",
            )
            apply_graph_style(premix_figure, graph_font_family, graph_font_size)
            st.plotly_chart(
                premix_figure,
                width="stretch",
                config={
                    "displaylogo": False,
                    "scrollZoom": True,
                    "toImageButtonOptions": {
                        "format": "png",
                        "filename": (
                            f"{batch_number_for_premix}_extruder_"
                            f"{selected_premix_extruder}_run_{selected_premix_run}_premixing_volume_step"
                        ),
                        "height": 700, "width": 1200, "scale": 2,
                    },
                },
                key=f"premix_chart_{selected_premix_extruder}_{selected_premix_run}",
            )
            st.dataframe(summary_view, width="stretch", hide_index=True, height=360)

            with st.expander("Directional movement blocks"):
                st.dataframe(
                    premix_blocks[
                        premix_blocks["Extruder"].eq(selected_premix_extruder)
                        & premix_blocks["Run Number"].eq(selected_premix_run)
                    ],
                    width="stretch", hide_index=True, height=420,
                )
            with st.expander("Improved bidirectional pairing"):
                st.dataframe(
                    premix_pairs[
                        premix_pairs["Extruder"].eq(selected_premix_extruder)
                        & premix_pairs["Run Number"].eq(selected_premix_run)
                    ],
                    width="stretch", hide_index=True, height=420,
                )
            with st.expander("Reverse-predicted volume and pressure sequence"):
                st.dataframe(
                    premix_prediction[
                        premix_prediction["Extruder"].eq(selected_premix_extruder)
                        & premix_prediction["Run Number"].eq(selected_premix_run)
                    ],
                    width="stretch", hide_index=True, height=450,
                )

            p1, p2 = st.columns(2)
            p1.download_button(
                "Download Premixing Volume-Step Summary CSV",
                summary_view.to_csv(index=False).encode("utf-8"),
                f"{batch_number_for_premix}_extruder_{selected_premix_extruder}_run_{selected_premix_run}_premixing_summary.csv",
                "text/csv",
            )
            premix_html_key = (
                f"generated_html_premix_{APP_SCHEMA_VERSION}_{selected_fingerprint}_"
                f"{style_sig}_{selected_premix_extruder}_r{selected_premix_run}_"
                f"{selected_premix_pressure_mode}_{selected_premixing_step_volume_ml}"
            )
            if p2.button("Prepare Interactive Premixing HTML", key=f"prepare_{premix_html_key}"):
                with st.spinner("Preparing interactive Premixing HTML..."):
                    st.session_state[premix_html_key] = create_editable_interactive_html(
                        premix_figure
                    )
            if premix_html_key in st.session_state:
                p2.download_button(
                    "Download Interactive Premixing Plot HTML",
                    st.session_state[premix_html_key],
                    f"{batch_number_for_premix}_extruder_{selected_premix_extruder}_run_{selected_premix_run}_premixing_plot.html",
                    "text/html",
                    key=f"download_{premix_html_key}",
                    on_click="ignore",
                )

    elif active_section == "premixing_updated":
        st.markdown("#### premixing_updated (PLC Flowchart State-Machine Logic)")
        st.caption(
            f"Cylinder diameter = {PREMIXING_CYLINDER_DIAMETER_MM:g} mm. "
            "Isolates explicit Step 30 (Premix to accumulator Right, L-to-R) and Step 60 "
            "(Premix to accumulator Left, R-to-L) strokes, excludes start-positioning and "
            "void-reduction rows, drops < 0.5 mL micro-jitter blocks, enforces L-to-R -> R-to-L "
            "pairing, and reconstructs Volume Step and Pressure Step via the exact 3-path PLC "
            "state machine (Repeat | Pressure += dP & Cycle=0 | Position += dV & Cycle=0)."
        )
        if premix_updated_summary.empty:
            st.warning("No updated Premixing volume-step analysis was generated.")
        else:
            upd_extruders = sorted(premix_updated_summary["Extruder"].unique().astype(int))
            selected_upd_extruder = st.selectbox(
                "Premixing extruder (updated)", upd_extruders,
                key="premixing_updated_extruder",
            )
            upd_runs = sorted(
                premix_updated_summary.loc[
                    premix_updated_summary["Extruder"].eq(selected_upd_extruder),
                    "Run Number",
                ].dropna().astype(int).unique()
            ) or [1]
            selected_upd_run = st.selectbox(
                "Premixing run (updated)",
                upd_runs,
                format_func=lambda value: f"Run {value}",
                key="premixing_updated_run",
            )

            run_profiles_map = selected_premixing_recipe_values.get("profiles_by_run", {})
            active_run_profile = run_profiles_map.get(
                (int(selected_upd_extruder), int(selected_upd_run))
            )
            run_vol_step_ml = (
                active_run_profile["volume_step_ml"]
                if active_run_profile
                else selected_premixing_step_volume_ml
            )
            run_press_step_bar = (
                active_run_profile["pressure_step_bar"]
                if active_run_profile
                else selected_premixing_recipe_values["pressure_step_bar"]
            )
            run_repeat_cycles = (
                active_run_profile["repeat_cycles"]
                if active_run_profile
                else selected_premixing_recipe_values["repeat_cycles"]
            )

            u_col1, u_col2, u_col3 = st.columns(3)
            u_col1.metric("Run Volume Step", f"{run_vol_step_ml:g} mL")
            u_col2.metric("Run Pressure Step", f"{run_press_step_bar:g} bar")
            u_col3.metric("Run Repeat Cycles", f"{run_repeat_cycles}")

            upd_summary_view = premix_updated_summary[
                premix_updated_summary["Extruder"].eq(selected_upd_extruder)
                & premix_updated_summary["Run Number"].eq(selected_upd_run)
            ].copy()
            selected_upd_pressure_mode = st.radio(
                "Pressure to plot (updated)",
                options=["Actual Max Pressure", "Pressure Step"],
                horizontal=True,
                key="premixing_updated_pressure_plot_mode",
                help=(
                    "Actual Max Pressure plots left and right loadcell maxima. "
                    "Pressure Step plots the PLC state-machine pressure setpoint."
                ),
            )
            batch_number_for_upd = batch.get("Batch no.") or "Batch"
            upd_figure = create_premixing_volume_step_plot(
                premix_updated_summary,
                selected_upd_extruder,
                selected_upd_run,
                batch_number_for_upd,
                selected_upd_pressure_mode,
                run_vol_step_ml,
                run_press_step_bar,
                title_suffix="PRE-MIXING (UPDATED)",
            )
            apply_graph_style(upd_figure, graph_font_family, graph_font_size)
            st.plotly_chart(
                upd_figure,
                width="stretch",
                config={
                    "displaylogo": False,
                    "scrollZoom": True,
                    "toImageButtonOptions": {
                        "format": "png",
                        "filename": (
                            f"{batch_number_for_upd}_extruder_"
                            f"{selected_upd_extruder}_run_{selected_upd_run}_premixing_updated"
                        ),
                        "height": 700, "width": 1200, "scale": 2,
                    },
                },
                key=f"premix_updated_chart_{selected_upd_extruder}_{selected_upd_run}",
            )
            st.dataframe(upd_summary_view, width="stretch", hide_index=True, height=360)

            with st.expander("Directional movement blocks (updated)"):
                st.dataframe(
                    premix_updated_blocks[
                        premix_updated_blocks["Extruder"].eq(selected_upd_extruder)
                        & premix_updated_blocks["Run Number"].eq(selected_upd_run)
                    ],
                    width="stretch", hide_index=True, height=420,
                )
            with st.expander("Bidirectional L-to-R -> R-to-L pairing (updated)"):
                st.dataframe(
                    premix_updated_pairs[
                        premix_updated_pairs["Extruder"].eq(selected_upd_extruder)
                        & premix_updated_pairs["Run Number"].eq(selected_upd_run)
                    ],
                    width="stretch", hide_index=True, height=420,
                )
            with st.expander("PLC state-machine volume & pressure sequence (updated)"):
                st.dataframe(
                    premix_updated_prediction[
                        premix_updated_prediction["Extruder"].eq(selected_upd_extruder)
                        & premix_updated_prediction["Run Number"].eq(selected_upd_run)
                    ],
                    width="stretch", hide_index=True, height=450,
                )

            u1, u2 = st.columns(2)
            u1.download_button(
                "Download premixing_updated Summary CSV",
                upd_summary_view.to_csv(index=False).encode("utf-8"),
                f"{batch_number_for_upd}_extruder_{selected_upd_extruder}_run_{selected_upd_run}_premixing_updated_summary.csv",
                "text/csv",
                key=f"csv_premix_upd_{selected_fingerprint}_{selected_upd_extruder}_{selected_upd_run}",
            )
            upd_html_key = (
                f"generated_html_premix_upd_{APP_SCHEMA_VERSION}_{selected_fingerprint}_"
                f"{style_sig}_{selected_upd_extruder}_r{selected_upd_run}_"
                f"{selected_upd_pressure_mode}_{run_vol_step_ml}"
            )
            if u2.button("Prepare Interactive premixing_updated HTML", key=f"prepare_{upd_html_key}"):
                with st.spinner("Preparing interactive premixing_updated HTML..."):
                    st.session_state[upd_html_key] = create_editable_interactive_html(
                        upd_figure
                    )
            if upd_html_key in st.session_state:
                u2.download_button(
                    "Download Interactive premixing_updated Plot HTML",
                    st.session_state[upd_html_key],
                    f"{batch_number_for_upd}_extruder_{selected_upd_extruder}_run_{selected_upd_run}_premixing_updated_plot.html",
                    "text/html",
                    key=f"download_{upd_html_key}",
                    on_click="ignore",
                )

    elif active_section == "Diagnostics":
        st.markdown("#### Assigned process page ranges")
        st.dataframe(process_ranges, width="stretch", hide_index=True)
        st.markdown("#### Page-level diagnostics")
        st.dataframe(diagnostics, width="stretch", hide_index=True, height=400)
        st.markdown("#### Rejected rows")
        if rejected_rows.empty:
            st.success("No timestamp rows were rejected.")
        else:
            st.dataframe(rejected_rows, width="stretch", hide_index=True, height=400)

    batch_number = batch.get("Batch no.") or Path(selected_result["file_name"]).stem
    safe_batch_number = safe_output_name(batch_number)

    st.markdown("### Export files")
    export_col1, export_col2 = st.columns(2)

    selected_excel_key = f"generated_excel_{selected_result_key}"
    if export_col1.button(
        "Prepare Selected Batch Excel",
        key=f"prepare_{selected_excel_key}",
        width="stretch",
    ):
        with st.spinner("Preparing selected batch Excel workbook..."):
            st.session_state[selected_excel_key] = result_to_excel(selected_result)
    if selected_excel_key in st.session_state:
        export_col1.download_button(
            "⬇️ Download Selected Batch Excel",
            st.session_state[selected_excel_key],
            f"{safe_batch_number}_complete_process_extraction.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"download_{selected_excel_key}",
            type="primary",
            width="stretch",
        )

    export_col2.info(
        "To process the next PDF, select another file in the inventory and click "
        "**Process Selected Report**. This avoids CPU throttling."
    )


if __name__ == "__main__":
    main()
