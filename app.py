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
APP_SCHEMA_VERSION = "2026.12.15-premixing-appendix-e-kinematic-v55"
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
        .sort_values("Source Page").reset_index(drop=True)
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
        p for p, text in enumerate(pages, start=1) if identify_stage(text, "PROCESS")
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
        stage, machine, extruder = summary["Stage"], summary["Machine"], summary["Extruder"]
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
        pd.concat(extracted_frames, ignore_index=True).drop_duplicates()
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
# SHARED PREMIXING RECIPE & BASE HELPERS
# =============================================================================

def premixing_movement_direction(left_speed, right_speed):
    if pd.isna(left_speed) or pd.isna(right_speed):
        return ""
    ls, rs, tol = float(left_speed), float(right_speed), PREMIXING_SPEED_DIRECTION_TOLERANCE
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
        premix["Parameter"].astype(str).str.replace(r"[^a-zA-Z0-9]+", " ", regex=True).str.strip().str.casefold()
    )
    req_pats = {
        "volume_step_ml": r".*\bvolume\s+step(?:\s+size)?\b.*",
        "pressure_step_bar": r".*\bpressure\s+step(?:\s+size)?\b.*",
        "repeat_cycles": r".*\brepeat\s+cycle(?:s)?\b.*",
    }
    opt_pats = {
        "initial_pressure_bar": r".*\b(?:initial|start)\s*pressure\b.*|.*\bpressure\s*start\b.*",
        "max_pressure_bar": r".*\b(?:max|maximum)\s*pressure\b.*",
    }
    group_cols = [c for c in ("Summary Page", "Run Number", "Extruder", "Machine") if c in premix.columns] or ["Source Page"]

    available_profiles, profiles_by_run = [], {}
    for _, profile_rows in premix.groupby(group_cols, dropna=False, sort=True):
        profile = {}
        for key, pat in {**req_pats, **opt_pats}.items():
            matching = profile_rows[profile_rows["Normalized Parameter"].str.match(pat, na=False)]
            numeric = pd.to_numeric(matching.get("Set Value"), errors="coerce").dropna()
            if not numeric.empty:
                profile[key] = float(numeric.iloc[-1])

        if not set(req_pats).issubset(profile):
            continue
        repeat_val = int(round(profile["repeat_cycles"]))
        if profile["volume_step_ml"] <= 0 or profile["pressure_step_bar"] <= 0 or repeat_val < 1:
            continue

        source_pages = sorted(profile_rows["Source Page"].dropna().astype(int).unique().tolist())
        summary_page = int(profile_rows["Summary Page"].dropna().iloc[0]) if "Summary Page" in profile_rows.columns and not profile_rows["Summary Page"].dropna().empty else source_pages[0]
        run_number = int(profile_rows["Run Number"].dropna().iloc[0]) if "Run Number" in profile_rows.columns and not profile_rows["Run Number"].dropna().empty else 1
        extruder = int(profile_rows["Extruder"].dropna().iloc[0]) if "Extruder" in profile_rows.columns and not profile_rows["Extruder"].dropna().empty else None
        machine = str(profile_rows["Machine"].dropna().iloc[0]) if "Machine" in profile_rows.columns and not profile_rows["Machine"].dropna().empty else ""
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
    distinct = {(p["volume_step_ml"], p["pressure_step_bar"], p["repeat_cycles"]) for p in available_profiles}
    warning = ""
    if len(distinct) > 1:
        text = "; ".join(
            f"Ext {p['extruder']} Run {p['run_number']} (p.{p['source_pages']}): "
            f"vol={p['volume_step_ml']:g} mL, press={p['pressure_step_bar']:g} bar, repeat={p['repeat_cycles']}"
            for p in available_profiles
        )
        warning = (
            "Different Premixing recipe profiles were detected across runs. "
            "The latest profile is used in Premixing Engineering Analysis; "
            "premixing_updated matches each run to its own profile. Profiles: " + text
        )

    return {
        "volume_step_ml": selected["volume_step_ml"],
        "pressure_step_bar": selected["pressure_step_bar"],
        "repeat_cycles": selected["repeat_cycles"],
        "initial_pressure_bar": selected["initial_pressure_bar"],
        "max_pressure_bar": selected["max_pressure_bar"],
        "source": (
            f"Extracted Premixing recipe profile | Run {selected['run_number']} | "
            f"page(s) {selected['source_pages']}" + (f" | {selected['machine']}" if selected.get("machine") else "")
        ),
        "selection_warning": warning,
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
    return np.nan if pd.isna(volume_step_ml) else 2 * float(volume_step_ml) - float(step_volume_ml)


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


def _prepare_premixing_base(premixing_data):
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
    return data


def _assign_directional_block_ids(data, split_on_cycle_change=False):
    all_ids = []
    for _, group in data.groupby(["Extruder", "Run Number"], sort=False):
        block_id, prior_dir, prior_cycle, active = 0, "", None, False
        for d, cyc in zip(group["Direction"], group["Current Cycle"]):
            cyc_val = int(cyc) if pd.notna(cyc) else None
            if d:
                cycle_changed = (
                    split_on_cycle_change
                    and cyc_val is not None
                    and prior_cycle is not None
                    and cyc_val != prior_cycle
                )
                if not active or d != prior_dir or cycle_changed:
                    block_id += 1
                all_ids.append(block_id)
                active, prior_dir, prior_cycle = True, d, cyc_val
            else:
                all_ids.append(pd.NA)
                active, prior_dir, prior_cycle = False, "", None
    data["Directional Block ID"] = pd.array(all_ids, dtype="Int64")
    return data


def _summarize_directional_blocks_core(prepared_data):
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

            duration = (end["Date & Time"] - start["Date & Time"]).total_seconds()
            cycles = group["Current Cycle"].dropna()
            logged_cycle = int(cycles.mode().iloc[0]) if not cycles.empty else pd.NA
            vol_diff = abs(pushed - received) if pd.notna(pushed) and pd.notna(received) else np.nan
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
                "Volume Difference (mL)": vol_diff,
                "Average Actual Speed (mL/min)": pushed / duration * 60 if pd.notna(pushed) and duration > 0 else np.nan,
                "Maximum Push Pressure (bar)": max_push, "Maximum Receiving Pressure (bar)": max_recv,
            })
    return pd.DataFrame(output, columns=columns)


# =============================================================================
# PRESENT PREMIXING PIPELINE ("Premixing Engineering Analysis" TAB)
# =============================================================================

def prepare_premixing_engineering_data(premixing_data):
    if premixing_data.empty:
        return pd.DataFrame()
    data = _prepare_premixing_base(premixing_data)
    data["Direction"] = [
        premixing_movement_direction(l, r)
        for l, r in zip(data["Servo Speed Left (mm/s)"], data["Servo Speed Right (mm/s)"])
    ]
    context = data["Step Name"].fillna("").astype(str).str.casefold().str.contains(r"premix|accumulator|void reduction", regex=True)
    data.loc[~context, "Direction"] = ""
    return _assign_directional_block_ids(data, split_on_cycle_change=False)


def summarize_premixing_directional_blocks(prepared_data):
    return _summarize_directional_blocks_core(prepared_data)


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
# UPDATED PREMIXING PIPELINE (APPENDIX E 028500-SDS-06 + DIFFERENTIAL KINEMATICS)
# =============================================================================

def prepare_premixing_engineering_data_updated(premixing_data):
    """Isolate explicit Step 35 (L-to-R) and Step 65 (R-to-L) strokes per run without dropping low-volume pressure stops."""
    if premixing_data.empty:
        return pd.DataFrame()
    data = _prepare_premixing_base(premixing_data)
    norm_step = data["Step Name"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip().str.casefold()
    excluded = norm_step.str.contains(
        r"move\s+to\s+start|start\s+premix|calculate\s+positions|stop\s+accumulators|"
        r"void\s+reduction|check\s+if|check\s+recipe|set\s+message|operator:|"
        r"premix(?:ing)?\s+done|premix\s+completed|error",
        regex=True,
    )
    explicit_ltr = norm_step.str.contains(r"premix\s+to\s+accumulator\s+right", regex=True) & ~excluded
    explicit_rtl = norm_step.str.contains(r"premix\s+to\s+accumulator\s+left", regex=True) & ~excluded

    directions = np.full(len(data), "", dtype=object)
    if (explicit_ltr | explicit_rtl).any():
        directions[explicit_ltr.to_numpy()] = "L-to-R"
        directions[explicit_rtl.to_numpy()] = "R-to-L"
    else:
        speed_dirs = np.array([
            premixing_movement_direction(l, r)
            for l, r in zip(data["Servo Speed Left (mm/s)"], data["Servo Speed Right (mm/s)"])
        ], dtype=object)
        valid_ctx = norm_step.str.contains(r"premix|accumulator", regex=True) & ~excluded
        directions[valid_ctx.to_numpy()] = speed_dirs[valid_ctx.to_numpy()]

    directions[excluded.to_numpy()] = ""
    data["Direction"] = directions
    # Split on Current Cycle change as well so back-to-back cycles never merge if a fast half-stroke was missed.
    return _assign_directional_block_ids(data, split_on_cycle_change=True)


def summarize_premixing_directional_blocks_updated(prepared_data):
    """Keep ALL explicit Step 35 / Step 65 strokes (even < 0.5 mL pressure-limited attempts)."""
    return _summarize_directional_blocks_core(prepared_data)


def pair_premixing_bidirectional_attempts_updated(directional):
    """Pair Step 35 (L-to-R) with Step 65 (R-to-L) while preserving single-direction sampled attempts.

    Never pairs across different Logged Cycles when another stroke of the same cycle is missing,
    and preserves exact piston start/end coordinates for differential excursion kinematics.
    """
    columns = [
        "Extruder", "Run Number", "Bidirectional Attempt ID", "Pairing Status",
        "Start Date & Time", "End Date & Time",
        "First Direction", "Second Direction", "First Block ID", "Second Block ID",
        "First Start Source Page", "First Start Source Line",
        "Logged Cycle First", "Logged Cycle Second", "Actual Logged Cycle",
        "L-to-R Left Start (mm)", "L-to-R Right Start (mm)",
        "L-to-R Left End (mm)", "L-to-R Right End (mm)",
        "R-to-L Left End (mm)", "R-to-L Right End (mm)",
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
        i, n, attempt_id = 0, len(data), 0

        while i < n:
            first = data.iloc[i]
            first_dir = first["Direction"]
            first_cyc = int(first["Logged Cycle"]) if pd.notna(first["Logged Cycle"]) else None

            paired_second = None
            status = ""
            if first_dir == "L-to-R" and i + 1 < n:
                nxt = data.iloc[i + 1]
                nxt_cyc = int(nxt["Logged Cycle"]) if pd.notna(nxt["Logged Cycle"]) else None
                if nxt["Direction"] == "R-to-L":
                    if first_cyc is None or nxt_cyc is None or first_cyc == nxt_cyc:
                        paired_second = nxt
                        status = "Same logged cycle" if (first_cyc is not None and first_cyc == nxt_cyc) else "Paired L-to-R -> R-to-L"
                        i += 2
                    else:
                        # Different cycle -> Step 65 of first cycle was missed by datalogger.
                        status = "Single L-to-R (R-to-L not sampled)"
                        i += 1
                else:
                    # Two consecutive L-to-R blocks -> Step 65 of first cycle was missed.
                    status = "Single L-to-R (R-to-L not sampled)"
                    i += 1
            elif first_dir == "L-to-R":
                status = "Single L-to-R (end of run)"
                i += 1
            else:
                # Orphan R-to-L (Step 35 missed by datalogger).
                status = "Single R-to-L (L-to-R not sampled)"
                i += 1

            attempt_id += 1
            ltr = first if first_dir == "L-to-R" else None
            rtl = paired_second if paired_second is not None else (first if first_dir == "R-to-L" else None)

            start_dt = min(b["Start Date & Time"] for b in (ltr, rtl) if b is not None)
            end_dt = max(b["End Date & Time"] for b in (ltr, rtl) if b is not None)
            actual_cycle = (
                int(ltr["Logged Cycle"]) if (ltr is not None and pd.notna(ltr["Logged Cycle"]))
                else (int(rtl["Logged Cycle"]) if (rtl is not None and pd.notna(rtl["Logged Cycle"])) else pd.NA)
            )
            ltr_vol = ltr["Pushed Volume (mL)"] if ltr is not None else np.nan
            rtl_vol = rtl["Pushed Volume (mL)"] if rtl is not None else np.nan
            ltr_p = ltr["Maximum Push Pressure (bar)"] if ltr is not None else np.nan
            rtl_p = rtl["Maximum Push Pressure (bar)"] if rtl is not None else np.nan

            output.append({
                "Extruder": int(extruder), "Run Number": int(run_number),
                "Bidirectional Attempt ID": attempt_id, "Pairing Status": status,
                "Start Date & Time": start_dt, "End Date & Time": end_dt,
                "First Direction": first_dir,
                "Second Direction": paired_second["Direction"] if paired_second is not None else "",
                "First Block ID": int(first["Directional Block ID"]),
                "Second Block ID": int(paired_second["Directional Block ID"]) if paired_second is not None else pd.NA,
                "First Start Source Page": int(first["Start Source Page"]),
                "First Start Source Line": int(first["Start Source Line"]),
                "Logged Cycle First": first["Logged Cycle"],
                "Logged Cycle Second": paired_second["Logged Cycle"] if paired_second is not None else pd.NA,
                "Actual Logged Cycle": actual_cycle,
                "L-to-R Left Start (mm)": ltr["Left Start Position (mm)"] if ltr is not None else np.nan,
                "L-to-R Right Start (mm)": ltr["Right Start Position (mm)"] if ltr is not None else np.nan,
                "L-to-R Left End (mm)": ltr["Left End Position (mm)"] if ltr is not None else np.nan,
                "L-to-R Right End (mm)": ltr["Right End Position (mm)"] if ltr is not None else np.nan,
                "R-to-L Left End (mm)": rtl["Left End Position (mm)"] if rtl is not None else np.nan,
                "R-to-L Right End (mm)": rtl["Right End Position (mm)"] if rtl is not None else np.nan,
                "L-to-R Pushed Volume (mL)": ltr_vol, "R-to-L Pushed Volume (mL)": rtl_vol,
                "Representative Achieved Volume (mL)": _nan_safe_min(ltr_vol, rtl_vol),
                "L-to-R Maximum Push Pressure (bar)": ltr_p, "R-to-L Maximum Push Pressure (bar)": rtl_p,
                "Maximum Actual Pressure (bar)": _nan_safe_max(ltr_p, rtl_p),
                "L-to-R Average Speed (mL/min)": ltr["Average Actual Speed (mL/min)"] if ltr is not None else np.nan,
                "R-to-L Average Speed (mL/min)": rtl["Average Actual Speed (mL/min)"] if rtl is not None else np.nan,
            })

    return pd.DataFrame(output, columns=columns)


def attach_premixing_plc_step_flags(paired_attempts, prepared_data):
    """Tag each attempt with Appendix E PLC branch markers by exact (Page, Line) order."""
    flag_cols = ["Step 40 Logged", "Step 70 Logged", "Step 100 Logged", "Step 110 Logged"]
    if paired_attempts.empty:
        return paired_attempts.copy()
    result = paired_attempts.copy()
    for col in flag_cols:
        result[col] = False
    if prepared_data.empty:
        return result

    work = prepared_data.copy()
    work["Normalized Step"] = work["Step Name"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip().str.casefold()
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
                nxt = ordered_idx[pos + 1]
                end_key = int(result.loc[nxt, "First Start Source Page"]) * 100000 + int(result.loc[nxt, "First Start Source Line"])
            else:
                end_key = int(log_keys[-1]) + 1

            window_steps = run_log.iloc[bisect.bisect_left(log_keys, start_key):bisect.bisect_left(log_keys, end_key)]["Normalized Step"]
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
    """Appendix E (028500-SDS-06) state machine + void-reduction-invariant differential kinematics.

    Differential coordinate D = (Pos_L - Pos_R) / 2 cancels symmetric void-reduction compression.
    Relative to Step 10/20 center D_0:
      Right excursion E_R = polarity * (D_R - D_0) * A   (target = +V_n)
      Left  excursion E_L = polarity * (D_0 - D_L) * A   (target = +V_n)
      Full  span      S   = E_R + E_L                    (target = 2*V_n)
    Step 90 is TRUE iff both E_R >= V_n - tol AND E_L >= V_n - tol.
    """
    if paired_attempts.empty:
        return pd.DataFrame()

    profiles_by_run = profiles_by_run or {}
    output = []

    for (extruder, run_number), attempts in paired_attempts.groupby(["Extruder", "Run Number"], sort=True):
        prof = profiles_by_run.get((int(extruder), int(run_number)))
        run_vol_step = float(prof["volume_step_ml"] if prof else step_volume_ml)
        run_press_step = float(prof["pressure_step_bar"] if prof else pressure_step_bar)
        run_repeats = int(prof["repeat_cycles"] if prof else repeat_cycles)
        run_init_press = prof.get("initial_pressure_bar") if prof else initial_pressure_bar
        run_max_press = float((prof.get("max_pressure_bar") if prof else max_pressure_bar) or PREMIXING_MAX_PRESSURE_BAR)
        if run_vol_step <= 0 or run_press_step <= 0 or run_repeats < 1:
            raise ValueError(f"Invalid Premixing recipe parameters for Extruder {extruder} Run {run_number}.")

        ordered = attempts.sort_values(
            ["First Start Source Page", "First Start Source Line", "Bidirectional Attempt ID"], kind="stable"
        ).reset_index(drop=True)

        # Compute void-reduction-invariant differential center D_0 and encoder polarity.
        d_start_series = 0.5 * (
            pd.to_numeric(ordered["L-to-R Left Start (mm)"], errors="coerce")
            - pd.to_numeric(ordered["L-to-R Right Start (mm)"], errors="coerce")
        )
        d_right_series = 0.5 * (
            pd.to_numeric(ordered["L-to-R Left End (mm)"], errors="coerce")
            - pd.to_numeric(ordered["L-to-R Right End (mm)"], errors="coerce")
        )
        d_left_series = 0.5 * (
            pd.to_numeric(ordered["R-to-L Left End (mm)"], errors="coerce")
            - pd.to_numeric(ordered["R-to-L Right End (mm)"], errors="coerce")
        )
        valid_d0 = d_start_series.dropna()
        d0 = float(valid_d0.iloc[0]) if not valid_d0.empty else np.nan
        deltas_ltr = (d_right_series - d_start_series).dropna()
        polarity = 1.0 if (deltas_ltr.empty or float(deltas_ltr.median()) >= 0.0) else -1.0

        valid_cycles = pd.to_numeric(ordered["Actual Logged Cycle"], errors="coerce").dropna().astype(int)
        cycle_base = 0 if (not valid_cycles.empty and int(valid_cycles.min()) == 0) else 1
        repeat_limit = (
            run_repeats if cycle_base == 1
            else (run_repeats if (not valid_cycles.empty and int(valid_cycles.max()) >= run_repeats) else max(0, run_repeats - 1))
        )

        excursion_tol = max(1.5, 0.12 * run_vol_step)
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

            d_r = d_right_series.iloc[idx]
            d_l = d_left_series.iloc[idx]
            excursion_r = polarity * (float(d_r) - d0) * PREMIXING_VOLUME_PER_MM_ML if (pd.notna(d_r) and pd.notna(d0)) else np.nan
            excursion_l = polarity * (d0 - float(d_l)) * PREMIXING_VOLUME_PER_MM_ML if (pd.notna(d_l) and pd.notna(d0)) else np.nan
            span_ml = (
                polarity * (float(d_r) - float(d_l)) * PREMIXING_VOLUME_PER_MM_ML
                if (pd.notna(d_r) and pd.notna(d_l))
                else np.nan
            )

            step40, step70 = bool(row.get("Step 40 Logged", False)), bool(row.get("Step 70 Logged", False))
            step100, step110 = bool(row.get("Step 100 Logged", False)), bool(row.get("Step 110 Logged", False))
            is_single_dir = pd.isna(actual_ltr) or pd.isna(actual_rtl)

            pressure_stepped_up, volume_stepped_up = False, False
            previous_cycle = prev_state["cycle"] if prev_state else None
            decision_source = "Initial (Step 0)"

            if attempt_number == 1:
                rule = f"Step 0: Actual set volume = {volume_step_size:g} mL, Actual set pressure = {current_pressure_step:g} bar, Cycle = {cycle_base}"
            else:
                prev_v, prev_p = prev_state["volume_step_size"], prev_state["pressure_step"]
                prev_er, prev_el, prev_span = prev_state["excursion_r"], prev_state["excursion_l"], prev_state["span_ml"]
                prev_max_p = prev_state["max_pressure"]
                prev_s40, prev_s70 = prev_state["step40"], prev_state["step70"]
                prev_s100, prev_s110 = prev_state["step100"], prev_state["step110"]
                prev_single = prev_state["is_single_dir"]

                cycle_incremented = current_cycle is not None and previous_cycle is not None and current_cycle > previous_cycle
                cycle_reset = current_cycle is not None and previous_cycle is not None and current_cycle == cycle_base and previous_cycle >= cycle_base

                # Priority 1: Explicit Step 110 logged -> Volume += dV
                if prev_s110 and not prev_s100:
                    volume_step_number += 1
                    volume_step_size = round(volume_step_number * run_vol_step, 4)
                    volume_stepped_up = True
                    decision_source = "PLC Step 110"
                    rule = f"Step 110 logged: Volume +{run_vol_step:g} mL -> {volume_step_size:g} mL; pressure unchanged ({current_pressure_step:g} bar)"

                # Priority 2: Explicit Step 100 or Step 40/70 pressure-stop logged
                elif prev_s100 or prev_s40 or prev_s70:
                    stop_tag = "Step 100" if prev_s100 else ("Step 40/70" if (prev_s40 and prev_s70) else ("Step 40" if prev_s40 else "Step 70"))
                    decision_source = f"PLC {stop_tag}"
                    if cycle_incremented:
                        rule = f"{stop_tag} logged (Repeat): Cycle {previous_cycle} -> {current_cycle}; volume and pressure unchanged"
                    elif cycle_reset:
                        current_pressure_step = min(round(current_pressure_step + run_press_step, 4), run_max_press)
                        pressure_stepped_up = True
                        rule = f"{stop_tag} logged (Step 100 ELSE): Cycle {previous_cycle} -> {current_cycle}; Pressure +{run_press_step:g} bar -> {current_pressure_step:g} bar"
                    else:
                        rule = f"{stop_tag} logged: volume and pressure unchanged"

                # Priority 3: Differential excursion kinematics + cycle rules
                else:
                    decision_source = "Kinematic/Cycle State Machine"
                    prev_both_reached = (
                        not prev_single
                        and pd.notna(prev_er) and pd.notna(prev_el)
                        and prev_er >= (prev_v - excursion_tol)
                        and prev_el >= (prev_v - excursion_tol)
                    )
                    prev_span_reached = (
                        not prev_single
                        and pd.notna(prev_span)
                        and prev_span >= (2.0 * prev_v - 2.0 * excursion_tol)
                    )
                    prev_positions_reached = (
                        bool(prev_both_reached or prev_span_reached)
                        if (pd.notna(prev_er) or pd.notna(prev_el) or pd.notna(prev_span))
                        else None
                    )
                    prev_hit_pressure = pd.notna(prev_max_p) and prev_max_p >= (prev_p - press_hit_tol)
                    curr_exceeds_pressure = pd.notna(actual_pressure) and prev_p < run_max_press and actual_pressure > (prev_p + press_overshoot_tol)
                    curr_exceeds_old_vol = (
                        (pd.notna(excursion_r) and excursion_r > (prev_v + excursion_tol))
                        or (pd.notna(excursion_l) and excursion_l > (prev_v + excursion_tol))
                        or (pd.notna(span_ml) and span_ml > (2.0 * prev_v + 2.0 * excursion_tol))
                    )

                    if cycle_incremented:
                        # Step 100 IF CurrentCycle <= RepeatCycle: volume and pressure unchanged.
                        rule = f"Step 100 (Repeat): Cycle {previous_cycle} -> {current_cycle}; volume and pressure unchanged"
                    elif cycle_reset and previous_cycle < repeat_limit:
                        # Step 100 cannot reset Cycle before RepeatCycle -> guaranteed Step 110.
                        volume_step_number += 1
                        volume_step_size = round(volume_step_number * run_vol_step, 4)
                        volume_stepped_up = True
                        rule = f"Step 110 (Volume +{run_vol_step:g} mL -> {volume_step_size:g} mL): Cycle {previous_cycle} -> {current_cycle} before repeat limit ({repeat_limit})"
                    elif cycle_reset and previous_cycle >= repeat_limit:
                        # Ambiguous terminal reset: Step 100 ELSE (Pressure + dP) vs Step 110 (Volume + dV).
                        if curr_exceeds_old_vol and not curr_exceeds_pressure:
                            take_100_else, reason = False, f"next excursion/span exceeded prior V={prev_v:g} mL"
                        elif curr_exceeds_pressure and not curr_exceeds_old_vol:
                            take_100_else, reason = True, f"next pressure {actual_pressure:.1f} bar > prior setpoint {prev_p:g} bar"
                        elif prev_positions_reached is True:
                            take_100_else, reason = False, f"prior excursions reached +/-{prev_v:g} mL (span {prev_span:.1f} mL)"
                        elif prev_positions_reached is False:
                            take_100_else, reason = True, f"prior excursions stopped short of +/-{prev_v:g} mL (E_R={prev_er:.1f}, E_L={prev_el:.1f} mL)"
                        elif not prev_hit_pressure and pd.notna(prev_max_p):
                            take_100_else, reason = False, f"prior pressure ({prev_max_p:.1f} bar) below setpoint ({prev_p:g} bar)"
                        else:
                            take_100_else, reason = True, f"positions not confirmed at repeat limit ({repeat_limit})"

                        if take_100_else:
                            current_pressure_step = min(round(current_pressure_step + run_press_step, 4), run_max_press)
                            pressure_stepped_up = True
                            rule = f"Step 100 ELSE (Pressure +{run_press_step:g} bar -> {current_pressure_step:g} bar): {reason}"
                        else:
                            volume_step_number += 1
                            volume_step_size = round(volume_step_number * run_vol_step, 4)
                            volume_stepped_up = True
                            rule = f"Step 110 (Volume +{run_vol_step:g} mL -> {volume_step_size:g} mL): {reason}"
                    else:
                        if curr_exceeds_pressure and not curr_exceeds_old_vol:
                            current_pressure_step = min(round(current_pressure_step + run_press_step, 4), run_max_press)
                            pressure_stepped_up = True
                            rule = "Step 100 ELSE (Fallback - pressure exceeded prior setpoint)"
                        elif prev_positions_reached is True or curr_exceeds_old_vol:
                            volume_step_number += 1
                            volume_step_size = round(volume_step_number * run_vol_step, 4)
                            volume_stepped_up = True
                            rule = "Step 110 (Fallback - target excursions reached)"
                        else:
                            rule = "Same volume and pressure step (cycle sequence review)"

            curr_both_reached = (
                not is_single_dir
                and pd.notna(excursion_r) and pd.notna(excursion_l)
                and excursion_r >= (volume_step_size - excursion_tol)
                and excursion_l >= (volume_step_size - excursion_tol)
            )
            curr_pos_reached = (
                "No (Step 40/70)" if (step40 or step70)
                else "Yes (Step 110)" if step110
                else "Yes" if curr_both_reached
                else "No" if (pd.notna(excursion_r) or pd.notna(excursion_l))
                else "Unknown"
            )

            output.append({
                **row.to_dict(),
                "Attempt Number": attempt_number, "Previous Logged Cycle": previous_cycle,
                "Detected Cycle Base": cycle_base, "Decision Source": decision_source,
                "Volume step size (mL)": volume_step_size, "Volume Step Number": volume_step_number,
                "Pressure Step (bar)": current_pressure_step,
                "Selected Premixing Step Volume (mL)": run_vol_step,
                "Selected Pressure Step (bar)": run_press_step,
                "Selected Repeat Cycles": run_repeats,
                "Volume Step Rule": rule,
                "Volume Stepped Up": "Yes" if volume_stepped_up else "No",
                "Pressure Stepped Up": "Yes" if pressure_stepped_up else "No",
                "Actual Maximum Pressure (bar)": actual_pressure,
                "Normalized Maximum Pressure (bar)": normalize_premixing_pressure(actual_pressure),
                "Right Excursion E_R (mL)": round(excursion_r, 2) if pd.notna(excursion_r) else np.nan,
                "Left Excursion E_L (mL)": round(excursion_l, 2) if pd.notna(excursion_l) else np.nan,
                "Total Span (E_R + E_L, mL)": round(span_ml, 2) if pd.notna(span_ml) else np.nan,
                "Target Span (2xV, mL)": round(2.0 * volume_step_size, 2),
                "Positions Left + Right Reached": curr_pos_reached,
            })
            prev_state = {
                "cycle": current_cycle, "volume_step_size": volume_step_size,
                "pressure_step": current_pressure_step,
                "excursion_r": excursion_r, "excursion_l": excursion_l, "span_ml": span_ml,
                "max_pressure": actual_pressure, "is_single_dir": is_single_dir,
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
    for (extruder, run_number, volume_step), group in prediction.groupby(["Extruder", "Run Number", "Volume step size (mL)"], sort=True):
        rows.append({
            "Extruder": int(extruder), "Run Number": int(run_number),
            "Volume Step (mL)": float(volume_step), "Attempts": len(group),
            "Max Loadcell Left (bar)": group["L-to-R Maximum Push Pressure (bar)"].max(),
            "Max Loadcell Right (bar)": group["R-to-L Maximum Push Pressure (bar)"].max(),
            "Pressure Step (bar)": group["Pressure Step (bar)"].max(),
            "First Attempt": group["Start Date & Time"].min(),
            "Last Attempt": group["End Date & Time"].max(),
        })
    return pd.DataFrame(rows, columns=columns).sort_values(["Extruder", "Run Number", "Volume Step (mL)"]).reset_index(drop=True)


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
        "Actual Max Pressure (bar)", "Right Excursion E_R (mL)", "Left Excursion E_L (mL)",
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
        used_u, used_p, aligned = set(), set(), []
        for _, _, _, _, u_idx, p_idx in candidates:
            if u_idx in used_u or p_idx in used_p:
                continue
            used_u.add(u_idx)
            used_p.add(p_idx)
            aligned.append((p_df.iloc[p_idx], u_df.iloc[u_idx]))
        aligned.extend((p_df.iloc[i], None) for i in range(len(p_df)) if i not in used_p)
        aligned.extend((None, u_df.iloc[i]) for i in range(len(u_df)) if i not in used_u)

        run_rows = []
        for p_row, u_row in aligned:
            p_vol = p_row["Volume step size (mL)"] if p_row is not None else np.nan
            u_vol = u_row["Volume step size (mL)"] if u_row is not None else np.nan
            p_pr = p_row["Pressure Step (bar)"] if p_row is not None else np.nan
            u_pr = u_row["Pressure Step (bar)"] if u_row is not None else np.nan

            if p_row is None:
                diff_type = "Updated Only"
            elif u_row is None:
                diff_type = "Present Only"
            else:
                v_diff, p_diff = _values_differ(p_vol, u_vol), _values_differ(p_pr, u_pr)
                diff_type = "Volume & Pressure Diff" if (v_diff and p_diff) else "Volume Diff" if v_diff else "Pressure Diff" if p_diff else "Match"

            run_rows.append({
                "Extruder": extruder, "Run Number": run_number,
                "Start Date & Time": u_row["Start Date & Time"] if u_row is not None and pd.notna(u_row["Start Date & Time"]) else (p_row["Start Date & Time"] if p_row is not None else pd.NaT),
                "Difference Type": diff_type,
                "Logged Cycle (Present)": p_row["Actual Logged Cycle"] if p_row is not None else pd.NA,
                "Logged Cycle (Updated)": u_row["Actual Logged Cycle"] if u_row is not None else pd.NA,
                "Attempt # (Present)": int(p_row["Attempt Number"]) if p_row is not None else pd.NA,
                "Attempt # (Updated)": int(u_row["Attempt Number"]) if u_row is not None else pd.NA,
                "Volume Step (Present, mL)": p_vol, "Volume Step (Updated, mL)": u_vol,
                "Volume Diff (mL)": round(float(u_vol) - float(p_vol), 4) if pd.notna(u_vol) and pd.notna(p_vol) else np.nan,
                "Pressure Step (Present, bar)": p_pr, "Pressure Step (Updated, bar)": u_pr,
                "Pressure Diff (bar)": round(float(u_pr) - float(p_pr), 4) if pd.notna(u_pr) and pd.notna(p_pr) else np.nan,
                "Actual Max Pressure (bar)": u_row["Actual Maximum Pressure (bar)"] if u_row is not None else p_row["Actual Maximum Pressure (bar)"],
                "Right Excursion E_R (mL)": u_row.get("Right Excursion E_R (mL)", np.nan) if u_row is not None else np.nan,
                "Left Excursion E_L (mL)": u_row.get("Left Excursion E_L (mL)", np.nan) if u_row is not None else np.nan,
                "Decision Source (Updated)": u_row.get("Decision Source", "") if u_row is not None else "",
                "Rule (Present)": p_row["Volume Step Rule"] if p_row is not None else "",
                "Rule (Updated)": u_row["Volume Step Rule"] if u_row is not None else "",
            })

        rf = pd.DataFrame(run_rows, columns=columns)
        if not rf.empty:
            rows.append(rf.sort_values(["Start Date & Time", "Attempt # (Updated)", "Attempt # (Present)"], kind="stable", na_position="last"))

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

    base = ["Extruder", "Run Number", "Volume Step (mL)", "Attempts", "Pressure Step (bar)", "Max Loadcell Left (bar)", "Max Loadcell Right (bar)"]
    left = present_summary[base].copy() if not pres_empty else pd.DataFrame(columns=base)
    right = updated_summary[base].copy() if not upd_empty else pd.DataFrame(columns=base)
    left["Volume Step (mL)"] = pd.to_numeric(left["Volume Step (mL)"], errors="coerce").round(4)
    right["Volume Step (mL)"] = pd.to_numeric(right["Volume Step (mL)"], errors="coerce").round(4)

    merged = pd.merge(left, right, on=["Extruder", "Run Number", "Volume Step (mL)"], how="outer", suffixes=(" (Present)", " (Updated)")).sort_values(["Extruder", "Run Number", "Volume Step (mL)"]).reset_index(drop=True)

    diff_types = []
    for _, row in merged.iterrows():
        p_att, u_att = row["Attempts (Present)"], row["Attempts (Updated)"]
        p_pr, u_pr = row["Pressure Step (bar) (Present)"], row["Pressure Step (bar) (Updated)"]
        if pd.isna(p_att):
            diff_types.append("Updated Only")
        elif pd.isna(u_att):
            diff_types.append("Present Only")
        else:
            ad, pd_ = _values_differ(p_att, u_att), _values_differ(p_pr, u_pr)
            diff_types.append("Attempts & Pressure Diff" if (ad and pd_) else "Attempts Diff" if ad else "Pressure Diff" if pd_ else "Match")

    return pd.DataFrame({
        "Extruder": merged["Extruder"].astype(int), "Run Number": merged["Run Number"].astype(int),
        "Volume Step (mL)": merged["Volume Step (mL)"], "Difference Type": diff_types,
        "Attempts (Present)": merged["Attempts (Present)"], "Attempts (Updated)": merged["Attempts (Updated)"],
        "Attempts Diff": merged["Attempts (Updated)"] - merged["Attempts (Present)"],
        "Pressure Step (Present, bar)": merged["Pressure Step (bar) (Present)"],
        "Pressure Step (Updated, bar)": merged["Pressure Step (bar) (Updated)"],
        "Pressure Step Diff (bar)": merged["Pressure Step (bar) (Updated)"] - merged["Pressure Step (bar) (Present)"],
        "Max Loadcell Left (Present, bar)": merged["Max Loadcell Left (bar) (Present)"],
        "Max Loadcell Left (Updated, bar)": merged["Max Loadcell Left (bar) (Updated)"],
        "Max Loadcell Right (Present, bar)": merged["Max Loadcell Right (bar) (Present)"],
        "Max Loadcell Right (Updated, bar)": merged["Max Loadcell Right (bar) (Updated)"],
    }, columns=columns)


def style_premixing_comparison(df, primary_cols, secondary_cols, primary_kw, fmt):
    clean = df.reset_index(drop=True).copy()
    for col in fmt:
        if col in clean.columns:
            clean[col] = pd.to_numeric(clean[col], errors="coerce")

    def highlight_row(row):
        dt = str(row.get("Difference Type", "Match"))
        styles = [""] * len(row)
        for i, col in enumerate(row.index):
            if dt in {"Present Only", "Updated Only"}:
                styles[i] = "background-color: #CFE2FF; color: #084298; font-weight: 600;"
            elif dt == "Match" and col == "Difference Type":
                styles[i] = "background-color: #D1E7DD; color: #0F5132; font-weight: 600;"
            elif dt != "Match":
                if primary_kw in dt and col in primary_cols:
                    styles[i] = "background-color: #FFF3CD; color: #664D03; font-weight: 700;"
                elif "Pressure" in dt and col in secondary_cols:
                    styles[i] = "background-color: #F8D7DA; color: #842029; font-weight: 700;"
                elif col == "Difference Type":
                    styles[i] = (
                        "background-color: #F5C2C7; color: #58151C; font-weight: 700;" if (primary_kw in dt and "Pressure" in dt)
                        else "background-color: #FFF3CD; color: #664D03; font-weight: 700;" if primary_kw in dt
                        else "background-color: #F8D7DA; color: #842029; font-weight: 700;"
                    )
        return styles

    return clean.style.apply(highlight_row, axis=1).format(fmt, na_rep="—")


def create_premixing_volume_step_plot(
    summary, extruder, run_number, batch_number,
    pressure_mode="Actual Max Pressure",
    step_volume_ml=PREMIXING_VOLUME_STEP_ML,
    pressure_step_bar=PREMIXING_PRESSURE_STEP_BAR,
    title_suffix="PRE-MIXING",
):
    data = summary[summary["Extruder"].eq(extruder) & summary["Run Number"].eq(run_number)].sort_values("Volume Step (mL)").copy()
    figure = go.Figure()

    date_details = data[["First Attempt", "Last Attempt"]].copy()
    for col in date_details.columns:
        date_details[col] = pd.to_datetime(date_details[col], errors="coerce").dt.strftime("%d-%m-%Y %H:%M:%S")

    figure.add_trace(go.Bar(
        x=data["Volume Step (mL)"], y=data["Attempts"], name="Attempts", yaxis="y2",
        width=float(step_volume_ml) * 0.62,
        marker={"color": "rgba(181, 211, 143, 0.55)", "line": {"color": "rgba(123, 158, 83, 0.85)", "width": 1}},
        customdata=date_details.to_numpy(),
        hovertemplate="<b>Attempts</b><br>Volume step: %{x:.1f} mL<br>Number of attempts: %{y:.0f}<br>First: %{customdata[0]}<br>Last: %{customdata[1]}<extra></extra>",
    ))

    if pressure_mode == "Pressure Step":
        figure.add_trace(go.Scatter(
            x=data["Volume Step (mL)"], y=data["Pressure Step (bar)"], mode="lines+markers",
            name="Pressure Step (bar)", line={"color": "#7030A0", "width": 4, "shape": "hv"},
            marker={"size": 9, "color": "#7030A0", "symbol": "square"},
            hovertemplate="<b>Pressure Step</b><br>Volume step: %{x:.1f} mL<br>Recipe pressure step: %{y:.0f} bar<extra></extra>",
        ))
    else:
        for col, name, color, sym in [
            ("Max Loadcell Left (bar)", "Max Loadcell Left (bar)", "#0057B8", "circle"),
            ("Max Loadcell Right (bar)", "Max Loadcell Right (bar)", "#D62728", "diamond"),
        ]:
            figure.add_trace(go.Scatter(
                x=data["Volume Step (mL)"], y=data[col], mode="lines+markers", name=name,
                line={"color": color, "width": 4, "shape": "hv"}, marker={"size": 9, "color": color, "symbol": sym},
                hovertemplate=f"<b>{name}</b><br>Volume step: %{{x:.1f}} mL<br>Maximum pressure: %{{y:.2f}} bar<extra></extra>",
            ))

    att_max = data["Attempts"].max(skipna=True) if not data.empty else 1
    max_attempts = int(att_max) if pd.notna(att_max) else 1
    vol_max = data["Volume Step (mL)"].max(skipna=True) if not data.empty else 0.0
    x_max = max(float(step_volume_ml) * 12, (float(vol_max) if pd.notna(vol_max) else 0.0) + float(step_volume_ml))
    p_max = (
        (data["Pressure Step (bar)"].max(skipna=True) if pressure_mode == "Pressure Step" else data[["Max Loadcell Left (bar)", "Max Loadcell Right (bar)"]].max().max())
        if not data.empty else 200.0
    )
    y_max = max(200.0, float(p_max) * 1.1) if pd.notna(p_max) else 200.0

    figure.update_layout(
        title={"text": f"{batch_number} | EXTRUDER-{int(extruder)} | RUN {int(run_number)} {title_suffix}", "x": 0.5, "xanchor": "center", "y": 0.97, "yanchor": "top", "font": {"family": "Times New Roman", "size": 12, "color": "#000000"}},
        font={"family": "Times New Roman", "size": 12, "color": "#000000"},
        xaxis={"title": {"text": "<b>VOLUME STEP (mL)</b>", "standoff": 18}, "range": [0, x_max], "dtick": float(step_volume_ml)},
        yaxis={"title": {"text": "<b>PRESSURE (bar)</b>", "standoff": 12}, "range": [0, y_max], "dtick": float(pressure_step_bar) if pressure_mode == "Pressure Step" else 20},
        yaxis2={"title": {"text": "<b>ATTEMPTS</b>", "standoff": 12}, "overlaying": "y", "side": "right", "range": [0, max(4, max_attempts + 1)], "dtick": 1},
        barmode="overlay", hovermode="x unified",
        legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": 1.03, "yanchor": "bottom", "bgcolor": "rgba(255,255,255,0.9)"},
        plot_bgcolor="white", paper_bgcolor="white", height=720, margin={"l": 90, "r": 90, "t": 150, "b": 90},
    )
    return figure


# =============================================================================
# WETTING, MIXING, AND BLENDING CALCULATIONS & PLOTS
# =============================================================================

def build_wetting_rise_time_table(wetting_data):
    columns = ["Extruder", "Run Number", "Date & Time", "Step Name", "Time taken to reach vacuum rise (min)", "Rise time (Sec)", "Vacuum Timer Start", "Source Page"]
    if wetting_data.empty:
        return pd.DataFrame(columns=columns)
    work = wetting_data.copy()
    work["Run Number"] = pd.to_numeric(work.get("Run Number", 1), errors="coerce").fillna(1).astype(int)
    work["Normalized Step"] = work["Step Name"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip().str.casefold()
    work = work[work["Normalized Step"].isin({"start timeout timer", "vacuum timers", "stop vacuum timer", "revacuum"})]
    work = work.sort_values(["Extruder", "Run Number", "Source Page", "Source Line"], kind="stable").drop_duplicates(["Extruder", "Run Number", "Date & Time", "Normalized Step"])

    output = []
    for (extruder, run_number), group in work.groupby(["Extruder", "Run Number"], sort=True):
        starts = group[group["Normalized Step"].eq("start timeout timer")]
        if starts.empty:
            continue
        t0, last_timer = starts.iloc[0]["Date & Time"], None
        for _, row in group.iterrows():
            ts, step = row["Date & Time"], row["Normalized Step"]
            if pd.isna(ts) or ts < t0:
                continue
            rise, paired = pd.NA, pd.NaT
            if step == "vacuum timers":
                last_timer = ts
            elif step == "stop vacuum timer" and last_timer is not None and last_timer <= ts:
                rise, paired = (ts - last_timer).total_seconds(), last_timer
            output.append({
                "Extruder": int(extruder), "Run Number": int(run_number), "Date & Time": ts,
                "Step Name": row["Step Name"], "Time taken to reach vacuum rise (min)": (ts - t0).total_seconds() / 60,
                "Rise time (Sec)": rise, "Vacuum Timer Start": paired, "Source Page": row["Source Page"],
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
    ms = summaries[summaries["Stage"].eq("MIXING")].copy()
    if ms.empty:
        data["Run Number"] = 1
        return data
    ms = ms.sort_values("Source Page")
    if "Run Number" not in ms.columns:
        ms["Run Number"] = ms.groupby("Extruder", dropna=False).cumcount() + 1
    for _, run in ms.iterrows():
        mask = data["Extruder"].eq(run["Extruder"])
        if pd.notna(run.get("Process start")):
            mask &= data["Date & Time"].ge(run["Process start"])
        if pd.notna(run.get("Process end")):
            mask &= data["Date & Time"].le(run["Process end"])
        data.loc[mask, "Run Number"] = int(run["Run Number"])
        data.loc[mask, "Process Start"] = run.get("Process start")
    data["Run Number"] = pd.to_numeric(data["Run Number"], errors="coerce").fillna(1).astype(int)
    return data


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
    work["Run Number"] = pd.to_numeric(work.get("Run Number", 1), errors="coerce").fillna(1).astype(int)
    if "Process Start" not in work.columns:
        work["Process Start"] = pd.NaT

    patterns = {
        "5 mm": r"extrusion\s*:?\s*5\s*mm\s+to\s+accumulator\s+(?:right|left)",
        "3.8 mm": r"extrusion\s*:?\s*3[.,]8\s*mm\s+to\s+accumulator\s+(?:right|left)",
        "2 mm": r"extrusion\s*:?\s*2\s*mm\s+to\s+accumulator\s+(?:right|left)",
        "1.5 mm": r"extrusion\s*:?\s*1[.,]5\s*mm\s+to\s+accumulator\s+(?:right|left)",
    }
    output = []
    for (extruder, run_number), edata in work.groupby(["Extruder", "Run Number"], sort=True, dropna=False):
        pstart = edata["Process Start"].dropna().min()
        for orifice, pat in patterns.items():
            sdata = edata[edata["Normalized Step"].str.contains(pat, regex=True, na=False) & edata["Current Cycle"].gt(0)]
            for cycle, cdata in sdata.groupby("Current Cycle", sort=True):
                rm = cdata[cdata["Normalized Step"].str.endswith("accumulator right")]
                lm = cdata[cdata["Normalized Step"].str.endswith("accumulator left")]
                output.append({
                    "Extruder": int(extruder), "Run Number": int(run_number), "Process Start": pstart,
                    "Orifice": orifice, "Cycle": int(cycle),
                    "Max Pressure Left - Move Right (bar)": rm["Loadcell Left (bar)"].max() if not rm.empty else pd.NA,
                    "Max Pressure Right - Move Left (bar)": lm["Loadcell Right (bar)"].max() if not lm.empty else pd.NA,
                    "Move Right Start": rm["Date & Time"].min() if not rm.empty else pd.NaT,
                    "Move Right End": rm["Date & Time"].max() if not rm.empty else pd.NaT,
                    "Move Left Start": lm["Date & Time"].min() if not lm.empty else pd.NaT,
                    "Move Left End": lm["Date & Time"].max() if not lm.empty else pd.NaT,
                    "Move Right Source Pages": ", ".join(map(str, sorted(rm["Source Page"].dropna().astype(int).unique()))) if not rm.empty else "",
                    "Move Left Source Pages": ", ".join(map(str, sorted(lm["Source Page"].dropna().astype(int).unique()))) if not lm.empty else "",
                })
    result = pd.DataFrame(output, columns=columns)
    if result.empty:
        return result
    pcols = ["Max Pressure Left - Move Right (bar)", "Max Pressure Right - Move Left (bar)"]
    result[pcols] = result[pcols].apply(pd.to_numeric, errors="coerce")
    return result.sort_values(["Extruder", "Run Number", "Orifice", "Cycle"]).reset_index(drop=True)


def ensure_mixing_pressure_schema(table, datalog, summaries):
    required = {"Extruder", "Run Number", "Process Start", "Orifice", "Cycle", "Max Pressure Left - Move Right (bar)", "Max Pressure Right - Move Left (bar)"}
    df = table.copy() if isinstance(table, pd.DataFrame) else pd.DataFrame()
    if not df.empty and required.issubset(df.columns):
        df["Run Number"] = pd.to_numeric(df["Run Number"], errors="coerce").fillna(1).astype(int)
        return df
    mdata = datalog[datalog["Stage"].eq("MIXING")].copy() if isinstance(datalog, pd.DataFrame) and not datalog.empty and "Stage" in datalog.columns else pd.DataFrame()
    return build_mixing_max_pressure_table(assign_mixing_runs_from_summaries(mdata, summaries)) if not mdata.empty else build_mixing_max_pressure_table(mdata)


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
    work["Run Number"] = pd.to_numeric(work.get("Run Number", 1), errors="coerce").fillna(1).astype(int)
    for col in ("Current Cycle", "Loadcell Left (bar)", "Loadcell Right (bar)"):
        work[col] = pd.to_numeric(work[col], errors="coerce")
    work["Normalized Step"] = work["Step Name"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip().str.casefold()
    work = work[work["Normalized Step"].str.match(r"^blending to accumulator (?:right|left)$", na=False) & work["Current Cycle"].gt(0)].sort_values(["Extruder", "Run Number", "Source Page", "Source Line"], kind="stable")

    phase_frames = []
    for _, group in work.groupby(["Extruder", "Run Number"], sort=True):
        group = group.copy()
        phase, prev_c, phases = "Pre-pH Blending", None, []
        for c in group["Current Cycle"]:
            if phase == "Pre-pH Blending" and prev_c is not None and c < prev_c and c <= 5:
                phase = "Post-pH Blending"
            phases.append(phase)
            prev_c = c
        group["Blending Phase"] = phases
        phase_frames.append(group)
    if not phase_frames:
        return pd.DataFrame(columns=columns)
    work = pd.concat(phase_frames, ignore_index=True)

    output = []
    for (extruder, run_number, phase, cycle), cdata in work.groupby(["Extruder", "Run Number", "Blending Phase", "Current Cycle"], sort=True):
        rm = cdata[cdata["Normalized Step"].eq("blending to accumulator right")]
        lm = cdata[cdata["Normalized Step"].eq("blending to accumulator left")]
        output.append({
            "Extruder": int(extruder), "Run Number": int(run_number), "Blending Phase": phase, "Cycle": int(cycle),
            "Max Pressure Left - Move Right (bar)": rm["Loadcell Left (bar)"].max() if not rm.empty else pd.NA,
            "Max Pressure Right - Move Left (bar)": lm["Loadcell Right (bar)"].max() if not lm.empty else pd.NA,
            "Move Right Start": rm["Date & Time"].min() if not rm.empty else pd.NaT,
            "Move Right End": rm["Date & Time"].max() if not rm.empty else pd.NaT,
            "Move Left Start": lm["Date & Time"].min() if not lm.empty else pd.NaT,
            "Move Left End": lm["Date & Time"].max() if not lm.empty else pd.NaT,
            "Move Right Source Pages": ", ".join(map(str, sorted(rm["Source Page"].dropna().astype(int).unique()))) if not rm.empty else "",
            "Move Left Source Pages": ", ".join(map(str, sorted(lm["Source Page"].dropna().astype(int).unique()))) if not lm.empty else "",
        })
    result = pd.DataFrame(output, columns=columns)
    pcols = ["Max Pressure Left - Move Right (bar)", "Max Pressure Right - Move Left (bar)"]
    result[pcols] = result[pcols].apply(pd.to_numeric, errors="coerce")
    result["Blending Phase"] = result["Blending Phase"].astype(pd.CategoricalDtype(["Pre-pH Blending", "Post-pH Blending"], ordered=True))
    return result.sort_values(["Extruder", "Run Number", "Blending Phase", "Cycle"]).reset_index(drop=True)


def create_blending_pressure_plot(table, extruder, run_number, phase, batch_number):
    data = table[table["Extruder"].eq(extruder) & table["Run Number"].eq(run_number) & table["Blending Phase"].astype(str).eq(phase)].sort_values("Cycle").copy()
    fig = go.Figure()
    for col, name, color, sym, dcols in [
        ("Max Pressure Left - Move Right (bar)", "Loadcell Left Max - movement to accumulator right", "#9BBB59", "triangle-up", ["Move Right Start", "Move Right End", "Move Right Source Pages"]),
        ("Max Pressure Right - Move Left (bar)", "Loadcell Right Max - movement to accumulator left", "#4F81BD", "diamond", ["Move Left Start", "Move Left End", "Move Left Source Pages"]),
    ]:
        vals = data.dropna(subset=[col]).copy()
        if vals.empty:
            continue
        custom = vals[dcols].copy()
        for dc in dcols[:2]:
            custom[dc] = pd.to_datetime(custom[dc], errors="coerce").dt.strftime("%d-%m-%Y %H:%M:%S")
        fig.add_trace(go.Scatter(
            x=vals["Cycle"], y=vals[col], mode="lines+markers", name=name, customdata=custom.to_numpy(),
            line={"color": color, "width": 2}, marker={"color": color, "size": 8, "symbol": sym},
            hovertemplate=f"<b>{name}</b><br>Run: {int(run_number)}<br>Phase: {phase}<br>Cycle: %{{x}}<br>Max pressure: %{{y:.2f}} bar<br>Start: %{{customdata[0]}}<br>End: %{{customdata[1]}}<br>Page(s): %{{customdata[2]}}<extra></extra>",
        ))
    exp_c = 60 if phase == "Pre-pH Blending" else 100
    max_c = int(data["Cycle"].max()) if not data.empty else exp_c
    max_p = data[["Max Pressure Left - Move Right (bar)", "Max Pressure Right - Move Left (bar)"]].max().max() if not data.empty else 160
    fig.update_layout(
        title={"text": f"{batch_number}<br>EXTRUDER - {int(extruder)} | RUN {int(run_number)} | {phase}", "x": 0.5, "xanchor": "center"},
        xaxis_title="Cycles", yaxis_title="Maximum Pressure (bar)",
        xaxis={"range": [0, max(exp_c, max_c) + 2]}, yaxis={"range": [0, max(160, float(max_p) * 1.12) if pd.notna(max_p) else 160]},
        hovermode="closest", legend={"orientation": "h", "x": 0.5, "xanchor": "center", "y": -0.20},
        height=620, margin={"l": 70, "r": 30, "t": 100, "b": 120},
    )
    return fig


def create_wetting_rise_time_plot(table, batch_number, limit):
    norm = table["Step Name"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip().str.casefold()
    pdata = table[norm.eq("stop vacuum timer")].dropna(subset=["Time taken to reach vacuum rise (min)", "Rise time (Sec)"]).copy()
    if "Run Number" not in pdata.columns:
        pdata["Run Number"] = 1
    fig = go.Figure()
    styles = {1: ("triangle-up", "#9BBB59"), 2: ("x", "#35A9D6"), 3: ("circle", "#4F81BD")}
    run_syms = ["triangle-up", "x", "circle", "square", "diamond", "star"]
    runs_per_ext = pdata.groupby("Extruder")["Run Number"].nunique().to_dict() if not pdata.empty else {}

    for (ext, rn), vals in pdata.groupby(["Extruder", "Run Number"], sort=True):
        vals = vals.sort_values("Time taken to reach vacuum rise (min)", kind="stable")
        base_sym, color = styles.get(int(ext), ("circle", "#666666"))
        multi = runs_per_ext.get(ext, 1) > 1
        label = f"EXTRUDER - {int(ext):02d} (Run {int(rn)})" if multi else f"EXTRUDER - {int(ext):02d}"
        sym = run_syms[(int(rn) - 1) % len(run_syms)] if multi else base_sym
        custom = vals[["Date & Time", "Step Name", "Vacuum Timer Start", "Source Page", "Run Number"]].copy()
        custom["Date & Time"] = custom["Date & Time"].dt.strftime("%d-%m-%Y %H:%M:%S")
        custom["Vacuum Timer Start"] = custom["Vacuum Timer Start"].dt.strftime("%d-%m-%Y %H:%M:%S")
        fig.add_trace(go.Scatter(
            x=vals["Time taken to reach vacuum rise (min)"], y=vals["Rise time (Sec)"], mode="markers", name=label,
            customdata=custom.to_numpy(), marker={"symbol": sym, "color": color, "size": 9, "line": {"width": 1, "color": color}},
            hovertemplate="<b>%{fullData.name}</b><br>Run: %{customdata[4]}<br>Date & Time: %{customdata[0]}<br>Step: %{customdata[1]}<br>Elapsed: %{x:.3f} min<br>Rise time: %{y:.0f} sec<br>Timer start: %{customdata[2]}<br>Page: %{customdata[3]}<extra></extra>",
        ))
    x_max = max(10.0, float(pdata["Time taken to reach vacuum rise (min)"].max()) * 1.08 if not pdata.empty else 10.0)
    fig.add_hline(y=limit, line_color="#C0504D", line_width=3, annotation_text="RISE TIME LIMIT", annotation_position="top right", annotation_font_color="#C0504D")
    fig.update_layout(
        title={"text": str(batch_number), "x": 0.5, "xanchor": "center"},
        xaxis_title="Time taken to reach vacuum rise (min)", yaxis_title="Rise time (Sec)",
        xaxis={"range": [0, x_max]}, yaxis={"range": [0, max(700.0, limit * 1.15)]},
        hovermode="closest", legend={"x": 0.72, "y": 0.45, "bgcolor": "rgba(255,255,255,0.65)"},
        height=700, margin={"l": 70, "r": 30, "t": 80, "b": 70},
    )
    return fig


# =============================================================================
# GRAPH STYLING, INTERACTIVE HTML EXPORT, AND EXCEL GENERATION
# =============================================================================

def _hex_to_rgba(hex_color, opacity):
    c = str(hex_color).lstrip("#")
    c = c if len(c) == 6 else "FFFFFF"
    return f"rgba({int(c[0:2], 16)},{int(c[2:4], 16)},{int(c[4:6], 16)},{float(opacity):.3f})"


def _legend_layout_from_state(font_family, default_font_size):
    preset = st.session_state.get("legend_box_preset", "Horizontal rectangle")
    pos = st.session_state.get("legend_position_preset", "Bottom center")
    presets = {"Horizontal rectangle": ("h", 520, 35), "Vertical rectangle": ("v", 240, 70), "Compact square": ("v", 260, 45), "Wide rectangle": ("h", 900, 28)}
    if preset in presets:
        orient, width, h_pct = presets[preset]
    else:
        orient = "h" if st.session_state.get("legend_orientation", "Horizontal") == "Horizontal" else "v"
        width, h_pct = int(st.session_state.get("legend_box_width", 520)), int(st.session_state.get("legend_box_height_percent", 35))

    positions = {"Bottom center": (0.5, -0.20, "center", "top"), "Top center": (0.5, 1.02, "center", "bottom"), "Right": (1.02, 0.5, "left", "middle"), "Left": (-0.02, 0.5, "right", "middle")}
    xv, yv, xa, ya = (float(st.session_state.get("legend_custom_x", 0.5)), float(st.session_state.get("legend_custom_y", -0.20)), "center", "top") if pos == "Custom" else positions[pos]

    legend = {
        "visible": bool(st.session_state.get("legend_visible", True)), "orientation": orient,
        "x": xv, "y": yv, "xanchor": xa, "yanchor": ya,
        "bgcolor": _hex_to_rgba(st.session_state.get("legend_background_color", "#FFFFFF"), st.session_state.get("legend_background_opacity", 0.90)),
        "bordercolor": st.session_state.get("legend_border_color", "#000000"),
        "borderwidth": float(st.session_state.get("legend_border_width", 1.0)),
        "font": {"family": font_family, "size": int(st.session_state.get("legend_font_size", default_font_size)), "color": "#000000"},
        "maxheight": max(0.10, min(1.0, h_pct / 100.0)), "itemsizing": "constant", "tracegroupgap": 6,
    }
    if orient == "h":
        legend["entrywidth"], legend["entrywidthmode"] = max(40, width // 3), "pixels"
    return legend


def graph_style_signature(font_family, font_size):
    keys = [
        "legend_box_preset", "legend_position_preset", "legend_orientation", "legend_custom_x",
        "legend_custom_y", "legend_box_width", "legend_box_height_percent", "legend_border_width",
        "legend_font_size", "legend_background_color", "legend_border_color", "legend_background_opacity", "legend_visible",
    ]
    raw = "|".join([str(font_family), str(int(font_size))] + [str(st.session_state.get(k, "")) for k in keys])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]


def apply_graph_style(figure, font_family="Times New Roman", font_size=12):
    size = int(font_size)
    figure.update_layout(
        font={"family": font_family, "size": size, "color": "#000000"},
        title_font={"family": font_family, "size": size, "color": "#000000"},
        paper_bgcolor="white", plot_bgcolor="white",
        showlegend=bool(st.session_state.get("legend_visible", True)),
        legend=_legend_layout_from_state(font_family, size),
    )
    ax = {
        "showgrid": True, "gridcolor": "#C7C7C7", "gridwidth": 1, "showline": True, "mirror": True,
        "linewidth": 1.5, "linecolor": "#000000", "ticks": "outside",
        "tickfont": {"family": font_family, "size": size, "color": "#000000"},
        "title_font": {"family": font_family, "size": size, "color": "#000000"},
    }
    figure.update_xaxes(**ax)
    figure.update_yaxes(**ax)
    return figure


def graph_display_controls():
    with st.sidebar:
        st.markdown("### Application Controls")
        if st.button("Clear processed reports and cache", width="stretch"):
            st.cache_data.clear()
            for k in list(st.session_state):
                if k.startswith(("generated_excel_", "generated_html_")):
                    del st.session_state[k]
            for k in ("pdf_processing_status", "pdf_processing_errors", "upload_fingerprints"):
                st.session_state.pop(k, None)
            gc.collect()
            st.rerun()
        st.caption("Use this before uploading a completely new report set if the app becomes slow.")

        st.markdown("### Graph Controls")
        family = st.selectbox("Graph font", ["Times New Roman", "Arial", "Calibri", "Georgia"], index=0, key="graph_font_family")
        preset = st.selectbox("Graph font size", ["10 pt", "12 pt", "14 pt", "16 pt", "18 pt", "20 pt", "Custom"], index=1, key="graph_font_size_preset")
        size = int(st.number_input("Custom font size", min_value=8, max_value=30, value=12, step=1, key="graph_custom_font_size")) if preset == "Custom" else int(preset.split()[0])

        with st.expander("Legend Box Controls", expanded=False):
            bp = st.selectbox("Legend box preset", ["Horizontal rectangle", "Vertical rectangle", "Compact square", "Wide rectangle", "Custom"], index=0, key="legend_box_preset")
            pp = st.selectbox("Legend position", ["Bottom center", "Top center", "Right", "Left", "Custom"], index=0, key="legend_position_preset")
            st.radio("Legend orientation", ["Horizontal", "Vertical"], horizontal=True, key="legend_orientation", disabled=(bp != "Custom"))
            c1, c2 = st.columns(2)
            c1.number_input("Custom X", min_value=-1.0, max_value=2.0, value=0.5, step=0.05, key="legend_custom_x", disabled=(pp != "Custom"))
            c2.number_input("Custom Y", min_value=-1.0, max_value=2.0, value=-0.20, step=0.05, key="legend_custom_y", disabled=(pp != "Custom"))
            s1, s2 = st.columns(2)
            s1.number_input("Box width (px)", min_value=80, max_value=1200, value=520, step=20, key="legend_box_width", disabled=(bp != "Custom"))
            s2.number_input("Box height (%)", min_value=10, max_value=100, value=35, step=5, key="legend_box_height_percent", disabled=(bp != "Custom"))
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
    hf = go.Figure(figure)
    hf.update_xaxes(rangeslider={"visible": False}, fixedrange=False)
    hf.update_yaxes(fixedrange=False)
    apply_graph_style(hf, hf.layout.font.family or "Times New Roman", hf.layout.font.size or 12)
    cfg = {
        "editable": True, "displaylogo": False, "scrollZoom": True, "responsive": True,
        "edits": {"annotationPosition": True, "annotationText": True, "axisTitleText": True, "legendPosition": True, "legendText": True, "shapePosition": True, "titleText": True},
        "toImageButtonOptions": {"format": "png", "scale": 2},
    }
    html = pio.to_html(hf, include_plotlyjs=True, full_html=True, config=cfg, div_id="editable_plot")
    controls = """
<style>
body{margin:0;background:#fff;font-family:'Times New Roman',serif}
#graph_editor_panel{margin:10px auto;padding:10px 12px;width:calc(100% - 44px);border:1.5px solid #000;background:#f7f7f7;box-sizing:border-box;display:flex;flex-wrap:wrap;gap:8px 12px;align-items:end}
#graph_editor_panel label{font-weight:bold;font-size:12px}
#graph_editor_panel input,#graph_editor_panel select,#graph_editor_panel button{font-family:inherit;font-size:12px;padding:4px 6px}
#editable_plot{margin:10px 20px 20px 20px;border:2px solid #000;box-sizing:border-box}
.ef{display:flex;flex-direction:column;gap:2px}.go{display:flex;align-items:center;gap:5px;padding-bottom:5px}
.lc{border-left:3px solid #555;padding-left:10px;display:flex;flex-wrap:wrap;gap:8px 12px;align-items:end}
</style>
<div id="graph_editor_panel">
<div class="ef"><label>X min</label><input id="x_min" type="number" step="any"></div>
<div class="ef"><label>X max</label><input id="x_max" type="number" step="any"></div>
<div class="ef"><label>Y min</label><input id="y_min" type="number" step="any"></div>
<div class="ef"><label>Y max</label><input id="y_max" type="number" step="any"></div>
<div class="ef"><label>Font</label><select id="font_family"><option>Times New Roman</option><option>Arial</option><option>Calibri</option><option>Georgia</option></select></div>
<div class="ef"><label>Font size</label><input id="font_size" type="number" min="8" max="40" value="12"></div>
<div class="go"><input id="chart_title_bold" type="checkbox"><label for="chart_title_bold">Bold title</label></div>
<div class="go"><input id="axis_titles_bold" type="checkbox"><label for="axis_titles_bold">Bold axis titles</label></div>
<div class="go"><input id="axis_numbers_bold" type="checkbox"><label for="axis_numbers_bold">Bold ticks</label></div>
<div class="go"><input id="x_grid" type="checkbox" checked><label for="x_grid">X grid</label></div>
<div class="go"><input id="y_grid" type="checkbox" checked><label for="y_grid">Y grid</label></div>
<div class="go"><input id="y2_grid" type="checkbox"><label for="y2_grid">Y2 grid</label></div>
<div class="lc">
<div class="ef"><label>Legend shape</label><select id="legend_shape"><option>Horizontal rectangle</option><option>Vertical rectangle</option><option>Compact square</option><option>Wide rectangle</option><option>Custom</option></select></div>
<div class="ef"><label>Orientation</label><select id="legend_orientation"><option value="h">Horizontal</option><option value="v">Vertical</option></select></div>
<div class="ef"><label>Legend X</label><input id="legend_x" type="number" step="0.05" value="0.5"></div>
<div class="ef"><label>Legend Y</label><input id="legend_y" type="number" step="0.05" value="-0.2"></div>
<div class="ef"><label>Width(px)</label><input id="legend_width" type="number" min="80" max="1200" value="520"></div>
<div class="ef"><label>Height(%)</label><input id="legend_height" type="number" min="10" max="100" value="35"></div>
<div class="ef"><label>Legend font</label><input id="legend_font_size" type="number" min="8" max="40" value="12"></div>
<div class="ef"><label>Border w</label><input id="legend_border_width" type="number" min="0" max="10" step="0.5" value="1"></div>
<div class="ef"><label>Bg</label><input id="legend_bg" type="color" value="#ffffff"></div>
<div class="ef"><label>Opacity</label><input id="legend_bg_opacity" type="number" min="0" max="1" step="0.05" value="0.90"></div>
<div class="ef"><label>Border</label><input id="legend_border" type="color" value="#000000"></div>
<div class="go"><input id="legend_show" type="checkbox" checked><label for="legend_show">Show legend</label></div>
<button id="apply_legend_settings">Apply legend</button><button id="reset_legend_settings">Reset legend</button>
</div>
<button id="apply_graph_settings">Apply axes/font</button><button id="auto_scale">Auto scale</button>
</div>
<script>
window.addEventListener('load',function(){
 const plot=document.getElementById('editable_plot'),L=plot.layout||{};
 const xr=L.xaxis&&L.xaxis.range?L.xaxis.range:[],yr=L.yaxis&&L.yaxis.range?L.yaxis.range:[];
 if(xr.length===2){x_min.value=xr[0];x_max.value=xr[1];}if(yr.length===2){y_min.value=yr[0];y_max.value=yr[1];}
 if(L.font&&L.font.family)font_family.value=L.font.family;if(L.font&&L.font.size)font_size.value=L.font.size;
 const isB=f=>!!(f&&(f.weight==='bold'||Number(f.weight)>=700));
 const parseC=(v,fh,fa)=>{if(!v)return{hex:fh,a:fa};const s=String(v).trim();if(/^#[0-9a-f]{6}$/i.test(s))return{hex:s.toLowerCase(),a:1};const m=s.match(/rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)(?:\s*,\s*([0-9.]+))?\s*\)/i);if(m){const h=n=>Math.max(0,Math.min(255,parseInt(n,10))).toString(16).padStart(2,'0');return{hex:'#'+h(m[1])+h(m[2])+h(m[3]),a:m[4]!==undefined?parseFloat(m[4]):1};}return{hex:fh,a:fa};};
 const toRgba=(hex,a)=>{const c=String(hex||'#ffffff').replace('#',''),r=parseInt(c.slice(0,2),16),g=parseInt(c.slice(2,4),16),b=parseInt(c.slice(4,6),16),op=Math.max(0,Math.min(1,Number.isNaN(a)?0.9:a));return 'rgba('+(Number.isNaN(r)?255:r)+','+(Number.isNaN(g)?255:g)+','+(Number.isNaN(b)?255:b)+','+op.toFixed(3)+')';};
 chart_title_bold.checked=isB(L.title&&L.title.font);axis_titles_bold.checked=isB(L.xaxis&&L.xaxis.title&&L.xaxis.title.font);axis_numbers_bold.checked=isB(L.xaxis&&L.xaxis.tickfont);
 x_grid.checked=!(L.xaxis&&L.xaxis.showgrid===false);y_grid.checked=!(L.yaxis&&L.yaxis.showgrid===false);y2_grid.checked=!!(L.yaxis2&&L.yaxis2.showgrid===true);
 if(!L.yaxis2){y2_grid.disabled=true;y2_grid.parentElement.style.opacity='0.5';}
 const lg=L.legend||{};legend_orientation.value=lg.orientation||'h';legend_x.value=(lg.x===undefined?0.5:lg.x);legend_y.value=(lg.y===undefined?-0.2:lg.y);
 legend_font_size.value=(lg.font&&lg.font.size)||12;legend_border_width.value=(lg.borderwidth===undefined?1:lg.borderwidth);legend_show.checked=(L.showlegend!==false);
 legend_height.value=Math.round((lg.maxheight||0.35)*100);legend_width.value=(lg.entrywidth||170)*3;
 const bg=parseC(lg.bgcolor,'#ffffff',0.9);legend_bg.value=bg.hex;legend_bg_opacity.value=bg.a.toFixed(2);legend_border.value=parseC(lg.bordercolor,'#000000',1).hex;
 const P={'Horizontal rectangle':['h',520,35],'Vertical rectangle':['v',240,70],'Compact square':['v',260,45],'Wide rectangle':['h',900,28]};
 legend_shape.onchange=()=>{const p=P[legend_shape.value];if(p){legend_orientation.value=p[0];legend_width.value=p[1];legend_height.value=p[2];}};
 apply_legend_settings.onclick=()=>{const o=legend_orientation.value,w=Math.max(80,parseInt(legend_width.value||'520')),h=Math.max(10,Math.min(100,parseInt(legend_height.value||'35'))),lx=parseFloat(legend_x.value),ly=parseFloat(legend_y.value),u={'showlegend':legend_show.checked,'legend.orientation':o,'legend.x':Number.isNaN(lx)?0.5:lx,'legend.y':Number.isNaN(ly)?-0.2:ly,'legend.xanchor':'center','legend.yanchor':'top','legend.font.size':parseInt(legend_font_size.value||'12'),'legend.bgcolor':toRgba(legend_bg.value,parseFloat(legend_bg_opacity.value)),'legend.bordercolor':legend_border.value,'legend.borderwidth':parseFloat(legend_border_width.value||'0'),'legend.maxheight':h/100,'legend.itemsizing':'constant'};if(o==='h'){u['legend.entrywidth']=Math.max(40,Math.round(w/3));u['legend.entrywidthmode']='pixels';}Plotly.relayout(plot,u);};
 reset_legend_settings.onclick=()=>{legend_shape.value='Horizontal rectangle';legend_orientation.value='h';legend_x.value='0.5';legend_y.value='-0.2';legend_width.value='520';legend_height.value='35';legend_font_size.value='12';legend_border_width.value='1';legend_bg.value='#ffffff';legend_bg_opacity.value='0.90';legend_border.value='#000000';legend_show.checked=true;apply_legend_settings.click();};
 apply_graph_settings.onclick=()=>{const xmin=parseFloat(x_min.value),xmax=parseFloat(x_max.value),ymin=parseFloat(y_min.value),ymax=parseFloat(y_max.value),f=font_family.value,s=parseInt(font_size.value||'12'),tw=chart_title_bold.checked?700:400,atw=axis_titles_bold.checked?700:400,anw=axis_numbers_bold.checked?700:400;const u={'font.family':f,'font.size':s,'title.font.family':f,'title.font.size':s,'title.font.weight':tw,'legend.font.family':f,'xaxis.tickfont.family':f,'xaxis.tickfont.size':s,'xaxis.tickfont.weight':anw,'xaxis.title.font.family':f,'xaxis.title.font.size':s,'xaxis.title.font.weight':atw,'yaxis.tickfont.family':f,'yaxis.tickfont.size':s,'yaxis.tickfont.weight':anw,'yaxis.title.font.family':f,'yaxis.title.font.size':s,'yaxis.title.font.weight':atw,'xaxis.showgrid':x_grid.checked,'yaxis.showgrid':y_grid.checked};if(L.yaxis2){u['yaxis2.showgrid']=y2_grid.checked;u['yaxis2.tickfont.family']=f;u['yaxis2.tickfont.size']=s;u['yaxis2.tickfont.weight']=anw;u['yaxis2.title.font.family']=f;u['yaxis2.title.font.size']=s;u['yaxis2.title.font.weight']=atw;}if(!Number.isNaN(xmin)&&!Number.isNaN(xmax)&&xmin<xmax)u['xaxis.range']=[xmin,xmax];if(!Number.isNaN(ymin)&&!Number.isNaN(ymax)&&ymin<ymax)u['yaxis.range']=[ymin,ymax];Plotly.relayout(plot,u);};
 auto_scale.onclick=()=>{Plotly.relayout(plot,{'xaxis.autorange':true,'yaxis.autorange':true});x_min.value='';x_max.value='';y_min.value='';y_max.value='';};
});
</script>
"""
    return re.sub(r"<body[^>]*>", lambda m: m.group(0) + controls, html, count=1, flags=re.IGNORECASE).encode("utf-8")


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
        data_len = int(sample[col_name].astype(str).str.len().max()) if not sample.empty else 0
        ws.column_dimensions[ws.cell(row=1, column=col_idx).column_letter].width = min(max(len(str(col_name)), data_len) + 2, 40)


def result_to_excel(result):
    output = io.BytesIO()
    datalog = result["datalog"]
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        sheets = [
            ("Batch Details", pd.DataFrame([result["batch"]])),
            ("Process Overview", result["overview"]),
            ("Process Summary", result["summaries"]),
            ("Recipe Settings", result["settings"]),
            ("Process Page Ranges", result["process_ranges"]),
            ("Wetting Rise Time", result["wetting_rise_table"]),
            ("Mixing Max Pressure", result["mixing_pressure_table"]),
            ("Blending Max Pressure", result["blending_pressure_table"]),
            ("Premix Calculated Datalog", result["premix_prepared"]),
            ("Premix Direction Blocks", result["premix_blocks"]),
            ("Premix Bidirectional", result["premix_pairs"]),
            ("Premix Prediction", result["premix_prediction"]),
            ("Premix Volume Summary", result["premix_summary"]),
            ("Premix Upd Calculated Datalog", result["premix_updated_prepared"]),
            ("Premix Upd Direction Blocks", result["premix_updated_blocks"]),
            ("Premix Upd Bidirectional", result["premix_updated_pairs"]),
            ("Premix Upd Prediction", result["premix_updated_prediction"]),
            ("Premix Upd Volume Summary", result["premix_updated_summary"]),
            ("Premix Diff Attempts", result["premix_attempt_comparison"]),
            ("Premix Diff Summary", result["premix_summary_comparison"]),
            ("Datalog Diagnostics", result["diagnostics"]),
            ("Rejected Rows", result["rejected_rows"]),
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

    def record(name, t0, details=""):
        dt = time.perf_counter() - t0
        stage_timings.append({
            "Processing Stage": name, "Elapsed Time (s)": round(dt, 3),
            "Elapsed Time": f"{dt / 60:.2f} min" if dt >= 60 else f"{dt:.2f} sec",
            "Details": details,
        })

    t0 = time.perf_counter()
    pages = extract_pages(pdf_bytes, extraction_engine)
    page_count = len(pages)
    record("PDF text extraction", t0, f"{page_count:,} pages | {extraction_engine}")

    t0 = time.perf_counter()
    batch = parse_batch_details(pages)
    overview = parse_process_overview(pages)
    summaries = parse_process_summaries(pages)
    settings = parse_recipe_settings(pages, summaries)
    recipe = get_premixing_recipe_values(settings)
    record("Report headers and recipe settings", t0, f"{len(summaries):,} runs | {len(settings):,} settings")

    t0 = time.perf_counter()
    datalog, diagnostics, rejected_rows, process_ranges = parse_datalogs(pages, summaries)
    del pages
    record("Datalog extraction", t0, f"{len(datalog):,} rows | {len(rejected_rows):,} rejected")

    t0 = time.perf_counter()
    wdata = datalog[datalog["Stage"].eq("WETTING")].copy() if not datalog.empty else pd.DataFrame()
    wetting_rise_table = build_wetting_rise_time_table(wdata)
    record("Wetting calculations", t0, f"{len(wdata):,} rows | {len(wetting_rise_table):,} results")

    t0 = time.perf_counter()
    mdata = datalog[datalog["Stage"].eq("MIXING")].copy() if not datalog.empty else pd.DataFrame()
    mixing_pressure_table = build_mixing_max_pressure_table(assign_mixing_runs_from_summaries(mdata, summaries))
    record("Mixing calculations", t0, f"{len(mdata):,} rows | {len(mixing_pressure_table):,} cycles")

    t0 = time.perf_counter()
    bdata = datalog[datalog["Stage"].eq("BLENDING")].copy() if not datalog.empty else pd.DataFrame()
    blending_pressure_table = build_blending_max_pressure_table(bdata)
    record("Blending calculations", t0, f"{len(bdata):,} rows | {len(blending_pressure_table):,} cycles")

    pdata = datalog[datalog["Stage"].eq("PREMIXING")].copy() if not datalog.empty else pd.DataFrame()

    # 1) Present Premixing pipeline
    t0 = time.perf_counter()
    premix_prepared = prepare_premixing_engineering_data(pdata)
    premix_blocks = summarize_premixing_directional_blocks(premix_prepared)
    premix_pairs = pair_premixing_bidirectional_attempts(premix_blocks)
    premix_prediction = reverse_predict_premixing_volume_step(
        premix_pairs, recipe["volume_step_ml"], recipe["pressure_step_bar"], recipe["repeat_cycles"]
    )
    if not premix_pairs.empty and not premix_prediction.empty:
        vmap = premix_prediction[["Extruder", "Run Number", "Bidirectional Attempt ID", "Volume step size (mL)", "Volume Step Rule"]].drop_duplicates(["Extruder", "Run Number", "Bidirectional Attempt ID"])
        premix_pairs = premix_pairs.merge(vmap, on=["Extruder", "Run Number", "Bidirectional Attempt ID"], how="left")
    premix_summary = build_premixing_volume_step_summary(premix_prediction)
    record("Premixing calculations (present)", t0, f"{len(pdata):,} rows | {len(premix_prediction):,} attempts")

    # 2) Updated Appendix E + differential kinematics pipeline + side-by-side diffs
    t0 = time.perf_counter()
    premix_upd_prepared = prepare_premixing_engineering_data_updated(pdata)
    premix_upd_blocks = summarize_premixing_directional_blocks_updated(premix_upd_prepared)
    premix_upd_pairs = attach_premixing_plc_step_flags(
        pair_premixing_bidirectional_attempts_updated(premix_upd_blocks), premix_upd_prepared
    )
    premix_upd_prediction = reverse_predict_premixing_volume_step_updated(
        premix_upd_pairs, recipe["volume_step_ml"], recipe["pressure_step_bar"], recipe["repeat_cycles"],
        profiles_by_run=recipe.get("profiles_by_run"),
        initial_pressure_bar=recipe.get("initial_pressure_bar"),
        max_pressure_bar=recipe.get("max_pressure_bar"),
    )
    if not premix_upd_pairs.empty and not premix_upd_prediction.empty:
        umap = premix_upd_prediction[["Extruder", "Run Number", "Bidirectional Attempt ID", "Volume step size (mL)", "Pressure Step (bar)", "Volume Step Rule"]].drop_duplicates(["Extruder", "Run Number", "Bidirectional Attempt ID"])
        premix_upd_pairs = premix_upd_pairs.merge(umap, on=["Extruder", "Run Number", "Bidirectional Attempt ID"], how="left")
    premix_upd_summary = build_premixing_volume_step_summary(premix_upd_prediction)
    premix_attempt_comparison = build_premixing_attempt_comparison(premix_prediction, premix_upd_prediction)
    premix_summary_comparison = build_premixing_summary_comparison(premix_summary, premix_upd_summary)
    record("Premixing calculations (updated + diff)", t0, f"{len(premix_upd_prediction):,} attempts | {len(premix_attempt_comparison):,} compared")

    total = time.perf_counter() - overall_start
    stage_timings.append({
        "Processing Stage": "TOTAL PROCESSING TIME", "Elapsed Time (s)": round(total, 3),
        "Elapsed Time": f"{total / 60:.2f} min" if total >= 60 else f"{total:.2f} sec",
        "Details": f"{page_count:,} PDF pages processed",
    })
    return {
        "file_name": file_name, "page_count": page_count, "batch": batch, "overview": overview,
        "summaries": summaries, "settings": settings, "datalog": datalog, "diagnostics": diagnostics,
        "rejected_rows": rejected_rows, "process_ranges": process_ranges,
        "wetting_rise_table": wetting_rise_table, "mixing_pressure_table": mixing_pressure_table,
        "blending_pressure_table": blending_pressure_table,
        "premix_prepared": premix_prepared, "premix_blocks": premix_blocks, "premix_pairs": premix_pairs,
        "premix_prediction": premix_prediction, "premix_summary": premix_summary,
        "premix_updated_prepared": premix_upd_prepared, "premix_updated_blocks": premix_upd_blocks,
        "premix_updated_pairs": premix_upd_pairs, "premix_updated_prediction": premix_upd_prediction,
        "premix_updated_summary": premix_upd_summary,
        "premix_attempt_comparison": premix_attempt_comparison,
        "premix_summary_comparison": premix_summary_comparison,
        "premixing_recipe_values": recipe, "premixing_step_volume_ml": float(recipe["volume_step_ml"]),
        "processing_timings": pd.DataFrame(stage_timings), "total_processing_seconds": round(total, 3),
    }


def safe_output_name(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._") or "batch"


def uploaded_report_fingerprint(uploaded_file):
    cache = st.session_state.setdefault("upload_fingerprints", {})
    key = getattr(uploaded_file, "file_id", None) or (uploaded_file.name, uploaded_file.size)
    if key not in cache:
        digest = hashlib.sha256(uploaded_file.getvalue()).hexdigest()[:16]
        cache[key] = f"{safe_output_name(Path(uploaded_file.name).stem)}_{digest}"
    return cache[key]


def main():
    if st.session_state.get("active_app_schema_version") != APP_SCHEMA_VERSION:
        st.cache_data.clear()
        st.session_state["active_app_schema_version"] = APP_SCHEMA_VERSION
        for k in ("pdf_processing_status", "pdf_processing_errors", "upload_fingerprints"):
            st.session_state.pop(k, None)

    st.title("🧪 Complete Batch Process Report Extractor")
    st.caption("Upload and analyze batch-cycle PDF reports independently without cross-file failures.")
    graph_font_family, graph_font_size = graph_display_controls()
    style_sig = graph_style_signature(graph_font_family, graph_font_size)

    extraction_engine = st.selectbox(
        "PDF extraction engine",
        ["Fastest - Poppler pdftotext", "Ultra Fast - PyMuPDF text", "Layout - PyMuPDF words", "Compatibility - pypdf"],
        index=0,
    )
    if extraction_engine == "Compatibility - pypdf":
        st.warning("Compatibility - pypdf is slow for large reports. Prefer Poppler or PyMuPDF.")

    uploaded_files = st.file_uploader("Upload Batch Cycle Report PDFs", type=["pdf"], accept_multiple_files=True)
    if not uploaded_files:
        st.info("Upload one or more batch-report PDFs to begin.")
        st.stop()
    if len(uploaded_files) > MAX_UPLOAD_FILES:
        st.error(f"Upload a maximum of {MAX_UPLOAD_FILES} PDF reports per run.")
        st.stop()

    st.session_state.setdefault("pdf_processing_status", {})
    st.session_state.setdefault("pdf_processing_errors", {})

    inv_rows, file_opts, file_fps, file_skeys = [], {}, {}, {}
    for idx, uf in enumerate(uploaded_files, start=1):
        label = f"{idx:02d}. {uf.name}"
        fp = uploaded_report_fingerprint(uf)
        skey = f"{fp}|{extraction_engine}|{APP_SCHEMA_VERSION}"
        file_opts[label], file_fps[label], file_skeys[label] = uf, fp, skey
        inv_rows.append({
            "No.": idx, "File Name": uf.name, "File Size (MB)": round(uf.size / (1024 * 1024), 2),
            "Status": st.session_state["pdf_processing_status"].get(skey, "Ready to process"),
        })

    st.markdown("### Uploaded file inventory")
    st.dataframe(pd.DataFrame(inv_rows), width="stretch", hide_index=True)

    selected_label = st.selectbox("Select one PDF to process", list(file_opts), key="selected_pdf_to_process")
    selected_upload = file_opts[selected_label]
    selected_fp = file_fps[selected_label]
    selected_skey = file_skeys[selected_label]
    selected_status = st.session_state["pdf_processing_status"].get(selected_skey, "Ready to process")

    scol, acol, gcol = st.columns([1.1, 1.1, 2.2])
    {"Processed": scol.success, "Failed": scol.error, "Processing": scol.warning}.get(selected_status, scol.info)(f"Status: {selected_status}")

    ahash = hashlib.sha256(selected_skey.encode()).hexdigest()[:12]
    retry_req = acol.button("Retry Failed PDF", type="primary", width="stretch", key=f"retry_{ahash}") if selected_status == "Failed" else False
    proc_req = acol.button("Process Selected Report", type="primary", width="stretch", key=f"process_{ahash}") if selected_status != "Failed" else False
    gcol.info("Only the selected PDF is processed. Switching back to a processed PDF restores cached results automatically.")

    prev_err = st.session_state["pdf_processing_errors"].get(selected_skey)
    if selected_status == "Failed" and prev_err:
        st.error(f"Previous failure: {prev_err}")

    pdf_bytes = selected_upload.getvalue()
    result_key = f"{selected_fp}_{APP_SCHEMA_VERSION}_{extraction_engine}"

    if proc_req or retry_req:
        st.session_state["pdf_processing_status"][selected_skey] = "Processing"
        st.session_state["pdf_processing_errors"].pop(selected_skey, None)
        prog = st.progress(10, text=f"Reading {selected_upload.name} with {extraction_engine}...")
        with st.status(f"Processing {selected_upload.name}...", expanded=True) as status:
            try:
                selected_result = process_uploaded_report(selected_upload.name, pdf_bytes, APP_SCHEMA_VERSION, extraction_engine)
                st.session_state["pdf_processing_status"][selected_skey] = "Processed"
                prog.progress(100, text=f"Completed: {selected_upload.name}")
                status.update(label=f"Completed: {selected_upload.name}", state="complete", expanded=False)
            except Exception as err:
                msg = f"{type(err).__name__}: {err}"
                st.session_state["pdf_processing_status"][selected_skey] = "Failed"
                st.session_state["pdf_processing_errors"][selected_skey] = msg
                prog.progress(100, text=f"Failed: {selected_upload.name}")
                status.update(label=f"Failed: {selected_upload.name}", state="error", expanded=True)
                st.error(msg)
                gc.collect()
                st.stop()
            finally:
                gc.collect()
    elif selected_status == "Processed":
        with st.spinner(f"Loading processed report {selected_upload.name}..."):
            try:
                selected_result = process_uploaded_report(selected_upload.name, pdf_bytes, APP_SCHEMA_VERSION, extraction_engine)
            except Exception as err:
                msg = f"{type(err).__name__}: {err}"
                st.session_state["pdf_processing_status"][selected_skey] = "Failed"
                st.session_state["pdf_processing_errors"][selected_skey] = msg
                st.error(msg)
                st.stop()
    else:
        st.info("Click **Retry Failed PDF** to retry." if selected_status == "Failed" else "Select a PDF and click **Process Selected Report**.")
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
    premix_upd_blocks = selected_result["premix_updated_blocks"]
    premix_upd_pairs = selected_result["premix_updated_pairs"]
    premix_upd_prediction = selected_result["premix_updated_prediction"]
    premix_upd_summary = selected_result["premix_updated_summary"]
    att_comp = selected_result["premix_attempt_comparison"]
    sum_comp = selected_result["premix_summary_comparison"]
    recipe = selected_result["premixing_recipe_values"]
    bn = batch.get("Batch no.") or "Batch"

    st.markdown("### Processed report summary")
    st.dataframe(pd.DataFrame([{
        "File Name": selected_result["file_name"], "Batch No.": bn,
        "PDF Pages": selected_result["page_count"], "Process Runs": len(summaries),
        "Datalog Rows": len(datalog), "Rejected Rows": len(rejected_rows),
        "Volume Step (mL)": recipe["volume_step_ml"], "Pressure Step (bar)": recipe["pressure_step_bar"],
        "Repeat Cycles": recipe["repeat_cycles"], "Status": "Processed",
    }]), width="stretch", hide_index=True)

    timing_table = selected_result.get("processing_timings", pd.DataFrame())
    if not timing_table.empty:
        tot_s = float(selected_result.get("total_processing_seconds", 0.0))
        t1, t2, t3 = st.columns(3)
        t1.metric("Total processing time", f"{tot_s / 60:.2f} min" if tot_s >= 60 else f"{tot_s:.2f} sec")
        es = timing_table.loc[timing_table["Processing Stage"].eq("PDF text extraction"), "Elapsed Time (s)"]
        ds = timing_table.loc[timing_table["Processing Stage"].eq("Datalog extraction"), "Elapsed Time (s)"]
        t2.metric("PDF extraction", f"{float(es.iloc[0]):.2f} sec" if not es.empty else "N/A")
        t3.metric("Datalog extraction", f"{float(ds.iloc[0]):.2f} sec" if not ds.empty else "N/A")
        with st.expander("Processing time by stage", expanded=False):
            st.dataframe(timing_table, width="stretch", hide_index=True)

    st.markdown("### Premixing values used in calculations")
    rc1, rc2, rc3 = st.columns(3)
    rc1.metric("Volume step size", f"{recipe['volume_step_ml']:g} mL")
    rc2.metric("Pressure step size", f"{recipe['pressure_step_bar']:g} bar")
    rc3.metric("Repeat cycle", f"{recipe['repeat_cycles']}")
    st.caption(recipe["source"])
    if recipe.get("selection_warning"):
        st.warning(recipe["selection_warning"])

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

    sections = [
        "Recipe Settings", "Datalog Explorer", "Wetting Rise-Time Plot",
        "Mixing Max-Pressure Plots", "Blending Max-Pressure Plots",
        "Premixing Engineering Analysis", "premixing_updated", "Diagnostics",
    ]
    active = st.radio("Analysis section", options=sections, horizontal=True, key="active_analysis_section")

    if active == "Recipe Settings":
        st.dataframe(settings, width="stretch", hide_index=True, height=520)
        st.download_button("Download Recipe Settings CSV", settings.to_csv(index=False).encode("utf-8"), "recipe_settings.csv", "text/csv")

    elif active == "Datalog Explorer":
        if datalog.empty:
            st.warning("No datalog rows were extracted.")
        else:
            stage = st.selectbox("Stage", [x for x in STAGES if x in set(datalog["Stage"])])
            sdata = datalog[datalog["Stage"].eq(stage)]
            exts = sorted(sdata["Extruder"].dropna().astype(int).unique())
            ext = st.selectbox("Extruder", exts) if exts else None
            view = sdata[sdata["Extruder"].eq(ext)] if ext is not None else sdata
            runs = sorted(pd.to_numeric(view.get("Run Number", pd.Series(dtype="int64")), errors="coerce").dropna().astype(int).unique())
            if len(runs) > 1:
                sel_r = st.multiselect("Run Number", runs, default=runs, format_func=lambda v: f"Run {v}")
                view = view[view["Run Number"].isin(sel_r)]
            steps = sorted(view["Step Name"].dropna().unique())
            sel_s = st.multiselect("Step Name", steps, default=steps)
            view = view[view["Step Name"].isin(sel_s)].copy()
            cols = ["Stage", "Machine", "Extruder", "Run Number", "Date & Time", "Step Name", "Source Page"] + DATALOG_COLUMNS[stage]
            view = view[[c for c in cols if c in view.columns]].sort_values(["Run Number", "Date & Time", "Source Page"], kind="stable").reset_index(drop=True)
            view.insert(0, "Record No.", range(1, len(view) + 1))
            st.dataframe(view, width="stretch", hide_index=True, height=560)
            st.download_button("Download Filtered Datalog CSV", view.to_csv(index=False).encode("utf-8"), f"{stage.lower()}_extruder_{ext}.csv", "text/csv")

    elif active == "Wetting Rise-Time Plot":
        st.markdown("#### Wetting Vacuum Rise-Time Analysis")
        limit = st.number_input("Rise time limit (Sec)", min_value=0.0, value=600.0, step=10.0)
        if wetting_rise_table.empty:
            st.warning("No Wetting timer-event table was generated.")
        else:
            avail = sorted(wetting_rise_table["Extruder"].unique())
            sel = st.multiselect("Extruders", avail, default=avail)
            tv = wetting_rise_table[wetting_rise_table["Extruder"].isin(sel)].copy()
            aruns = sorted(tv["Run Number"].dropna().astype(int).unique())
            sruns = st.multiselect("Wetting runs", aruns, default=aruns, format_func=lambda v: f"Run {v}", key="wetting_plot_runs") if len(aruns) > 1 else aruns
            tv = tv[tv["Run Number"].isin(sruns)].copy()
            st.dataframe(tv, width="stretch", hide_index=True, height=430)
            fig = apply_graph_style(create_wetting_rise_time_plot(tv, bn, limit), graph_font_family, graph_font_size)
            st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "scrollZoom": True})
            x1, x2 = st.columns(2)
            x1.download_button("Download Rise-Time Table CSV", tv.to_csv(index=False).encode("utf-8"), f"{bn}_wetting_rise_time.csv", "text/csv")
            wkey = f"generated_html_wetting_{APP_SCHEMA_VERSION}_{selected_fp}_{style_sig}_{limit:.2f}_{','.join(map(str, sel))}_r{','.join(map(str, sruns))}"
            if x2.button("Prepare Interactive Plot HTML", key=f"prepare_{wkey}"):
                st.session_state[wkey] = create_editable_interactive_html(fig)
            if wkey in st.session_state:
                x2.download_button("Download Interactive Plot HTML", st.session_state[wkey], f"{bn}_wetting_rise_time_interactive.html", "text/html", key=f"download_{wkey}", on_click="ignore")

    elif active == "Mixing Max-Pressure Plots":
        st.markdown("#### Mixing Maximum Pressure by Extrusion Cycle")
        mixing_pressure_table = ensure_mixing_pressure_schema(mixing_pressure_table, datalog, summaries)
        if mixing_pressure_table.empty:
            st.warning("No directional Mixing pressure-cycle data were generated.")
        else:
            sel_ext = st.selectbox("Mixing extruder", sorted(mixing_pressure_table["Extruder"].unique().astype(int)), key="mixing_plot_extruder")
            aruns = sorted(pd.to_numeric(mixing_pressure_table.loc[mixing_pressure_table["Extruder"].eq(sel_ext), "Run Number"], errors="coerce").dropna().astype(int).unique()) or [1]
            sruns = st.multiselect("Mixing runs", aruns, default=aruns, format_func=lambda v: f"Run {v}", key="mixing_plot_runs")
            if not sruns:
                st.warning("Select at least one Mixing run to display the results.")
            else:
                aorif = [o for o in ["5 mm", "3.8 mm", "2 mm", "1.5 mm"] if o in set(mixing_pressure_table.loc[mixing_pressure_table["Extruder"].eq(sel_ext) & mixing_pressure_table["Run Number"].isin(sruns), "Orifice"])]
                sorif = st.multiselect("Extrusion stages", aorif, default=aorif, key="mixing_plot_orifices")
                mview = mixing_pressure_table[mixing_pressure_table["Extruder"].eq(sel_ext) & mixing_pressure_table["Run Number"].isin(sruns) & mixing_pressure_table["Orifice"].isin(sorif)].copy()
                st.dataframe(mview, width="stretch", hide_index=True, height=360)

                combined_figs = {}
                ostyles = {
                    "5 mm": ("#0057B8", "#D62728", "circle", "diamond", "solid", "dash"),
                    "3.8 mm": ("#2E8B57", "#C2185B", "square", "triangle-up", "solid", "dot"),
                    "2 mm": ("#008B8B", "#8B4513", "cross", "triangle-down", "dashdot", "longdash"),
                    "1.5 mm": ("#7030A0", "#FF8C00", "star", "hexagon", "longdashdot", "dot"),
                }
                for orifice in sorif:
                    st_runs, crows, off = [], [], 0
                    for rn in sruns:
                        rd = mixing_pressure_table[mixing_pressure_table["Extruder"].eq(sel_ext) & mixing_pressure_table["Run Number"].eq(rn) & mixing_pressure_table["Orifice"].eq(orifice)].sort_values("Cycle").copy()
                        if rd.empty:
                            continue
                        st_runs.append(rn)
                        rd["Original Cycle"] = rd["Cycle"].astype(int)
                        rd["Combined Cycle"] = rd["Original Cycle"] + off
                        crows.append(rd)
                        off += int(rd["Original Cycle"].max())
                    if not crows:
                        continue
                    sd = pd.concat(crows, ignore_index=True).sort_values(["Combined Cycle", "Run Number", "Original Cycle"], kind="stable")
                    rc, lc, rs, ls, rdsh, ldsh = ostyles.get(orifice, ostyles["5 mm"])
                    sfig = go.Figure()
                    for col, name, color, sym, dash, dcols in [
                        ("Max Pressure Left - Move Right (bar)", f"{orifice} | Loadcell Left Max | to right", rc, rs, rdsh, ["Run Number", "Original Cycle", "Move Right Start", "Move Right End", "Move Right Source Pages"]),
                        ("Max Pressure Right - Move Left (bar)", f"{orifice} | Loadcell Right Max | to left", lc, ls, ldsh, ["Run Number", "Original Cycle", "Move Left Start", "Move Left End", "Move Left Source Pages"]),
                    ]:
                        vals = sd.dropna(subset=[col]).copy()
                        if vals.empty:
                            continue
                        custom = vals[dcols].copy()
                        for dc in dcols[2:4]:
                            custom[dc] = pd.to_datetime(custom[dc], errors="coerce").dt.strftime("%d-%m-%Y %H:%M:%S")
                        sfig.add_trace(go.Scatter(
                            x=vals["Combined Cycle"], y=vals[col], mode="lines+markers", name=name, customdata=custom.to_numpy(),
                            line={"color": color, "width": 3, "dash": dash}, marker={"color": color, "size": 9, "symbol": sym},
                            hovertemplate=f"<b>{name}</b><br>Combined cycle: %{{x}}<br>Run: %{{customdata[0]}}<br>Orig cycle: %{{customdata[1]}}<br>Max pressure: %{{y:.2f}} bar<br>Start: %{{customdata[2]}}<br>End: %{{customdata[3]}}<br>Page(s): %{{customdata[4]}}<extra></extra>",
                        ))
                    boff = 0
                    for rn in st_runs[:-1]:
                        boff += int(sd.loc[sd["Run Number"].eq(rn), "Original Cycle"].max())
                        sfig.add_vline(x=boff + 0.5, line_width=1, line_dash="dot", line_color="#808080")
                    max_p = sd[["Max Pressure Left - Move Right (bar)", "Max Pressure Right - Move Left (bar)"]].max().max()
                    rtext = ", ".join(f"Run {r}" for r in st_runs)
                    sfig.update_layout(
                        title={"text": f"{bn}<br>EXTRUDER - {int(sel_ext)} | {rtext} | MIXING: {orifice}", "x": 0.5, "xanchor": "center"},
                        xaxis_title="<b>Combined Cycles Across Selected Runs</b>", yaxis_title="<b>Maximum Pressure (bar)</b>",
                        xaxis={"dtick": 1, "range": [0.5, int(sd["Combined Cycle"].max()) + 0.5]},
                        yaxis={"range": [0, max(200, float(max_p) * 1.12) if pd.notna(max_p) else 200]},
                        hovermode="closest", height=700, margin={"l": 70, "r": 30, "t": 110, "b": 140},
                    )
                    apply_graph_style(sfig, graph_font_family, graph_font_size)
                    combined_figs[orifice] = sfig
                    st.markdown(f"##### Extruder {sel_ext} | {orifice} | {rtext}")
                    st.plotly_chart(sfig, width="stretch", config={"displaylogo": False, "scrollZoom": True}, key=f"mix_ch_{sel_ext}_{'_'.join(map(str, st_runs))}_{orifice}")

                mhtml = go.Figure()
                for orifice in sorif:
                    if orifice in combined_figs:
                        for tr in combined_figs[orifice].data:
                            mhtml.add_trace(tr)
                mhtml.update_layout(title=f"{bn} | Extruder {sel_ext} | Mixing Max Pressure", xaxis_title="<b>Cycles</b>", yaxis_title="<b>Maximum Pressure (bar)</b>", hovermode="closest", height=700)
                apply_graph_style(mhtml, graph_font_family, graph_font_size)
                m1, m2 = st.columns(2)
                rtag = "_".join(map(str, sruns))
                m1.download_button("Download Mixing Max-Pressure CSV", mview.to_csv(index=False).encode("utf-8"), f"{bn}_ext_{sel_ext}_runs_{rtag}_mixing.csv", "text/csv")
                mkey = f"generated_html_mixing_{APP_SCHEMA_VERSION}_{selected_fp}_{style_sig}_{sel_ext}_r{rtag}_{'_'.join(sorif)}"
                if m2.button("Prepare Interactive Mixing HTML", key=f"prepare_{mkey}"):
                    st.session_state[mkey] = create_editable_interactive_html(mhtml)
                if mkey in st.session_state:
                    m2.download_button("Download Interactive Mixing HTML", st.session_state[mkey], f"{bn}_ext_{sel_ext}_runs_{rtag}_mixing.html", "text/html", key=f"download_{mkey}", on_click="ignore")

    elif active == "Blending Max-Pressure Plots":
        st.markdown("#### Blending Maximum Pressure by Cycle")
        if blending_pressure_table.empty:
            st.warning("No directional Blending pressure-cycle data were generated.")
        else:
            sel_be = st.selectbox("Blending extruder", sorted(blending_pressure_table["Extruder"].dropna().astype(int).unique()), key="blending_plot_extruder")
            bruns = sorted(blending_pressure_table.loc[blending_pressure_table["Extruder"].eq(sel_be), "Run Number"].dropna().astype(int).unique()) or [1]
            sel_br = st.selectbox("Blending run", bruns, format_func=lambda v: f"Run {v}", key="blending_plot_run")
            aphases = [p for p in ["Pre-pH Blending", "Post-pH Blending"] if p in set(blending_pressure_table.loc[blending_pressure_table["Extruder"].eq(sel_be) & blending_pressure_table["Run Number"].eq(sel_br), "Blending Phase"].astype(str))]
            sphases = st.multiselect("Blending phases", aphases, default=aphases, key="blending_plot_phases")
            bview = blending_pressure_table[blending_pressure_table["Extruder"].eq(sel_be) & blending_pressure_table["Run Number"].eq(sel_br) & blending_pressure_table["Blending Phase"].astype(str).isin(sphases)].copy()
            st.dataframe(bview, width="stretch", hide_index=True, height=380)

            comb_b = go.Figure()
            bc, bs, bd, bi = ["#0057B8", "#D62728", "#2E8B57", "#FF8C00"], ["circle", "diamond", "triangle-up", "square"], ["solid", "dash", "dot", "dashdot"], 0
            for phase in sphases:
                bfig = apply_graph_style(create_blending_pressure_plot(blending_pressure_table, sel_be, sel_br, phase, bn), graph_font_family, graph_font_size)
                st.plotly_chart(bfig, width="stretch", config={"displaylogo": False, "scrollZoom": True}, key=f"blend_ch_{sel_be}_{sel_br}_{phase}")
                for tr in create_blending_pressure_plot(blending_pressure_table, sel_be, sel_br, phase, bn).data:
                    tr.name = f"{phase} | {tr.name}"
                    tr.line.color, tr.line.dash, tr.line.width = bc[bi % 4], bd[bi % 4], 3
                    tr.marker.color, tr.marker.symbol, tr.marker.size = bc[bi % 4], bs[bi % 4], 9
                    comb_b.add_trace(tr)
                    bi += 1
            comb_b.update_layout(title=f"{bn} | Extruder {sel_be} | Run {sel_br} | Blending Max Pressure", xaxis_title="<b>Cycles</b>", yaxis_title="<b>Maximum Pressure (bar)</b>", hovermode="closest", height=700)
            apply_graph_style(comb_b, graph_font_family, graph_font_size)
            b1, b2 = st.columns(2)
            b1.download_button("Download Blending Max-Pressure CSV", bview.to_csv(index=False).encode("utf-8"), f"{bn}_ext_{sel_be}_run_{sel_br}_blending.csv", "text/csv")
            bkey = f"generated_html_blending_{APP_SCHEMA_VERSION}_{selected_fp}_{style_sig}_{sel_be}_r{sel_br}_{'_'.join(sphases)}"
            if b2.button("Prepare Interactive Blending HTML", key=f"prepare_{bkey}"):
                st.session_state[bkey] = create_editable_interactive_html(comb_b)
            if bkey in st.session_state:
                b2.download_button("Download Interactive Blending HTML", st.session_state[bkey], f"{bn}_ext_{sel_be}_run_{sel_br}_blending.html", "text/html", key=f"download_{bkey}", on_click="ignore")

    elif active == "Premixing Engineering Analysis":
        st.markdown("#### Premixing Predicted Volume-Step Analysis (Present Logic)")
        if premix_summary.empty:
            st.warning("No Premixing bidirectional volume-step analysis was generated.")
        else:
            sel_pe = st.selectbox("Premixing extruder", sorted(premix_summary["Extruder"].unique().astype(int)), key="premixing_analysis_extruder")
            pruns = sorted(premix_summary.loc[premix_summary["Extruder"].eq(sel_pe), "Run Number"].dropna().astype(int).unique()) or [1]
            sel_pr = st.selectbox("Premixing run", pruns, format_func=lambda v: f"Run {v}", key="premixing_analysis_run")
            sview = premix_summary[premix_summary["Extruder"].eq(sel_pe) & premix_summary["Run Number"].eq(sel_pr)].copy()
            pmode = st.radio("Pressure to plot", ["Actual Max Pressure", "Pressure Step"], horizontal=True, key="premixing_pressure_plot_mode")
            pfig = apply_graph_style(
                create_premixing_volume_step_plot(premix_summary, sel_pe, sel_pr, bn, pmode, recipe["volume_step_ml"], recipe["pressure_step_bar"], "PRE-MIXING"),
                graph_font_family, graph_font_size,
            )
            st.plotly_chart(pfig, width="stretch", config={"displaylogo": False, "scrollZoom": True}, key=f"pmx_ch_{sel_pe}_{sel_pr}")
            st.dataframe(sview, width="stretch", hide_index=True, height=360)
            with st.expander("Directional movement blocks"):
                st.dataframe(premix_blocks[premix_blocks["Extruder"].eq(sel_pe) & premix_blocks["Run Number"].eq(sel_pr)], width="stretch", hide_index=True, height=420)
            with st.expander("Improved bidirectional pairing"):
                st.dataframe(premix_pairs[premix_pairs["Extruder"].eq(sel_pe) & premix_pairs["Run Number"].eq(sel_pr)], width="stretch", hide_index=True, height=420)
            with st.expander("Reverse-predicted volume and pressure sequence"):
                st.dataframe(premix_prediction[premix_prediction["Extruder"].eq(sel_pe) & premix_prediction["Run Number"].eq(sel_pr)], width="stretch", hide_index=True, height=450)
            p1, p2 = st.columns(2)
            p1.download_button("Download Premixing Summary CSV", sview.to_csv(index=False).encode("utf-8"), f"{bn}_ext_{sel_pe}_run_{sel_pr}_premixing_summary.csv", "text/csv")
            pkey = f"generated_html_premix_{APP_SCHEMA_VERSION}_{selected_fp}_{style_sig}_{sel_pe}_r{sel_pr}_{pmode}_{recipe['volume_step_ml']}"
            if p2.button("Prepare Interactive Premixing HTML", key=f"prepare_{pkey}"):
                st.session_state[pkey] = create_editable_interactive_html(pfig)
            if pkey in st.session_state:
                p2.download_button("Download Interactive Premixing HTML", st.session_state[pkey], f"{bn}_ext_{sel_pe}_run_{sel_pr}_premixing_plot.html", "text/html", key=f"download_{pkey}", on_click="ignore")

    elif active == "premixing_updated":
        st.markdown("#### premixing_updated (Appendix E 028500-SDS-06 + Differential Kinematics)")
        st.caption(
            f"Cylinder diameter = {PREMIXING_CYLINDER_DIAMETER_MM:g} mm. Preserves all low-volume pressure-limited strokes, "
            "splits blocks on cycle transitions, and tracks void-reduction-invariant differential excursions "
            "D = (Pos_L - Pos_R)/2 against +/-V_n to separate Step 100 ELSE (Pressure += dP) from Step 110 (Volume += dV)."
        )
        if premix_upd_summary.empty:
            st.warning("No updated Premixing volume-step analysis was generated.")
        else:
            sel_ue = st.selectbox("Premixing extruder (updated)", sorted(premix_upd_summary["Extruder"].unique().astype(int)), key="premixing_updated_extruder")
            uruns = sorted(premix_upd_summary.loc[premix_upd_summary["Extruder"].eq(sel_ue), "Run Number"].dropna().astype(int).unique()) or [1]
            sel_ur = st.selectbox("Premixing run (updated)", uruns, format_func=lambda v: f"Run {v}", key="premixing_updated_run")

            prof = recipe.get("profiles_by_run", {}).get((int(sel_ue), int(sel_ur)))
            r_vol = prof["volume_step_ml"] if prof else recipe["volume_step_ml"]
            r_pr = prof["pressure_step_bar"] if prof else recipe["pressure_step_bar"]
            r_rep = prof["repeat_cycles"] if prof else recipe["repeat_cycles"]
            u1, u2, u3 = st.columns(3)
            u1.metric("Run Volume Step", f"{r_vol:g} mL")
            u2.metric("Run Pressure Step", f"{r_pr:g} bar")
            u3.metric("Run Repeat Cycles", f"{r_rep}")

            upd_sv = premix_upd_summary[premix_upd_summary["Extruder"].eq(sel_ue) & premix_upd_summary["Run Number"].eq(sel_ur)].copy()
            umode = st.radio("Pressure to plot (updated)", ["Actual Max Pressure", "Pressure Step"], horizontal=True, key="premixing_updated_pressure_plot_mode")
            ufig = apply_graph_style(
                create_premixing_volume_step_plot(premix_upd_summary, sel_ue, sel_ur, bn, umode, r_vol, r_pr, "PRE-MIXING (UPDATED)"),
                graph_font_family, graph_font_size,
            )
            st.plotly_chart(ufig, width="stretch", config={"displaylogo": False, "scrollZoom": True}, key=f"pmx_upd_ch_{sel_ue}_{sel_ur}")
            st.dataframe(upd_sv, width="stretch", hide_index=True, height=360)

            st.markdown("---")
            st.markdown("#### Side-by-Side Comparison: Present vs. Updated (Appendix E) Logic")
            st.caption("Yellow = Volume Step / Attempts diff | Red = Pressure Step diff | Blue = Only in one method | Green = Match.")
            av = att_comp[att_comp["Extruder"].eq(sel_ue) & att_comp["Run Number"].eq(sel_ur)].copy()
            sv = sum_comp[sum_comp["Extruder"].eq(sel_ue) & sum_comp["Run Number"].eq(sel_ur)].copy()

            if av.empty:
                st.info("No comparable attempts available for this Extruder and Run.")
            else:
                d1, d2, d3, d4 = st.columns(4)
                d1.metric("Aligned Attempts", f"{len(av)}")
                d2.metric("Volume Step Diffs", f"{int(av['Difference Type'].str.contains('Volume', na=False).sum())}")
                d3.metric("Pressure Step Diffs", f"{int(av['Difference Type'].str.contains('Pressure', na=False).sum())}")
                d4.metric("Unmatched Attempts", f"{int(av['Difference Type'].isin(['Present Only', 'Updated Only']).sum())}")

                only_diffs = st.checkbox("Show only divergent rows", value=False, key="premix_diff_only_divergent")
                att_disp = av[av["Difference Type"].ne("Match")] if only_diffs else av
                sum_disp = sv[sv["Difference Type"].ne("Match")] if only_diffs else sv

                st.markdown("##### Attempt-by-Attempt Comparison")
                if att_disp.empty:
                    st.success("All aligned attempts match exactly between Present and Updated logic.")
                else:
                    att_fmt = {
                        "Volume Step (Present, mL)": "{:.2f}", "Volume Step (Updated, mL)": "{:.2f}", "Volume Diff (mL)": "{:+.2f}",
                        "Pressure Step (Present, bar)": "{:.1f}", "Pressure Step (Updated, bar)": "{:.1f}", "Pressure Diff (bar)": "{:+.1f}",
                        "Actual Max Pressure (bar)": "{:.2f}", "Right Excursion E_R (mL)": "{:.2f}", "Left Excursion E_L (mL)": "{:.2f}",
                    }
                    st.dataframe(
                        style_premixing_comparison(
                            att_disp,
                            {"Volume Step (Present, mL)", "Volume Step (Updated, mL)", "Volume Diff (mL)"},
                            {"Pressure Step (Present, bar)", "Pressure Step (Updated, bar)", "Pressure Diff (bar)"},
                            "Volume", att_fmt,
                        ),
                        width="stretch", hide_index=True, height=420,
                    )

                st.markdown("##### Volume-Step Summary Comparison")
                if sum_disp.empty:
                    st.success("All Volume-Step summary rows match exactly.")
                else:
                    sum_fmt = {
                        "Volume Step (mL)": "{:.2f}", "Attempts (Present)": "{:.0f}", "Attempts (Updated)": "{:.0f}", "Attempts Diff": "{:+.0f}",
                        "Pressure Step (Present, bar)": "{:.1f}", "Pressure Step (Updated, bar)": "{:.1f}", "Pressure Step Diff (bar)": "{:+.1f}",
                        "Max Loadcell Left (Present, bar)": "{:.2f}", "Max Loadcell Left (Updated, bar)": "{:.2f}",
                        "Max Loadcell Right (Present, bar)": "{:.2f}", "Max Loadcell Right (Updated, bar)": "{:.2f}",
                    }
                    st.dataframe(
                        style_premixing_comparison(
                            sum_disp,
                            {"Attempts (Present)", "Attempts (Updated)", "Attempts Diff"},
                            {"Pressure Step (Present, bar)", "Pressure Step (Updated, bar)", "Pressure Step Diff (bar)"},
                            "Attempts", sum_fmt,
                        ),
                        width="stretch", hide_index=True, height=320,
                    )

                dc1, dc2 = st.columns(2)
                dc1.download_button("Download Attempt Comparison CSV", av.to_csv(index=False).encode("utf-8"), f"{bn}_ext_{sel_ue}_run_{sel_ur}_premix_attempt_diff.csv", "text/csv", key=f"csv_ad_{selected_fp}_{sel_ue}_{sel_ur}")
                dc2.download_button("Download Summary Comparison CSV", sv.to_csv(index=False).encode("utf-8"), f"{bn}_ext_{sel_ue}_run_{sel_ur}_premix_summary_diff.csv", "text/csv", key=f"csv_sd_{selected_fp}_{sel_ue}_{sel_ur}")

            with st.expander("Directional movement blocks (updated)"):
                st.dataframe(premix_upd_blocks[premix_upd_blocks["Extruder"].eq(sel_ue) & premix_upd_blocks["Run Number"].eq(sel_ur)], width="stretch", hide_index=True, height=420)
            with st.expander("Bidirectional L-to-R -> R-to-L pairing (updated)"):
                st.dataframe(premix_upd_pairs[premix_upd_pairs["Extruder"].eq(sel_ue) & premix_upd_pairs["Run Number"].eq(sel_ur)], width="stretch", hide_index=True, height=420)
            with st.expander("PLC state-machine volume & pressure sequence (updated)"):
                st.dataframe(premix_upd_prediction[premix_upd_prediction["Extruder"].eq(sel_ue) & premix_upd_prediction["Run Number"].eq(sel_ur)], width="stretch", hide_index=True, height=450)

            eu1, eu2 = st.columns(2)
            eu1.download_button("Download premixing_updated Summary CSV", upd_sv.to_csv(index=False).encode("utf-8"), f"{bn}_ext_{sel_ue}_run_{sel_ur}_premixing_updated_summary.csv", "text/csv", key=f"csv_pu_{selected_fp}_{sel_ue}_{sel_ur}")
            ukey = f"generated_html_premix_upd_{APP_SCHEMA_VERSION}_{selected_fp}_{style_sig}_{sel_ue}_r{sel_ur}_{umode}_{r_vol}"
            if eu2.button("Prepare Interactive premixing_updated HTML", key=f"prepare_{ukey}"):
                st.session_state[ukey] = create_editable_interactive_html(ufig)
            if ukey in st.session_state:
                eu2.download_button("Download Interactive premixing_updated HTML", st.session_state[ukey], f"{bn}_ext_{sel_ue}_run_{sel_ur}_premixing_updated_plot.html", "text/html", key=f"download_{ukey}", on_click="ignore")

    elif active == "Diagnostics":
        st.markdown("#### Assigned process page ranges")
        st.dataframe(process_ranges, width="stretch", hide_index=True)
        st.markdown("#### Page-level diagnostics")
        st.dataframe(diagnostics, width="stretch", hide_index=True, height=400)
        st.markdown("#### Rejected rows")
        if rejected_rows.empty:
            st.success("No timestamp rows were rejected.")
        else:
            st.dataframe(rejected_rows, width="stretch", hide_index=True, height=400)

    safe_batch = safe_output_name(batch.get("Batch no.") or Path(selected_result["file_name"]).stem)
    st.markdown("### Export files")
    ex1, ex2 = st.columns(2)
    excel_key = f"generated_excel_{result_key}"
    if ex1.button("Prepare Selected Batch Excel", key=f"prepare_{excel_key}", width="stretch"):
        with st.spinner("Preparing selected batch Excel workbook..."):
            st.session_state[excel_key] = result_to_excel(selected_result)
    if excel_key in st.session_state:
        ex1.download_button(
            "⬇️ Download Selected Batch Excel",
            st.session_state[excel_key],
            f"{safe_batch}_complete_process_extraction.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"download_{excel_key}",
            type="primary",
            width="stretch",
        )
    ex2.info("To process the next PDF, select another file in the inventory and click **Process Selected Report**.")


if __name__ == "__main__":
    main()
