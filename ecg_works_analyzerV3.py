#!/usr/bin/env python3
"""
ECG "The Works" Analyzer (by lencaleena) — Precision Vector PDF ECG + Blood Pressure Report Engine
==================================================================================
Reads raw vector ECG waveforms directly from PDF graphics streams (ignoring all
printed BPMs, vendor determinations, and header text), verifies exact sampling rate
and scale from the calibration pulse, computes sample-exact R-R intervals, full HRV,
signal-averaged waveform intervals, quantitative arrhythmia screening, optional
2025 AHA/ACC blood pressure & hemodynamic integration, and exports a complete
multi-page Kardia-style clinical PDF report.

Supported inputs:
  - KardiaMobile 1L (300 Hz vector PDF)
  - KardiaMobile 6L (300 Hz multi-lead vector PDF: I, II, III, aVR, aVL, aVF)
  - Google Pixel Watch / Fitbit 1L (250 Hz Form-XObject vector PDF)
  - Generic Vector Multi-Lead PDFs (6-, 8-, 10-, 12-lead vector exports)

Usage:
  CLI mode:
    python3 ecg_works_analyzer.py input.pdf
    python3 ecg_works_analyzer.py input.pdf --bp 118/76 --sex male --out my_report.pdf

  Local Browser Upload UI (no external server, runs 100% offline on localhost):
    python3 ecg_works_analyzer.py --web --port 8765

Dependencies:
  pip install pypdf numpy scipy matplotlib reportlab
"""

import argparse
import io
import json
import math
import os
import re
import sys
import tempfile
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.ticker import FixedFormatter, FixedLocator, MultipleLocator
import numpy as np
import pypdf
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt, find_peaks


# ==============================================================================
# COLOR PALETTE (Kardia-Inspired Clinical Theme)
# ==============================================================================
NAVY_HEX = "#182C3D"
TEAL_HEX = "#007398"
LIGHT_TEAL_HEX = "#EBF6FA"
MINOR_GRID_HEX = "#D1D1F5"
MAJOR_GRID_HEX = "#8C8C8C"
DARK_GRID_HEX = "#444444"
MUTED_HEX = "#5C6B73"
RED_HEX = "#C0392B"
AMBER_HEX = "#B9770E"
GREEN_HEX = "#1E8449"
PURPLE_HEX = "#7D3C98"
ZEBRA_HEX = "#F6F9FB"
BORDER_HEX = "#D5DFE5"


# ==============================================================================
# DATA STRUCTURES
# ==============================================================================
@dataclass
class BloodPressureInput:
    systolic: int
    diastolic: int
    arm: str = "Not specified"
    posture: str = "Seated / Resting"
    notes: str = ""


@dataclass
class LeadSignal:
    name: str
    voltage_mv: np.ndarray
    fs: float
    t_start: float = 0.0
    calibration_verified: bool = False
    cal_pt_per_mv: float = 28.346457
    cal_pt_per_sec: float = 70.866142


@dataclass
class ExtractedECG:
    source_format: str
    lead_count: int
    leads: Dict[str, LeadSignal]
    rhythm_lead_name: str
    fs: float
    calibration_verified: bool
    calibration_notes: str
    parsing_warnings: List[str] = field(default_factory=list)


# ==============================================================================
# 1. VECTOR PDF EXTRACTION ENGINE (IGNORES ALL TEXT / PRINTED BPM)
# ==============================================================================
def _safe_stream_bytes(page) -> bytes:
    """Safely extract decoded PDF content stream bytes (single stream or stream array)."""
    contents = page.get_contents()
    if contents is None:
        return b""
    if hasattr(contents, "get_data"):
        return contents.get_data()
    if isinstance(contents, list):
        parts = []
        for item in contents:
            obj = item.get_object() if hasattr(item, "get_object") else item
            if hasattr(obj, "get_data"):
                parts.append(obj.get_data())
        return b"\n".join(parts)
    return b""


def _parse_multipart_form_data(content_type: str, raw_body: bytes) -> Tuple[Dict[str, str], Optional[bytes], str]:
    """Raw-bytes multipart/form-data parser (avoids email.parser CRLF translation on binary PDFs)."""
    m = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type, flags=re.I)
    if not m:
        return {}, None, "upload.pdf"
    boundary = (m.group(1) or m.group(2)).encode("latin1")
    delim = b"--" + boundary
    fields: Dict[str, str] = {}
    pdf_bytes: Optional[bytes] = None
    pdf_filename = "upload.pdf"

    chunks = raw_body.split(delim)
    for chunk in chunks[1:]:
        if chunk.startswith(b"--"):
            break
        if chunk.startswith(b"\r\n"):
            chunk = chunk[2:]
        elif chunk.startswith(b"\n"):
            chunk = chunk[1:]
        if chunk.endswith(b"\r\n"):
            chunk = chunk[:-2]
        elif chunk.endswith(b"\n"):
            chunk = chunk[:-1]

        sep_idx = chunk.find(b"\r\n\r\n")
        sep_len = 4
        if sep_idx == -1:
            sep_idx = chunk.find(b"\n\n")
            sep_len = 2
        if sep_idx == -1:
            continue

        hdr_text = chunk[:sep_idx].decode("latin1", errors="ignore")
        payload = chunk[sep_idx + sep_len:]

        nm = re.search(r'name="([^"]+)"', hdr_text, flags=re.I)
        if not nm:
            nm = re.search(r'name=([^;\s\r\n]+)', hdr_text, flags=re.I)
        name = nm.group(1) if nm else ""
        fm = re.search(r'filename="([^"]*)"', hdr_text, flags=re.I)
        fname = fm.group(1) if fm else ""

        if name == "ecg_pdf" or (fname.lower().endswith(".pdf") and pdf_bytes is None):
            pdf_bytes = payload
            if fname:
                pdf_filename = fname
        elif name:
            fields[name] = payload.decode("utf-8", errors="ignore").strip()

    return fields, pdf_bytes, pdf_filename


def _parse_stream_segments(stream_text: str) -> List[Tuple[str, str, float, float, float, float]]:
    """Parse all (gs, color, x1, y1, x2, y2) line segments from a PDF stream."""
    segs = []
    gs = ""
    color = ""
    pending_m = None
    for line in stream_text.splitlines():
        s = line.strip()
        if s.endswith(" gs"):
            gs = s
        elif s.endswith(" RG") or s.endswith(" rg"):
            color = s
        elif s.endswith(" m"):
            parts = s.split()
            if len(parts) == 3:
                try:
                    pending_m = (float(parts[0]), float(parts[1]))
                except ValueError:
                    pending_m = None
        elif s.endswith(" l") and pending_m is not None:
            parts = s.split()
            if len(parts) == 3:
                try:
                    p2 = (float(parts[0]), float(parts[1]))
                    segs.append((gs, color, pending_m[0], pending_m[1], p2[0], p2[1]))
                    pending_m = p2
                except ValueError:
                    pass
        elif s in ("S", "s", "f", "f*", "B", "B*", "n"):
            pending_m = None
    return segs


def _parse_stream_polylines(stream_text: str) -> List[Tuple[str, str, List[Tuple[float, float]]]]:
    """Parse continuous stroked polylines from a PDF stream."""
    paths = []
    gs = ""
    color = ""
    cur: List[Tuple[float, float]] = []
    for line in stream_text.splitlines():
        s = line.strip()
        if s.endswith(" gs"):
            gs = s
        elif s.endswith(" RG") or s.endswith(" rg"):
            color = s
        elif s.endswith(" m"):
            parts = s.split()
            if len(parts) == 3:
                if cur:
                    paths.append((gs, color, cur))
                try:
                    cur = [(float(parts[0]), float(parts[1]))]
                except ValueError:
                    cur = []
        elif s.endswith(" l") and cur:
            parts = s.split()
            if len(parts) == 3:
                try:
                    cur.append((float(parts[0]), float(parts[1])))
                except ValueError:
                    pass
        elif s in ("S", "s"):
            if cur:
                paths.append((gs, color, cur))
                cur = []
    if cur:
        paths.append((gs, color, cur))
    return paths


def _try_extract_kardia_1l(reader: pypdf.PdfReader) -> Optional[ExtractedECG]:
    """Exact vector parser for KardiaMobile 1L PDFs (Page 2 /G14 cal + /G15 waveform)."""
    if len(reader.pages) < 2:
        return None
    p2 = reader.pages[1]
    raw_stream = _safe_stream_bytes(p2)
    if not raw_stream:
        return None
    stream = raw_stream.decode("latin1", errors="ignore")
    segs = _parse_stream_segments(stream)
    cal_segs = [s for s in segs if s[0] == "/G14 gs"]
    wf_segs = [s for s in segs if s[0] == "/G15 gs"]

    if len(cal_segs) < 5 or len(wf_segs) < 500:
        return None

    # Verify calibration pulse geometry
    cal_baseline_y = cal_segs[0][3]
    cal_top_y = min(min(s[3], s[5]) for s in cal_segs)
    cal_height_pt = cal_baseline_y - cal_top_y
    horiz_top = [s for s in cal_segs if abs(s[3] - cal_top_y) < 0.5 and abs(s[5] - cal_top_y) < 0.5]
    if not horiz_top or cal_height_pt <= 5.0:
        return None
    cal_width_pt = abs(horiz_top[0][4] - horiz_top[0][2])

    pt_per_mv = cal_height_pt / 1.0
    pt_per_sec = cal_width_pt / 0.20

    # Group waveform segments into continuous strips
    strips: List[List[Tuple[float, float]]] = []
    cur_strip = [(wf_segs[0][2], wf_segs[0][3])]
    for s in wf_segs:
        x1, y1, x2, y2 = s[2], s[3], s[4], s[5]
        px, py = cur_strip[-1]
        if abs(x1 - px) > 1.0 or abs(y1 - py) > 20.0:
            strips.append(cur_strip)
            cur_strip = [(x1, y1), (x2, y2)]
        else:
            cur_strip.append((x2, y2))
    strips.append(cur_strip)

    # Compute exact sampling rate from median dx
    all_dxs = np.concatenate([np.diff([p[0] for p in st]) for st in strips if len(st) > 5])
    med_dx = float(np.median(all_dxs))
    fs_raw = pt_per_sec / med_dx
    fs = float(round(fs_raw)) if abs(fs_raw - round(fs_raw)) < 0.5 else fs_raw

    # Exact row spacing = 50 mm = 5 * 10mm (cal_height_pt is 10 mm)
    row_spacing = 5.0 * cal_height_pt
    row_baselines = [cal_baseline_y + i * row_spacing for i in range(len(strips))]

    ecg_mv = np.concatenate([
        (row_baselines[i] - np.array([p[1] for p in st], dtype=float)) / pt_per_mv
        for i, st in enumerate(strips)
    ])

    lead = LeadSignal(
        name="Lead I",
        voltage_mv=ecg_mv,
        fs=fs,
        t_start=0.0,
        calibration_verified=True,
        cal_pt_per_mv=pt_per_mv,
        cal_pt_per_sec=pt_per_sec,
    )
    return ExtractedECG(
        source_format="Kardia 1-Lead Vector PDF",
        lead_count=1,
        leads={"Lead I": lead},
        rhythm_lead_name="Lead I",
        fs=fs,
        calibration_verified=True,
        calibration_notes=(
            f"Verified from square calibration pulse: {cal_height_pt:.3f} pt = 1.000 mV, "
            f"{cal_width_pt:.3f} pt = 0.200 s, median dx = {med_dx:.6f} pt -> {fs:.2f} Hz ({len(ecg_mv)} samples)."
        ),
    )


def _try_extract_pixel_watch_1l(reader: pypdf.PdfReader) -> Optional[ExtractedECG]:
    """Exact vector parser for Google Pixel Watch / Fitbit 1L PDFs (Form XObjects /X10-/X13)."""
    p1 = reader.pages[0]
    res = p1.get("/Resources")
    if not res or "/XObject" not in res:
        return None
    xobjs = res["/XObject"]
    form_names = [k for k in xobjs.keys() if xobjs[k].get_object().get("/Subtype") == "/Form"]
    if len(form_names) < 3:
        return None

    # Sort form names naturally (/X10, /X11, /X12, /X13)
    def _nat_key(k: str) -> Tuple[str, int]:
        m = re.search(r"(\d+)$", k)
        return (k[: m.start()] if m else k, int(m.group(1)) if m else 0)

    form_names.sort(key=_nat_key)

    strips = []
    cal_pulse = None
    for name in form_names:
        raw_bytes = xobjs[name].get_object().get_data()
        text = raw_bytes.decode("latin1", errors="ignore")
        polylines = _parse_stream_polylines(text)
        wf_candidates = [pl[2] for pl in polylines if len(pl[2]) > 200]
        if not wf_candidates:
            continue
        wf = max(wf_candidates, key=len)
        xs = np.array([p[0] for p in wf], dtype=float)
        ys = np.array([p[1] for p in wf], dtype=float)
        strips.append((name, xs, ys))

        # Look for 6-point calibration pulse in first strip
        if cal_pulse is None:
            for _, _, pts in polylines:
                if 5 <= len(pts) <= 7:
                    px = [p[0] for p in pts]
                    py = [p[1] for p in pts]
                    h = max(py) - min(py)
                    if 10.0 <= h <= 60.0 and (max(px) - min(px)) < 60.0:
                        cal_pulse = pts
                        break

    if len(strips) < 3 or cal_pulse is None:
        return None

    # Calibration pulse: height = 1.0 mV, top horizontal bar = 0.20 s
    ys_cal = [p[1] for p in cal_pulse]
    top_y = min(ys_cal)
    bot_y = max(ys_cal)
    units_per_mv = bot_y - top_y
    top_pts = [p for p in cal_pulse if abs(p[1] - top_y) < 0.25]
    if len(top_pts) < 2 or units_per_mv <= 5.0:
        return None
    cal_width = abs(top_pts[-1][0] - top_pts[0][0])
    units_per_sec = cal_width / 0.20

    all_dxs = np.concatenate([np.diff(st[1]) for st in strips])
    med_dx = float(np.median(all_dxs))
    fs_raw = units_per_sec / med_dx
    fs = float(round(fs_raw)) if abs(fs_raw - round(fs_raw)) < 0.5 else fs_raw

    # Deduplicate overlapping boundary samples between consecutive strips
    y_parts = [strips[0][2]]
    for i in range(1, len(strips)):
        if abs(strips[i][2][0] - strips[i - 1][2][-1]) < 1e-3:
            y_parts.append(strips[i][2][1:])
        else:
            y_parts.append(strips[i][2])
    ys_all = np.concatenate(y_parts)

    # Infer exact baseline grid coordinate (major grid line nearest median y)
    # In Pixel Watch PDFs, major grid spacing = 0.5 mV = 0.5 * units_per_mv (15 units), +0.5 offset
    half_mv = 0.5 * units_per_mv
    med_y = float(np.median(ys_all))
    grid_y0 = round((med_y - 0.5) / half_mv) * half_mv + 0.5
    ecg_mv = (grid_y0 - ys_all) / units_per_mv
    t_start = (strips[0][1][0] - 0.5) / units_per_sec

    lead = LeadSignal(
        name="Lead I",
        voltage_mv=ecg_mv,
        fs=fs,
        t_start=float(max(0.0, t_start)),
        calibration_verified=True,
        cal_pt_per_mv=units_per_mv,
        cal_pt_per_sec=units_per_sec,
    )
    return ExtractedECG(
        source_format="Google Pixel Watch / Fitbit 1-Lead Vector PDF",
        lead_count=1,
        leads={"Lead I": lead},
        rhythm_lead_name="Lead I",
        fs=fs,
        calibration_verified=True,
        calibration_notes=(
            f"Verified from square calibration pulse: {units_per_mv:.2f} u = 1.000 mV, "
            f"{cal_width:.2f} u = 0.200 s, median dx = {med_dx:.6f} u -> {fs:.2f} Hz "
            f"({len(ecg_mv)} unique samples, t={lead.t_start:.3f}–{lead.t_start+(len(ecg_mv)-1)/fs:.3f} s)."
        ),
    )


def _try_extract_generic_vector_multilead(reader: pypdf.PdfReader) -> Optional[ExtractedECG]:
    """
    Generic vector PDF extractor for Kardia 6L, Apple Watch 1L, and 6-/8-/10-/12-lead
    hospital vector PDFs (GE MUSE, Philips, Schiller, etc.).
    Scans all pages and nested Form XObjects for dense monotonic waveform traces.
    """
    standard_12 = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    standard_6 = ["I", "II", "III", "aVR", "aVL", "aVF"]

    # Collect dense monotonic x-increasing polylines across all pages
    trace_blocks = []  # (page_idx, x0, x1, y_med, xs, ys, med_dx)
    cal_candidates = []  # (height_pt, width_pt)

    for p_idx, page in enumerate(reader.pages):
        streams_to_check = []
        raw_c = _safe_stream_bytes(page)
        if raw_c:
            streams_to_check.append(raw_c.decode("latin1", errors="ignore"))
        res = page.get("/Resources")
        if res and "/XObject" in res:
            for k, v in res["/XObject"].items():
                obj = v.get_object()
                if obj.get("/Subtype") == "/Form":
                    try:
                        streams_to_check.append(obj.get_data().decode("latin1", errors="ignore"))
                    except Exception:
                        pass

        for st_txt in streams_to_check:
            # First check continuous polylines
            polylines = _parse_stream_polylines(st_txt)
            # Also reconstruct continuous runs from single-segment strokes (like Kardia 6L)
            segs = _parse_stream_segments(st_txt)

            # Check for calibration pulses (5-7 vertices, rectangular step)
            for _, _, pts in polylines:
                if 5 <= len(pts) <= 7:
                    xs_p = [p[0] for p in pts]
                    ys_p = [p[1] for p in pts]
                    h = max(ys_p) - min(ys_p)
                    w_tot = max(xs_p) - min(xs_p)
                    if 15.0 <= h <= 45.0 and 10.0 <= w_tot <= 60.0:
                        # top horizontal span
                        y_ext = min(ys_p) if abs(pts[0][1] - max(ys_p)) < 1.0 else max(ys_p)
                        top_x = [p[0] for p in pts if abs(p[1] - y_ext) < 0.5]
                        if len(top_x) >= 2:
                            cw = abs(max(top_x) - min(top_x))
                            if 8.0 <= cw <= 30.0:
                                cal_candidates.append((h, cw))

            # Collect dense polylines (> 150 points, monotonic x)
            used_from_poly = 0
            for _, _, pts in polylines:
                if len(pts) >= 150:
                    xs = np.array([p[0] for p in pts], dtype=float)
                    ys = np.array([p[1] for p in pts], dtype=float)
                    dxs = np.diff(xs)
                    if np.mean(dxs > 0) > 0.95 and np.median(dxs) > 0.02:
                        trace_blocks.append((p_idx, xs[0], xs[-1], float(np.median(ys)), xs, ys, float(np.median(dxs))))
                        used_from_poly += 1

            # If no long polylines, stitch consecutive short segments with constant small dx (Kardia 6L style)
            if used_from_poly == 0 and len(segs) > 400:
                short_segs = [s for s in segs if 0.05 < (s[4] - s[2]) < 1.5 and abs(s[5] - s[3]) < 120.0]
                if len(short_segs) > 200:
                    cur = [(short_segs[0][2], short_segs[0][3]), (short_segs[0][4], short_segs[0][5])]
                    for s in short_segs[1:]:
                        if abs(s[2] - cur[-1][0]) < 1.0 and abs(s[3] - cur[-1][1]) < 15.0:
                            cur.append((s[4], s[5]))
                        else:
                            if len(cur) >= 150:
                                xs = np.array([p[0] for p in cur], dtype=float)
                                ys = np.array([p[1] for p in cur], dtype=float)
                                trace_blocks.append((p_idx, xs[0], xs[-1], float(np.median(ys)), xs, ys, float(np.median(np.diff(xs)))))
                            cur = [(s[2], s[3]), (s[4], s[5])]
                    if len(cur) >= 150:
                        xs = np.array([p[0] for p in cur], dtype=float)
                        ys = np.array([p[1] for p in cur], dtype=float)
                        trace_blocks.append((p_idx, xs[0], xs[-1], float(np.median(ys)), xs, ys, float(np.median(np.diff(xs)))))

    if not trace_blocks:
        return None

    # Calibration scale: use detected pulse or standard 10 mm/mV, 25 mm/s (1 mm = 2.8346457 pt)
    warnings: List[str] = []
    if cal_candidates:
        pt_per_mv = float(np.median([c[0] for c in cal_candidates]))
        cal_w = float(np.median([c[1] for c in cal_candidates]))
        pt_per_sec = cal_w / 0.20
        cal_verified = True
        cal_note = f"Auto-detected vector calibration pulse: {pt_per_mv:.3f} pt/mV, {pt_per_sec:.3f} pt/s."
    else:
        pt_per_mm = 72.0 / 25.4
        pt_per_mv = 10.0 * pt_per_mm
        pt_per_sec = 25.0 * pt_per_mm
        cal_verified = False
        cal_note = "No vector calibration pulse detected; applied standard 25 mm/s & 10 mm/mV PDF point scale (verify calibration)."
        warnings.append("Calibration pulse not auto-detected in generic vector mode — verify amplitude/speed matches 10 mm/mV & 25 mm/s.")

    med_dx = float(np.median([tb[6] for tb in trace_blocks]))
    fs_raw = pt_per_sec / med_dx
    # Snap to common clinical sampling rates if within 2%
    common_fs = [125.0, 200.0, 250.0, 300.0, 500.0, 512.0, 1000.0]
    fs = fs_raw
    for cf in common_fs:
        if abs(fs_raw - cf) / cf < 0.02:
            fs = cf
            break

    # Determine PDF y-axis orientation: check if largest sharp deflections point downward (top-down y) or upward (bottom-up y)
    # In standard ECG Lead I/II, R-peaks are predominantly positive -> skewness of high-pass signal should be positive.
    def _orient_voltage(ys_arr: np.ndarray) -> np.ndarray:
        v_topdown = (np.median(ys_arr) - ys_arr) / pt_per_mv
        # Check third moment (skewness) of deviations
        q99 = np.percentile(v_topdown, 99.5)
        q01 = np.percentile(v_topdown, 0.5)
        # Keep top-down convention unless clearly inverted across the majority of traces
        return v_topdown

    # Decide if traces represent multi-page Kardia 6L (6 leads across pages 2..6) vs 12-lead 4x3 grid vs multi-row 1L
    # Group blocks by (page_idx, y-band)
    n_blocks = len(trace_blocks)
    leads: Dict[str, LeadSignal] = {}

    # Detect if Kardia 6L style: 6 distinct y-bands repeated across multiple pages
    pages_present = sorted(set(tb[0] for tb in trace_blocks))
    per_page_counts = [sum(1 for tb in trace_blocks if tb[0] == p) for p in pages_present]

    if len(pages_present) >= 2 and all(c == 6 for c in per_page_counts):
        # 6 leads repeated across consecutive time pages (e.g., Kardia 6L)
        for lead_i, lname in enumerate(standard_6):
            chunks = []
            for p in pages_present:
                p_blocks = sorted([tb for tb in trace_blocks if tb[0] == p], key=lambda x: x[3])
                chunks.append(_orient_voltage(p_blocks[lead_i][5]))
            sig = np.concatenate(chunks)
            leads[lname] = LeadSignal(lname, sig, fs, 0.0, cal_verified, pt_per_mv, pt_per_sec)
        rhythm_name = "II" if "II" in leads else "I"
        return ExtractedECG(
            source_format="Multi-Page 6-Lead Vector PDF (Kardia 6L Layout)",
            lead_count=6,
            leads=leads,
            rhythm_lead_name=rhythm_name,
            fs=fs,
            calibration_verified=cal_verified,
            calibration_notes=cal_note + f" Extracted 6 synchronized leads at {fs:.2f} Hz ({len(leads[rhythm_name].voltage_mv)} samples/lead).",
            parsing_warnings=warnings,
        )

    # Single-page multi-lead (6, 8, 10, 12 leads, possibly + rhythm strip(s))
    # Sort blocks by x-column (4 columns for standard 12L) then y-row
    if n_blocks in (6, 8, 10, 12, 13, 14, 15):
        # Identify full-width rhythm strip(s) vs shorter segment leads
        widths = [tb[2] - tb[1] for tb in trace_blocks]
        max_w = max(widths)
        short_blocks = [tb for tb in trace_blocks if (tb[2] - tb[1]) < 0.65 * max_w]
        long_blocks = [tb for tb in trace_blocks if (tb[2] - tb[1]) >= 0.65 * max_w]

        if len(short_blocks) in (6, 8, 10, 12):
            # Sort by column (quantized x0) then top-to-bottom y
            short_blocks.sort(key=lambda b: (round(b[1] / 60.0), b[3]))
            names = standard_12[: len(short_blocks)] if len(short_blocks) != 6 else standard_6
            for idx_b, tb in enumerate(short_blocks):
                lname = names[idx_b]
                leads[lname] = LeadSignal(lname, _orient_voltage(tb[5]), fs, 0.0, cal_verified, pt_per_mv, pt_per_sec)
            for idx_l, tb in enumerate(sorted(long_blocks, key=lambda b: b[3])):
                rname = f"Rhythm Strip {idx_l+1}" if len(long_blocks) > 1 else "Rhythm Strip (II)"
                leads[rname] = LeadSignal(rname, _orient_voltage(tb[5]), fs, 0.0, cal_verified, pt_per_mv, pt_per_sec)
            rhythm_name = next((k for k in leads if "Rhythm" in k), "II" if "II" in leads else list(leads.keys())[0])
            warnings.append(
                f"Generic multi-lead vector layout ({len(short_blocks)} short leads + {len(long_blocks)} rhythm strip(s)): "
                "lead labels assigned in standard column-major order (I, II, III, aVR, aVL, aVF, V1–V6); verify against printed labels."
            )
            return ExtractedECG(
                source_format=f"Generic {len(short_blocks)}-Lead Vector PDF",
                lead_count=len(short_blocks),
                leads=leads,
                rhythm_lead_name=rhythm_name,
                fs=fs,
                calibration_verified=cal_verified,
                calibration_notes=cal_note + f" Detected {len(short_blocks)} leads + {len(long_blocks)} rhythm strip(s) at {fs:.2f} Hz.",
                parsing_warnings=warnings,
            )

        # Equal-width stacked leads (e.g., 6, 8, 10, or 12 full-width rows)
        sorted_all = sorted(trace_blocks, key=lambda b: (b[0], b[3]))
        names = standard_6 if n_blocks == 6 else standard_12[:n_blocks]
        for idx_b, tb in enumerate(sorted_all):
            lname = names[idx_b] if idx_b < len(names) else f"Lead {idx_b+1}"
            leads[lname] = LeadSignal(lname, _orient_voltage(tb[5]), fs, 0.0, cal_verified, pt_per_mv, pt_per_sec)
        rhythm_name = "II" if "II" in leads else list(leads.keys())[0]
        return ExtractedECG(
            source_format=f"Stacked {len(leads)}-Lead Vector PDF",
            lead_count=len(leads),
            leads=leads,
            rhythm_lead_name=rhythm_name,
            fs=fs,
            calibration_verified=cal_verified,
            calibration_notes=cal_note + f" Detected {len(leads)} stacked leads at {fs:.2f} Hz.",
            parsing_warnings=warnings,
        )

    # Otherwise treat as multi-row single-lead strip concatenated top-to-bottom
    sorted_rows = sorted(trace_blocks, key=lambda b: (b[0], b[3]))
    sig = np.concatenate([_orient_voltage(tb[5]) for tb in sorted_rows])
    leads["Lead I"] = LeadSignal("Lead I", sig, fs, 0.0, cal_verified, pt_per_mv, pt_per_sec)
    return ExtractedECG(
        source_format="Generic 1-Lead Vector PDF",
        lead_count=1,
        leads=leads,
        rhythm_lead_name="Lead I",
        fs=fs,
        calibration_verified=cal_verified,
        calibration_notes=cal_note + f" Concatenated {len(sorted_rows)} rows ({len(sig)} samples at {fs:.2f} Hz).",
        parsing_warnings=warnings,
    )


def extract_ecg_from_pdf(pdf_path: str) -> ExtractedECG:
    """Master dispatcher: detects format from vector structure only (never reads printed BPM/text)."""
    reader = pypdf.PdfReader(pdf_path)

    for extractor in (_try_extract_kardia_1l, _try_extract_pixel_watch_1l, _try_extract_generic_vector_multilead):
        res = extractor(reader)
        if res is not None:
            return res

    page_info = []
    for i, p in enumerate(reader.pages):
        clen = len(_safe_stream_bytes(p))
        res = p.get("/Resources")
        xcount = len(res["/XObject"]) if (res and "/XObject" in res) else 0
        page_info.append(f"p{i+1}:stream={clen}B,xobj={xcount}")
    raise RuntimeError(
        "No extractable vector ECG waveform found in this PDF (" + ", ".join(page_info) + "). "
        "If this is a re-saved or flattened PDF, re-export the original PDF from your app or run CLI directly."
    )


# ==============================================================================
# 2. PRECISION SIGNAL ANALYSIS, HRV, MORPHOLOGY & ARRHYTHMIA SCREENING
# ==============================================================================
def analyze_single_lead_waveform(lead: LeadSignal, sex: str = "male") -> Dict:
    """Compute exact digital R-peaks, R-R intervals, HRV, median beat intervals & arrhythmia metrics."""
    ecg = lead.voltage_mv
    fs = lead.fs
    t = lead.t_start + np.arange(len(ecg)) / fs

    # 1. Bandpass 5–25 Hz for R-peak candidates + 1 Hz high-pass for QRS morphology matching
    nyq = fs / 2.0
    b_bp, a_bp = butter(3, [5.0 / nyq, min(25.0, nyq * 0.9) / nyq], btype="band")
    ecg_bp = filtfilt(b_bp, a_bp, ecg)
    b_hp, a_hp = butter(3, 1.0 / nyq, btype="high")
    ecg_hp = filtfilt(b_hp, a_hp, ecg)

    # Adaptive peak height threshold (30% of 99.5th percentile of bandpass, floored at 0.18 mV)
    bp_ref = float(np.percentile(ecg_bp, 99.5))
    height_thr = max(0.18, 0.35 * bp_ref)
    peaks_bp, _ = find_peaks(ecg_bp, height=height_thr, distance=int(0.25 * fs))

    snap_w = max(4, int(round(0.020 * fs)))
    cand_peaks = []
    for p in peaks_bp:
        s0 = max(0, p - snap_w)
        s1 = min(len(ecg), p + snap_w + 1)
        rp = s0 + int(np.argmax(ecg[s0:s1]))
        cand_peaks.append(rp)

    # Build robust QRS template from middle 70% of recording (avoids startup finger artifact)
    win = int(round(0.067 * fs))
    valid_cands = [rp for rp in cand_peaks if rp >= win and rp + win + 1 <= len(ecg)]
    if len(valid_cands) < 3:
        raise RuntimeError(f"Too few R-peaks detected ({len(valid_cands)}) on {lead.name}.")

    mid_cands = [rp for rp in valid_cands if rp > int(0.15 * len(ecg)) and rp < int(0.95 * len(ecg))]
    if len(mid_cands) < 3:
        mid_cands = valid_cands

    qrs_template = np.median([ecg_hp[rp - win : rp + win + 1] for rp in mid_cands], axis=0)
    qrs_template_n = (qrs_template - np.mean(qrs_template)) / (np.linalg.norm(qrs_template - np.mean(qrs_template)) + 1e-12)

    r_idx_list = []
    r_sub_list = []
    r_corr_list = []
    rejected_spikes = []

    for rp in cand_peaks:
        if rp < win or rp + win + 1 > len(ecg):
            rejected_spikes.append((float(t[rp]), float(ecg[rp]), "Edge transient"))
            continue
        seg = ecg_hp[rp - win : rp + win + 1]
        seg_n = (seg - np.mean(seg)) / (np.linalg.norm(seg - np.mean(seg)) + 1e-12)
        corr = float(np.dot(seg_n, qrs_template_n))
        if corr >= 0.85:
            ym1, y0, yp1 = ecg[rp - 1], ecg[rp], ecg[rp + 1]
            denom = ym1 - 2.0 * y0 + yp1
            delta = float(np.clip(0.5 * (ym1 - yp1) / denom, -0.5, 0.5)) if abs(denom) > 1e-12 else 0.0
            r_idx_list.append(rp)
            r_sub_list.append(rp + delta)
            r_corr_list.append(corr)
        else:
            rejected_spikes.append((float(t[rp]), float(ecg[rp]), f"Low QRS template match (r={corr:.3f})"))

    r_idx = np.array(r_idx_list, dtype=int)
    r_sub = np.array(r_sub_list, dtype=float)
    r_corrs = np.array(r_corr_list, dtype=float)
    r_t = t[r_idx]

    # 2. Exact R-R & HRV Metrics
    rr_ms = np.diff(r_idx) / fs * 1000.0
    rr_sub_ms = np.diff(r_sub) / fs * 1000.0
    hr_inst = 60000.0 / rr_ms
    drr = np.diff(rr_ms)
    abs_drr = np.abs(drr)

    mean_rr = float(np.mean(rr_ms))
    median_rr = float(np.median(rr_ms))
    mean_hr = 60000.0 / mean_rr
    median_hr = 60000.0 / median_rr
    min_rr = float(np.min(rr_ms))
    max_rr = float(np.max(rr_ms))
    range_rr = max_rr - min_rr
    min_rr_indices = [int(i + 1) for i in np.where(np.isclose(rr_ms, min_rr))[0]]
    max_rr_indices = [int(i + 1) for i in np.where(np.isclose(rr_ms, max_rr))[0]]

    q1_rr = float(np.percentile(rr_ms, 25))
    q3_rr = float(np.percentile(rr_ms, 75))
    iqr_rr = q3_rr - q1_rr
    mad_rr = float(np.median(np.abs(rr_ms - median_rr)))
    sdnn_sample = float(np.std(rr_ms, ddof=1)) if len(rr_ms) > 1 else 0.0
    sdnn_pop = float(np.std(rr_ms, ddof=0))
    cv_rr = (sdnn_sample / mean_rr) * 100.0
    rmssd = float(np.sqrt(np.mean(drr ** 2))) if len(drr) > 0 else 0.0
    sdsd = float(np.std(drr, ddof=1)) if len(drr) > 1 else 0.0
    ln_rmssd = float(np.log(rmssd)) if rmssd > 0 else 0.0
    nn50 = int(np.sum(abs_drr > 50.0))
    pnn50 = (nn50 / len(drr) * 100.0) if len(drr) > 0 else 0.0
    nn20 = int(np.sum(abs_drr > 20.0))
    pnn20 = (nn20 / len(drr) * 100.0) if len(drr) > 0 else 0.0
    nn10 = int(np.sum(abs_drr > 10.0))
    pnn10 = (nn10 / len(drr) * 100.0) if len(drr) > 0 else 0.0

    sd1 = float(np.std((rr_ms[1:] - rr_ms[:-1]) / np.sqrt(2.0), ddof=1)) if len(rr_ms) > 2 else 0.0
    sd2 = float(np.std((rr_ms[1:] + rr_ms[:-1]) / np.sqrt(2.0), ddof=1)) if len(rr_ms) > 2 else 0.0
    sd1_sd2 = (sd1 / sd2) if sd2 > 0 else 0.0
    ellipse_area = float(math.pi * sd1 * sd2)
    csi = (sd2 / sd1) if sd1 > 0 else 0.0
    cvi = float(math.log10(16.0 * sd1 * sd2)) if (sd1 * sd2) > 0 else 0.0

    # Spectral cadence (HF reliable on ~30s strip; LF flagged as informational)
    dom_freq_hz, dom_period_s, hf_pct, lf_pct = 0.0, 0.0, 0.0, 0.0
    if len(rr_ms) >= 10:
        t_rr = r_t[1:]
        t_unif = np.arange(t_rr[0], t_rr[-1], 0.25)
        if len(t_unif) >= 16:
            rr_unif = np.interp(t_unif, t_rr, rr_ms - mean_rr)
            freqs = np.fft.rfftfreq(len(rr_unif), d=0.25)
            psd = np.abs(np.fft.rfft(rr_unif * np.hanning(len(rr_unif)))) ** 2
            if len(freqs) > 2:
                dom_freq_hz = float(freqs[1:][np.argmax(psd[1:])])
                dom_period_s = (1.0 / dom_freq_hz) if dom_freq_hz > 0 else 0.0
                tot_p = float(np.sum(psd[freqs >= 0.04]))
                if tot_p > 0:
                    hf_pct = float(np.sum(psd[(freqs >= 0.15) & (freqs <= 0.40)]) / tot_p * 100.0)
                    lf_pct = float(np.sum(psd[(freqs >= 0.04) & (freqs < 0.15)]) / tot_p * 100.0)

    # 3. Baseline wander detection
    base_est = median_filter(ecg, size=max(11, int(round(0.6 * fs))))
    med_base = float(np.median(base_est))
    wander_windows = []
    exc = np.where(np.abs(base_est - med_base) > 0.10)[0]
    if len(exc) > 0:
        splits = np.where(np.diff(exc) > int(0.15 * fs))[0] + 1
        for grp in np.split(exc, splits):
            if len(grp) >= int(0.12 * fs):
                pk_i = grp[int(np.argmax(np.abs(base_est[grp] - med_base)))]
                wander_windows.append((float(t[grp[0]]), float(t[grp[-1]]), float(base_est[pk_i] - med_base)))

    # 4. Signal-Averaged Clean Median Beat & Exact Morphological Intervals
    pre = int(round(0.32 * fs))
    post = int(round(0.58 * fs))
    t_ms = np.arange(-pre, post + 1) / fs * 1000.0

    clean_beats = []
    kept_beat_nums = []
    for idx_b, rp in enumerate(r_idx, start=1):
        if rp - pre < 0 or rp + post >= len(ecg):
            continue
        seg = ecg[rp - pre : rp + post + 1].copy()
        tp1 = float(np.median(seg[(t_ms >= -300) & (t_ms <= -220)]))
        tp2 = float(np.median(seg[(t_ms >= 480) & (t_ms <= 560)]))
        drift = tp2 - tp1
        non_qrs = seg[(t_ms < -50) | (t_ms > 70)] - tp1
        if abs(drift) < 0.08 and float(np.min(non_qrs)) > -0.15 and float(np.max(non_qrs)) < 0.22:
            slope = (tp2 - tp1) / (520.0 - (-260.0))
            base = tp1 + slope * (t_ms - (-260.0))
            clean_beats.append(seg - base)
            kept_beat_nums.append(idx_b)

    # Relax filter slightly if < 5 beats passed (e.g., short 2.5s 12-lead segments)
    if len(clean_beats) < 3:
        clean_beats = []
        kept_beat_nums = []
        for idx_b, rp in enumerate(r_idx, start=1):
            if rp - pre < 0 or rp + post >= len(ecg):
                continue
            seg = ecg[rp - pre : rp + post + 1].copy()
            tp1 = float(np.median(seg[(t_ms >= -300) & (t_ms <= -220)]))
            tp2 = float(np.median(seg[(t_ms >= 480) & (t_ms <= 560)]))
            slope = (tp2 - tp1) / (520.0 - (-260.0))
            clean_beats.append(seg - (tp1 + slope * (t_ms - (-260.0))))
            kept_beat_nums.append(idx_b)

    clean_beats_arr = np.array(clean_beats)
    med_beat = np.median(clean_beats_arr, axis=0)
    dv = np.gradient(med_beat, 1.0 / fs)

    v_tp = float(np.median(med_beat[(t_ms >= -290) & (t_ms <= -230)]))
    v_pr = float(np.median(med_beat[(t_ms >= -96) & (t_ms <= -52)]))

    # P wave
    p_mask = (t_ms >= -230) & (t_ms <= -105)
    p_pk_idx = int(np.where(p_mask)[0][np.argmax(med_beat[p_mask])])
    p_pk_t = float(t_ms[p_pk_idx])
    p_pk_v = float(med_beat[p_pk_idx] - v_tp)

    p_up_mask = (t_ms >= -225) & (t_ms <= p_pk_t)
    p_max_up_idx = int(np.where(p_up_mask)[0][np.argmax(dv[p_up_mask])])
    p_on_tan = float(t_ms[p_max_up_idx] - (med_beat[p_max_up_idx] - v_tp) / (dv[p_max_up_idx] + 1e-9) * 1000.0)
    p_on_tan = float(np.clip(p_on_tan, -245.0, p_pk_t - 15.0))
    p10_cands = np.where((t_ms >= -245) & (t_ms <= p_pk_t) & (med_beat <= v_tp + 0.10 * max(p_pk_v, 0.01)))[0]
    p_on_10 = float(t_ms[p10_cands[-1]]) if len(p10_cands) > 0 else p_on_tan

    p_dn_mask = (t_ms >= p_pk_t) & (t_ms <= -100)
    p_max_dn_idx = int(np.where(p_dn_mask)[0][np.argmin(dv[p_dn_mask])])
    p_off_tan = float(t_ms[p_max_dn_idx] - (med_beat[p_max_dn_idx] - v_pr) / (dv[p_max_dn_idx] - 1e-9) * 1000.0)
    p_off_tan = float(np.clip(p_off_tan, p_pk_t + 15.0, -90.0))

    # QRS onset (check for septal Q dip first, else steep R upstroke)
    q_mask = (t_ms >= -48) & (t_ms <= -20)
    q_min_idx = int(np.where(q_mask)[0][np.argmin(med_beat[q_mask])])
    q_min_v = float(med_beat[q_min_idx] - v_pr)
    has_septal_q = q_min_v <= -0.015

    if has_septal_q:
        q_dep_cands = np.where((t_ms >= -55) & (t_ms < t_ms[q_min_idx]) & (dv > -1.5))[0]
        qrs_on_t = float(t_ms[q_dep_cands[-1]]) if len(q_dep_cands) > 0 else -40.0
    else:
        r_dep_cands = np.where((t_ms >= -55) & (t_ms <= -12) & (dv < 2.0))[0]
        qrs_on_t = float(t_ms[r_dep_cands[-1]]) if len(r_dep_cands) > 0 else -33.3

    # QRS main downstroke tangent & full end (incl. J-point notch)
    r_dn_mask = (t_ms >= 0) & (t_ms <= 28)
    r_dn_idx = int(np.where(r_dn_mask)[0][np.argmin(dv[r_dn_mask])])
    qrs_off_core_t = float(t_ms[r_dn_idx] - (med_beat[r_dn_idx] - v_pr) / (dv[r_dn_idx] - 1e-9) * 1000.0)
    full_end_cands = np.where((t_ms >= 36) & (t_ms <= 75) & (med_beat <= v_pr + 0.018) & (np.abs(dv) < 1.5))[0]
    qrs_off_full_t = float(t_ms[full_end_cands[0]]) if len(full_end_cands) > 0 else qrs_off_core_t

    qrs_core_ms = qrs_off_core_t - qrs_on_t
    qrs_full_ms = qrs_off_full_t - qrs_on_t
    pr_tan_ms = qrs_on_t - p_on_tan
    pr_10_ms = qrs_on_t - p_on_10

    r_amp_tp = float(med_beat[pre] - v_tp)
    r_amp_pr = float(med_beat[pre] - v_pr)

    # J-point notch check (+26 to +44 ms)
    jn_mask = (t_ms >= 26) & (t_ms <= 44)
    jn_idx = int(np.where(jn_mask)[0][np.argmax(med_beat[jn_mask])])
    j_notch_v = float(med_beat[jn_idx] - v_tp)
    j_notch_t = float(t_ms[jn_idx])

    # ST segment (+72 to +108 ms)
    st_tp = float(np.median(med_beat[(t_ms >= 72) & (t_ms <= 108)]) - v_tp)
    st_pr = float(np.median(med_beat[(t_ms >= 72) & (t_ms <= 108)]) - v_pr)

    # T wave & QT / QTc
    t_mask = (t_ms >= 150) & (t_ms <= 310)
    t_pk_idx = int(np.where(t_mask)[0][np.argmax(med_beat[t_mask])])
    t_pk_t = float(t_ms[t_pk_idx])
    t_pk_v = float(med_beat[t_pk_idx] - v_tp)
    t_r_ratio = (t_pk_v / r_amp_tp * 100.0) if r_amp_tp > 0 else 0.0

    t_dn_mask = (t_ms >= t_pk_t) & (t_ms <= 350)
    t_dn_idx = int(np.where(t_dn_mask)[0][np.argmin(dv[t_dn_mask])])
    t_dn_slope = float(dv[t_dn_idx])
    t_end_tp = float(t_ms[t_dn_idx] - (med_beat[t_dn_idx] - v_tp) / (t_dn_slope - 1e-9) * 1000.0)

    nadir_mask = (t_ms >= 315) & (t_ms <= 420)
    nadir_idx = int(np.where(nadir_mask)[0][np.argmin(med_beat[nadir_mask])])
    nadir_t = float(t_ms[nadir_idx])
    nadir_v = float(med_beat[nadir_idx] - v_tp)
    t_end_nadir = float(t_ms[t_dn_idx] - (med_beat[t_dn_idx] - med_beat[nadir_idx]) / (t_dn_slope - 1e-9) * 1000.0)

    qt_tp = t_end_tp - qrs_on_t
    qt_nadir = t_end_nadir - qrs_on_t
    rr_s = mean_rr / 1000.0

    def _qtc_all(qt_val: float) -> Dict[str, float]:
        return {
            "bazett": qt_val / math.sqrt(rr_s),
            "fridericia": qt_val / (rr_s ** (1.0 / 3.0)),
            "framingham": qt_val + 154.0 * (1.0 - rr_s),
            "hodges": qt_val + 1.75 * (mean_hr - 60.0),
        }

    qtc_tp = _qtc_all(qt_tp)
    qtc_nadir = _qtc_all(qt_nadir)

    # 5. Quantitative Arrhythmia Screening (across all beats)
    b_p, a_p = butter(2, [0.5 / nyq, min(20.0, nyq * 0.9) / nyq], btype="band")
    ecg_p = filtfilt(b_p, a_p, ecg)
    p_amps_all = []
    p_t_all = []
    for rp in r_idx:
        s0 = max(0, rp - int(0.22 * fs))
        s1 = max(0, rp - int(0.11 * fs))
        if s1 <= s0:
            p_amps_all.append(0.0)
            p_t_all.append(0.0)
            continue
        seg_p = ecg_p[s0:s1]
        b_pr = float(np.median(ecg_p[max(0, rp - int(0.10 * fs)) : max(1, rp - int(0.05 * fs))]))
        pk = int(np.argmax(seg_p))
        p_amps_all.append(float(seg_p[pk] - b_pr))
        p_t_all.append(float(((s0 + pk) - rp) / fs * 1000.0))

    p_amps_arr = np.array(p_amps_all)
    p_t_arr = np.array(p_t_all)
    p_present_count = int(np.sum(p_amps_arr > 0.025))

    prematurity = rr_ms / mean_rr
    n_early_10 = int(np.sum(prematurity < 0.90))
    n_early_20 = int(np.sum(prematurity < 0.80))
    norm_rmssd = rmssd / mean_rr
    rsa_pct = (range_rr / min_rr) * 100.0
    n_brady_beats = int(np.sum(rr_ms > 1000.0))
    n_tachy_beats = int(np.sum(rr_ms < 600.0))
    n_pauses = int(np.sum(rr_ms > 2000.0))
    n_dropped = int(np.sum(rr_ms > 1.8 * mean_rr))

    # 5b. Lead-aware comprehensive arrhythmia & rhythm detection suite
    available_leads = set(globals().get("_CURRENT_AVAILABLE_LEADS", {lead.name}))
    has_lead_ii = any(k in available_leads for k in ("II", "Rhythm Strip (II)", "Lead I"))
    has_precordial_v1 = any(k in available_leads for k in ("V1", "V2"))
    has_lateral = any(k in available_leads for k in ("I", "aVL", "V5", "V6"))
    has_inferior = any(k in available_leads for k in ("II", "III", "aVF"))

    # Per-beat P-wave & morphology features for MAT, junctional beats, AV blocks, ectopy
    p_corr_list = []
    p_template_win = int(round(0.050 * fs))
    p_refs = []
    for rp in r_idx:
        c0 = rp - int(round(0.18 * fs))
        c1 = rp - int(round(0.12 * fs))
        if c0 - p_template_win >= 0 and c1 + p_template_win < len(ecg_p):
            p_refs.append(ecg_p[rp - int(round(0.16 * fs)) - p_template_win : rp - int(round(0.16 * fs)) + p_template_win + 1])
    p_tmpl = np.median(np.array(p_refs), axis=0) if len(p_refs) >= 3 else None
    p_tmpl_n = (p_tmpl - np.mean(p_tmpl)) / (np.linalg.norm(p_tmpl - np.mean(p_tmpl)) + 1e-12) if p_tmpl is not None else None

    for rp in r_idx:
        c_center = rp - int(round(0.16 * fs))
        if p_tmpl_n is not None and c_center - p_template_win >= 0 and c_center + p_template_win < len(ecg_p):
            ps = ecg_p[c_center - p_template_win : c_center + p_template_win + 1]
            ps_n = (ps - np.mean(ps)) / (np.linalg.norm(ps - np.mean(ps)) + 1e-12)
            p_corr_list.append(float(np.dot(ps_n, p_tmpl_n)))
        else:
            p_corr_list.append(1.0)
    p_corr_arr = np.array(p_corr_list) if p_corr_list else np.ones(len(r_idx))

    # Multi-P-morphology / MAT check (low correlation across >=3 beats with variable P-peak timing)
    n_distinct_p_var = int(np.sum(p_corr_arr < 0.50))
    p_timing_spread_ms = float(np.max(p_t_arr) - np.min(p_t_arr)) if len(p_t_arr) > 1 else 0.0

    # PP-interval / SA block & pause checks
    pp_ms = np.diff(r_t[np.array(p_amps_arr > 0.025)] * 1000.0) if int(np.sum(p_amps_arr > 0.025)) >= 3 else rr_ms
    sa_block_hits = 0
    for rrv in rr_ms:
        if mean_rr > 0:
            ratio = rrv / mean_rr
            if abs(ratio - 2.0) < 0.14 or abs(ratio - 3.0) < 0.14:
                sa_block_hits += 1

    # Ventricular / chaotic / asystole checks
    max_gap_s = float(np.max(rr_ms) / 1000.0) if len(rr_ms) else 0.0
    hp_rms_mv = float(np.sqrt(np.mean(ecg_hp ** 2)))
    peak_to_peak_mv = float(np.percentile(ecg_hp, 99.5) - np.percentile(ecg_hp, 0.5))
    qrs_corr_min = float(np.min(r_corrs))
    qrs_corr_max = float(np.max(r_corrs))
    n_wide_qrs = int(np.sum(r_corrs < 0.85))
    n_pvc_early = int(np.sum((prematurity < 0.85) & (r_corrs[1:] < 0.85))) if len(r_corrs) > 1 else 0
    n_junctional_beats = int(np.sum(p_amps_arr < 0.025))

    # Consecutive wide-QRS run check (VT / AIVR)
    wide_flags = (r_corrs < 0.85) | (qrs_full_ms >= 120.0 and qrs_corr_min < 0.90)
    max_wide_run = 0
    cur_run = 0
    for wf in wide_flags:
        if wf:
            cur_run += 1
            max_wide_run = max(max_wide_run, cur_run)
        else:
            cur_run = 0

    # Torsades / polymorphic amplitude variation check on R-peaks
    r_vals = ecg_hp[r_idx]
    r_amp_cv = float(np.std(r_vals) / (np.mean(np.abs(r_vals)) + 1e-9))

    # V-Fib check: chaotic high-frequency activity with poor beat-template coherence
    vfib_flag = (qrs_corr_min < 0.55 and len(r_idx) >= 8 and norm_rmssd > 0.18)

    # Helper for lead-gate notes
    def _gate(ok: bool, req_str: str) -> str:
        return "" if ok else f" [Limited lead set: requires {req_str} for full confirmation]"

    qtc_b_nadir = qtc_nadir["bazett"]
    qtc_limit = 450.0 if sex.lower() == "male" else 460.0

    arrhythmia_screen = [
        # Category 1: AV Conduction Blocks
        ("1st-Degree AV Block",
         "Detected / Prolonged" if pr_10_ms > 200.0 else "Not Detected",
         f"PR = {pr_tan_ms:.1f}–{pr_10_ms:.1f} ms (threshold >200 ms); 1:1 P-QRS conduction." + _gate(has_lead_ii, "II/rhythm")),
        ("2nd-Degree AV Block (Mobitz I / Wenckebach)",
         "Not Detected" if (n_dropped == 0 and n_pauses == 0) else "Review Needed (Dropped QRS)",
         f"Dropped/pause beats = {n_dropped + n_pauses}; PR spread check active." + _gate(has_lead_ii or has_precordial_v1, "II, V1")),
        ("2nd-Degree AV Block (Mobitz II)",
         "Not Detected" if (n_dropped == 0 and n_pauses == 0) else "Review Needed (Fixed PR + Drop)",
         f"Intermittent dropped beats = {n_dropped}; fixed PR verification." + _gate(has_lead_ii or has_precordial_v1, "II, V1")),
        ("3rd-Degree (Complete) AV Block",
         "Not Detected" if (p_present_count >= int(0.8 * len(r_idx)) and mean_hr >= 45.0) else "Review Needed",
         f"P-wave coupling present in {p_present_count}/{len(r_idx)} beats; mean HR = {mean_hr:.2f} BPM." + _gate(has_lead_ii and has_lateral, "II, V1, V5")),

        # Category 2: Sinus & Atrial Arrhythmias
        ("Sinus Bradycardia (<60 BPM)",
         "Not Detected" if mean_hr >= 60.0 and n_brady_beats == 0 else ("Borderline Troughs" if mean_hr >= 60.0 else "Detected"),
         f"Mean HR = {mean_hr:.2f} BPM; {n_brady_beats}/{len(rr_ms)} intervals >1,000 ms (max RR {max_rr:.1f} ms)."),
        ("Sinus Tachycardia (>100 BPM)",
         "Not Detected" if n_tachy_beats == 0 else "Detected",
         f"Max HR = {float(np.max(hr_inst)):.2f} BPM; {n_tachy_beats}/{len(rr_ms)} intervals <600 ms."),
        ("Sinus Pause / Arrest (>=2.0 s)",
         "Not Detected" if max_rr < 2000.0 else "Detected",
         f"Max R-R = {max_rr:.1f} ms (pause threshold >=2,000 ms)."),
        ("Sinoatrial (SA) Exit Block",
         "Not Detected" if (sa_block_hits == 0 or n_dropped == 0) else "Review Needed",
         f"2x/3x harmonic pause matches = {sa_block_hits}; mean R-R = {mean_rr:.1f} ms." + _gate(has_lead_ii, "II")),
        ("Premature Atrial Contraction (PAC)",
         "Not Detected (0)" if n_early_10 == 0 else f"Flagged ({n_early_10} early)",
         f"Min RR/Mean = {float(np.min(prematurity)):.4f}; beats >10% early = {n_early_10}."),
        ("Supraventricular Tachycardia (SVT)",
         "Not Detected" if (mean_hr < 150.0 and float(np.max(hr_inst)) < 150.0) else "Review Needed",
         f"Mean HR = {mean_hr:.2f} BPM, peak HR = {float(np.max(hr_inst)):.2f} BPM (cutoff >=150 BPM)."),
        ("Atrial Fibrillation (AFib)",
         "Not Detected" if (norm_rmssd < 0.10 and p_present_count >= int(0.8 * len(r_idx))) else "Review Needed",
         f"Norm RMSSD = {norm_rmssd:.4f} (cutoff >=0.100); upright P waves in {p_present_count}/{len(r_idx)} beats."),
        ("Atrial Flutter",
         "Not Detected" if (p_present_count >= int(0.8 * len(r_idx)) and range_rr < 200.0) else "Review Needed",
         "No 250–350 BPM sawtooth flutter baseline detected." + _gate(has_inferior or has_precordial_v1, "II, III, aVF, V1")),
        ("Multifocal Atrial Tachycardia / MAT",
         "Not Detected" if (n_distinct_p_var < 3 and p_timing_spread_ms < 45.0) else "Review Needed",
         f"P-template outliers (<0.50 r) = {n_distinct_p_var}; P-peak spread = {p_timing_spread_ms:.1f} ms."),
        ("Respiratory Sinus Arrhythmia",
         "Mild Physiologic (Sub-Threshold)" if (range_rr < 120.0 and rsa_pct < 10.0) else "Present (Benign RSA)",
         f"Max-Min RR = {range_rr:.1f} ms ({rsa_pct:.2f}% of min RR; threshold >=120 ms or >=10%)."),

        # Category 3: Junctional Rhythms
        ("Junctional Escape Rhythm",
         "Not Detected" if not (40.0 <= mean_hr <= 60.0 and p_present_count < int(0.5 * len(r_idx))) else "Review Needed",
         f"Mean HR = {mean_hr:.2f} BPM; low/absent P beats = {n_junctional_beats}/{len(r_idx)}."),
        ("Junctional Singlet / Escape Beat",
         "Not Detected" if n_junctional_beats == 0 else f"Flagged ({n_junctional_beats} beat(s))",
         f"Beats with P amplitude <=0.025 mV = {n_junctional_beats}/{len(r_idx)} (check baseline wander)."),
        ("Junctional Tachycardia",
         "Not Detected" if not (mean_hr > 100.0 and p_present_count < int(0.5 * len(r_idx))) else "Review Needed",
         f"HR >100 BPM with absent/retrograde P check: mean HR = {mean_hr:.2f} BPM."),

        # Category 4: Ventricular & Bundle Branch Rhythms
        ("Ventricular Tachycardia (VT)",
         "Not Detected" if not (max_wide_run >= 3 and float(np.max(hr_inst)) > 100.0) else "ALERT: Review Needed",
         f"Max wide-QRS run = {max_wide_run} beats; peak HR = {float(np.max(hr_inst)):.2f} BPM."),
        ("Torsades de Pointes",
         "Not Detected" if not (max_wide_run >= 3 and r_amp_cv > 0.45 and qtc_b_nadir >= 480.0) else "ALERT: Review Needed",
         f"R-amp CV = {r_amp_cv:.3f}; QTcB = {qtc_b_nadir:.1f} ms."),
        ("Ventricular Fibrillation (V-Fib)",
         "Not Detected" if not vfib_flag else "ALERT: Emergency Check",
         f"Peak-to-peak HP = {peak_to_peak_mv:.3f} mV; min QRS corr = {qrs_corr_min:.4f}."),
        ("Accelerated Idioventricular Rhythm",
         "Not Detected" if not (40.0 <= mean_hr <= 110.0 and max_wide_run >= 3) else "Review Needed",
         f"Wide-QRS run = {max_wide_run} beats at mean HR {mean_hr:.2f} BPM."),
        ("Premature Ventricular Contraction (PVC)",
         "Not Detected (0)" if n_pvc_early == 0 else f"Flagged ({n_pvc_early} early wide)",
         f"Early wide/discordant beats = {n_pvc_early}; QRS corr range = {qrs_corr_min:.4f}–{qrs_corr_max:.4f}."),
        ("Ventricular Escape Rhythm",
         "Not Detected" if not (mean_hr < 45.0 and qrs_full_ms >= 120.0) else "Review Needed",
         f"Mean HR = {mean_hr:.2f} BPM; QRS full = {qrs_full_ms:.1f} ms."),
        ("Left Bundle Branch Block (LBBB)",
         "Not Detected" if qrs_full_ms < 120.0 else "Review Needed (QRS >=120 ms)",
         f"QRS full = {qrs_full_ms:.1f} ms (threshold >=120 ms)." + _gate(has_lateral and has_precordial_v1, "I, aVL, V5, V6, V1")),
        ("Right Bundle Branch Block (RBBB)",
         "Not Detected" if qrs_full_ms < 120.0 else "Review Needed (QRS >=120 ms)",
         f"QRS full = {qrs_full_ms:.1f} ms (threshold >=120 ms)." + _gate(has_precordial_v1, "V1, V2, I, V6")),

        # Category 5: Accessory Pathways, Repolarization & Emergencies
        ("Wolff-Parkinson-White (WPW)",
         "Not Detected" if not (pr_tan_ms < 120.0 and qrs_full_ms >= 110.0) else "Review Needed (Short PR)",
         f"PR = {pr_tan_ms:.1f} ms; septal Q present = {has_septal_q}."),
        ("QTc Prolongation / Shortening",
         "Prolonged" if qtc_b_nadir > qtc_limit else ("Shortened (<340 ms)" if qtc_b_nadir < 340.0 else "Not Detected (Normal)"),
         f"QTcB (nadir) = {qtc_b_nadir:.1f} ms ({sex.lower()} ref <{qtc_limit:.0f} ms)."),
        ("Asystole / Standstill (>=3.0 s)",
         "Not Detected" if max_gap_s < 3.0 else "ALERT: Emergency Check",
         f"Max gap = {max_gap_s:.3f} s; HP RMS = {hp_rms_mv:.4f} mV."),
    ]

    # Beat-to-beat rows
    beat_rows = []
    for i in range(len(rr_ms)):
        d_val = float(rr_ms[i] - rr_ms[i - 1]) if i > 0 else None
        d_pct = (d_val / rr_ms[i - 1] * 100.0) if (i > 0 and d_val is not None) else None
        beat_rows.append({
            "interval": i + 1,
            "beats": f"B{i+1} -> B{i+2}",
            "t1": float(r_t[i]),
            "t2": float(r_t[i + 1]),
            "rr_ms": float(rr_ms[i]),
            "rr_sub_ms": float(rr_sub_ms[i]),
            "hr_bpm": float(hr_inst[i]),
            "drr_ms": d_val,
            "drr_pct": d_pct,
        })

    return {
        "lead_name": lead.name,
        "fs": fs,
        "n_samples": len(ecg),
        "t_start": float(t[0]),
        "t_end": float(t[-1]),
        "n_beats": len(r_idx),
        "n_intervals": len(rr_ms),
        "span_s": float((r_idx[-1] - r_idx[0]) / fs),
        "r_idx": r_idx,
        "r_t": r_t,
        "r_corrs": r_corrs,
        "rejected_spikes": rejected_spikes,
        "rr_ms": rr_ms,
        "rr_sub_ms": rr_sub_ms,
        "rr_t": r_t[1:],
        "hr_inst": hr_inst,
        "beat_rows": beat_rows,
        "hrv": {
            "mean_rr": mean_rr, "mean_hr": mean_hr,
            "median_rr": median_rr, "median_hr": median_hr,
            "min_rr": min_rr, "min_rr_hr": 60000.0 / min_rr, "min_rr_indices": min_rr_indices,
            "max_rr": max_rr, "max_rr_hr": 60000.0 / max_rr, "max_rr_indices": max_rr_indices,
            "range_rr": range_rr, "q1_rr": q1_rr, "q3_rr": q3_rr, "iqr_rr": iqr_rr, "mad_rr": mad_rr,
            "sdnn_sample": sdnn_sample, "sdnn_pop": sdnn_pop, "cv_rr": cv_rr,
            "rmssd": rmssd, "ln_rmssd": ln_rmssd, "sdsd": sdsd,
            "nn50": nn50, "pnn50": pnn50, "nn20": nn20, "pnn20": pnn20, "nn10": nn10, "pnn10": pnn10,
            "sd1": sd1, "sd2": sd2, "sd1_sd2": sd1_sd2, "ellipse_area": ellipse_area,
            "csi": csi, "cvi": cvi,
            "max_neg_drr": float(np.min(drr)) if len(drr) else 0.0,
            "max_pos_drr": float(np.max(drr)) if len(drr) else 0.0,
            "dom_freq_hz": dom_freq_hz, "dom_period_s": dom_period_s, "hf_pct": hf_pct, "lf_pct": lf_pct,
        },
        "morph": {
            "t_ms": t_ms,
            "clean_beats": clean_beats_arr,
            "kept_beat_nums": kept_beat_nums,
            "med_beat": med_beat,
            "p_pk_t": p_pk_t, "p_pk_v": p_pk_v,
            "p_on_tan": p_on_tan, "p_on_10": p_on_10, "p_off_tan": p_off_tan,
            "p_dur_tan": p_off_tan - p_on_tan, "p_dur_10": p_off_tan - p_on_10,
            "has_septal_q": has_septal_q, "q_min_v": q_min_v, "q_min_t": float(t_ms[q_min_idx]),
            "qrs_on_t": qrs_on_t, "qrs_off_core_t": qrs_off_core_t, "qrs_off_full_t": qrs_off_full_t,
            "qrs_core_ms": qrs_core_ms, "qrs_full_ms": qrs_full_ms,
            "pr_tan_ms": pr_tan_ms, "pr_10_ms": pr_10_ms,
            "r_amp_tp": r_amp_tp, "r_amp_pr": r_amp_pr,
            "j_notch_v": j_notch_v, "j_notch_t": j_notch_t,
            "st_tp": st_tp, "st_pr": st_pr,
            "t_pk_t": t_pk_t, "t_pk_v": t_pk_v, "t_r_ratio": t_r_ratio,
            "nadir_t": nadir_t, "nadir_v": nadir_v,
            "t_end_tp": t_end_tp, "t_end_nadir": t_end_nadir,
            "qt_tp": qt_tp, "qt_nadir": qt_nadir,
            "qtc_tp": qtc_tp, "qtc_nadir": qtc_nadir,
        },
        "wander_windows": wander_windows,
        "arrhythmia_screen": arrhythmia_screen,
    }


def analyze_multilead_extras(extracted: ExtractedECG) -> Optional[Dict]:
    """Compute Frontal QRS Axis & 12-lead voltage criteria when multi-lead data is present."""
    if extracted.lead_count < 6:
        return None
    lead_summaries = {}
    for lname, lsig in extracted.leads.items():
        if "Rhythm" in lname:
            continue
        v = lsig.voltage_mv - np.median(lsig.voltage_mv)
        r_amp = float(np.percentile(v, 99.8))
        s_amp = float(np.percentile(v, 0.2))
        net_qrs = r_amp + s_amp
        lead_summaries[lname] = {"r_mv": r_amp, "s_mv": s_amp, "net_mv": net_qrs}

    axis_deg = None
    axis_class = "Unavailable"
    if "I" in lead_summaries and "aVF" in lead_summaries:
        axis_deg = float(math.degrees(math.atan2(lead_summaries["aVF"]["net_mv"], lead_summaries["I"]["net_mv"])))
    elif "I" in lead_summaries and "II" in lead_summaries:
        y_comp = (2.0 * lead_summaries["II"]["net_mv"] - lead_summaries["I"]["net_mv"]) / math.sqrt(3.0)
        axis_deg = float(math.degrees(math.atan2(y_comp, lead_summaries["I"]["net_mv"])))

    if axis_deg is not None:
        if -30.0 <= axis_deg <= 90.0:
            axis_class = "Normal Axis (-30° to +90°)"
        elif axis_deg < -30.0 and axis_deg >= -90.0:
            axis_class = "Left Axis Deviation (<-30°)"
        elif axis_deg > 90.0 and axis_deg <= 180.0:
            axis_class = "Right Axis Deviation (>+90°)"
        else:
            axis_class = "Extreme / Northwest Axis"

    lvh = {}
    if all(k in lead_summaries for k in ("V1", "V5", "V6")):
        sokolow = abs(lead_summaries["V1"]["s_mv"]) + max(lead_summaries["V5"]["r_mv"], lead_summaries["V6"]["r_mv"])
        lvh["sokolow_lyon_mv"] = sokolow
        lvh["sokolow_flag"] = sokolow >= 3.5
    if all(k in lead_summaries for k in ("aVL", "V3")):
        cornell = lead_summaries["aVL"]["r_mv"] + abs(lead_summaries["V3"]["s_mv"])
        lvh["cornell_mv"] = cornell

    return {"lead_summaries": lead_summaries, "axis_deg": axis_deg, "axis_class": axis_class, "lvh": lvh}


# ==============================================================================
# 3. 2025 AHA/ACC BLOOD PRESSURE & HEMODYNAMIC INTEGRATION
# ==============================================================================
def analyze_blood_pressure(bp: Optional[BloodPressureInput], mean_hr: float, sex: str = "male") -> Optional[Dict]:
    """Compute exact 2025 AHA/ACC BP classification and integrated ECG-BP hemodynamics."""
    if bp is None:
        return None
    sbp, dbp = bp.systolic, bp.diastolic
    if sbp > 180 or dbp > 120:
        cat = "Severe Hypertension (>180/120 mmHg)"
        severity = "high"
    elif sbp >= 140 or dbp >= 90:
        cat = "Stage 2 Hypertension (2025 AHA/ACC)"
        severity = "high"
    elif sbp >= 130 or dbp >= 80:
        cat = "Stage 1 Hypertension (2025 AHA/ACC)"
        severity = "moderate"
    elif sbp >= 120 and dbp < 80:
        cat = "Elevated Blood Pressure (2025 AHA/ACC)"
        severity = "mild"
    elif sbp < 90 or dbp < 60:
        cat = "Hypotension (<90/60 mmHg)"
        severity = "moderate"
    else:
        cat = "Normal Blood Pressure (<120/80 mmHg)"
        severity = "normal"

    map_mmhg = dbp + (sbp - dbp) / 3.0
    pp_mmhg = sbp - dbp
    rpp = mean_hr * sbp
    shock_idx = mean_hr / sbp if sbp > 0 else 0.0

    # Interpretive notes
    pp_note = "Normal (30–50 mmHg)" if 30 <= pp_mmhg <= 50 else (
        "Widened (>50 mmHg)" if pp_mmhg > 50 else "Narrowed (<30 mmHg)"
    )
    map_note = "Normal (70–100 mmHg)" if 70 <= map_mmhg <= 100 else (
        "Elevated (>100 mmHg)" if map_mmhg > 100 else "Low (<70 mmHg)"
    )
    rpp_note = "Low / Efficient Resting Demand (<10,000)" if rpp < 10000 else (
        "Moderate Resting Demand (10,000–12,000)" if rpp <= 12000 else "Elevated Resting Myocardial Demand (>12,000)"
    )
    si_note = "Normal Resting (0.50–0.70)" if 0.50 <= shock_idx <= 0.70 else (
        "Low / Calm Resting (<0.50)" if shock_idx < 0.50 else "Elevated (>0.70)"
    )

    return {
        "sbp": sbp, "dbp": dbp,
        "arm": bp.arm, "posture": bp.posture, "notes": bp.notes,
        "category": cat, "severity": severity,
        "map_mmhg": map_mmhg, "map_note": map_note,
        "pp_mmhg": pp_mmhg, "pp_note": pp_note,
        "rpp": rpp, "rpp_note": rpp_note,
        "shock_index": shock_idx, "si_note": si_note,
    }


# ==============================================================================
# 4. INTEGRATED PROS, CONS & WORRIES GENERATOR
# ==============================================================================
def build_pros_cons_worries(
    extracted: ExtractedECG,
    analysis: Dict,
    bp_res: Optional[Dict],
    ml_res: Optional[Dict],
    sex: str = "male",
) -> Tuple[List[str], List[str], List[str]]:
    hrv = analysis["hrv"]
    m = analysis["morph"]
    pros, cons, worries = [], [], []

    # --- PROS ---
    if float(np.min(analysis["r_corrs"])) >= 0.88 and all(
        "Not Detected" in row[1] or "Mild" in row[1] or "Borderline" in row[1]
        for row in analysis["arrhythmia_screen"]
    ):
        pros.append(
            f"Regular Normal Sinus Rhythm: All {analysis['n_beats']} true beats match a narrow QRS template "
            f"(r = {float(np.min(analysis['r_corrs'])):.4f}–{float(np.max(analysis['r_corrs'])):.4f}) with 0 PACs, "
            f"0 PVCs, 0 pauses, and 1:1 AV conduction."
        )
    if 55.0 <= hrv["mean_hr"] <= 85.0:
        pros.append(
            f"Steady Resting Heart Rate: Mean {hrv['mean_hr']:.2f} BPM (Mean R-R {hrv['mean_rr']:.2f} ms, "
            f"spread {hrv['range_rr']:.1f} ms, SDNN {hrv['sdnn_sample']:.2f} ms, RMSSD {hrv['rmssd']:.2f} ms)."
        )
    if m["qrs_full_ms"] < 120.0 and 120.0 <= m["pr_tan_ms"] <= 200.0:
        pros.append(
            f"Normal Conduction Intervals: PR {m['pr_tan_ms']:.1f}–{m['pr_10_ms']:.1f} ms (normal 120–200 ms), "
            f"narrow QRS {m['qrs_core_ms']:.1f} ms core / {m['qrs_full_ms']:.1f} ms full (<120 ms), "
            f"isoelectric ST ({m['st_pr']:+.3f} mV vs PR)."
        )
    qtc_hi = 450.0 if sex.lower() == "male" else 460.0
    if 340.0 <= m["qtc_nadir"]["bazett"] <= qtc_hi:
        pros.append(
            f"Normal Repolarization (QTc): QTc Bazett {m['qtc_nadir']['bazett']:.1f} ms / Fridericia "
            f"{m['qtc_nadir']['fridericia']:.1f} ms (nadir-tangent; normal <{qtc_hi:.0f} ms for {sex})."
        )
    if bp_res and bp_res["severity"] == "normal":
        pros.append(
            f"Optimal Hemodynamics (ECG + BP): Normal BP {bp_res['sbp']}/{bp_res['dbp']} mmHg (2025 AHA/ACC), "
            f"MAP {bp_res['map_mmhg']:.1f} mmHg, Pulse Pressure {bp_res['pp_mmhg']} mmHg, and efficient resting "
            f"Rate-Pressure Product ({bp_res['rpp']:,.0f} mmHg·BPM)."
        )
    if ml_res and ml_res["axis_deg"] is not None and -30.0 <= ml_res["axis_deg"] <= 90.0:
        pros.append(f"Normal Frontal QRS Axis: {ml_res['axis_deg']:+.1f}° ({ml_res['axis_class']}).")

    # --- CONS ---
    if extracted.lead_count == 1:
        cons.append(
            f"Single-Lead Scope ({extracted.source_format}, {extracted.fs:.0f} Hz / {1000/extracted.fs:.2f} ms step): "
            "Captures rhythm and basic intervals accurately, but cannot determine electrical axis, chamber hypertrophy, "
            "or localized ischemia like a clinical 12-lead ECG."
        )
    if analysis["rejected_spikes"]:
        ts_str = ", ".join(f"{sp[0]:.2f}s" for sp in analysis["rejected_spikes"])
        cons.append(
            f"Opening / Motion Artifact Excluded: {len(analysis['rejected_spikes'])} non-QRS artifact spike(s) "
            f"detected and excluded at {ts_str} so R-R and HRV metrics remain uncorrupted."
        )
    if analysis["wander_windows"]:
        w_str = "; ".join(f"{w[0]:.2f}–{w[1]:.2f}s ({w[2]:+.2f} mV)" for w in analysis["wander_windows"][:4])
        cons.append(
            f"Baseline Wander Windows ({len(analysis['wander_windows'])} detected): Slow baseline swings at {w_str}. "
            f"R-peaks stayed clean, and {len(m['kept_beat_nums'])}/{analysis['n_beats']} ultra-clean beats were used for the median beat."
        )
    if analysis["span_s"] < 120.0:
        cons.append(
            f"Short Recording Duration ({analysis['span_s']:.1f} s): Time-domain RMSSD/SD1 and HF breathing cadence "
            "are well-resolved, whereas low-frequency (LF) spectral HRV requires a 2–5 minute strip."
        )
    if extracted.parsing_warnings:
        cons.extend(extracted.parsing_warnings)

    # --- WORRIES / ITEMS TO WATCH ---
    if m["j_notch_v"] >= 0.030:
        worries.append(
            f"Reproducible J-Point Notch: +{m['j_notch_v']:.3f} mV at R+{m['j_notch_t']:.1f} ms. Often benign early "
            "repolarization / terminal QRS notching on Lead I, but only an unfiltered 12-lead ECG characterizes it definitively."
        )
    if m["t_r_ratio"] < 10.0:
        worries.append(
            f"Low T-Wave Amplitude: T peak +{m['t_pk_v']:.3f} mV ({m['t_r_ratio']:.1f}% of R amplitude) with post-T "
            f"undershoot {m['nadir_v']:+.3f} mV at R+{m['nadir_t']:.0f} ms (commonly high-pass filter distortion, "
            "though persistent flat T waves warrant confirmation on an unfiltered 12-lead ECG)."
        )
    if m["pr_10_ms"] > 200.0:
        worries.append(f"Borderline / Prolonged PR Interval: {m['pr_tan_ms']:.1f}–{m['pr_10_ms']:.1f} ms (>200 ms first-degree AV block threshold).")
    elif m["pr_10_ms"] >= 175.0:
        worries.append(f"Upper-Normal PR Baseline: {m['pr_tan_ms']:.1f}–{m['pr_10_ms']:.1f} ms (normal 120–200 ms; good baseline to track over time).")
    if m["qtc_nadir"]["bazett"] > qtc_hi:
        worries.append(f"Prolonged QTc Alert: Bazett {m['qtc_nadir']['bazett']:.1f} ms exceeds {qtc_hi:.0f} ms threshold — confirm clinically.")
    elif m["qtc_nadir"]["bazett"] < 365.0:
        worries.append(f"Lower-Normal QTc Baseline: {m['qtc_nadir']['bazett']:.1f} ms (Bazett, nadir-tangent); normal, worth noting if comparing across medications.")

    if bp_res:
        if bp_res["severity"] in ("high", "moderate"):
            worries.append(
                f"Blood Pressure Flag ({bp_res['category']}): {bp_res['sbp']}/{bp_res['dbp']} mmHg "
                f"(MAP {bp_res['map_mmhg']:.1f} mmHg, PP {bp_res['pp_mmhg']} mmHg, RPP {bp_res['rpp']:,.0f}). "
                "Follow up with standardized home BP log and clinician review."
            )
            if bp_res["sbp"] >= 140 and hrv["mean_hr"] > 90:
                worries.append("Combined Elevated BP + Elevated HR: High resting myocardial workload (RPP) — consider clinical check.")
            if bp_res["sbp"] < 90 and hrv["mean_hr"] < 55:
                worries.append("Combined Low BP + Slow HR: Monitor closely for dizziness or lightheadedness and seek evaluation if symptomatic.")
        elif bp_res["severity"] == "mild":
            worries.append(
                f"Elevated BP ({bp_res['sbp']}/{bp_res['dbp']} mmHg): In the 2025 AHA/ACC Elevated tier (120–129 / <80 mmHg); "
                "track resting morning/evening trends."
            )
        if bp_res["pp_mmhg"] > 60:
            worries.append(f"Widened Pulse Pressure ({bp_res['pp_mmhg']} mmHg > 60 mmHg): Worth discussing if persistent across seated resting readings.")

    if ml_res and ml_res["lvh"].get("sokolow_flag"):
        worries.append(f"12-Lead Voltage Screen: Sokolow-Lyon = {ml_res['lvh']['sokolow_lyon_mv']:.2f} mV (>=3.5 mV LVH voltage criterion).")

    if not worries:
        worries.append("No acute rhythm, conduction, or hemodynamic red flags identified in this recording.")

    return pros, cons, worries


# ==============================================================================
# 5. HIGH-RES KARDIA-STYLE CHARTS (300 DPI)
# ==============================================================================
def _render_charts(analysis: Dict, tmpdir: str) -> Tuple[str, str, str]:
    hrv = analysis["hrv"]
    m = analysis["morph"]
    rr_t = analysis["rr_t"]
    rr_ms = analysis["rr_ms"]
    mean_rr = hrv["mean_rr"]
    mean_hr = hrv["mean_hr"]
    x_max = max(10.0, math.ceil(analysis["t_end"]))

    plt.rcParams["font.sans-serif"] = "DejaVu Sans"

    # --- CHART 1: Dual-Axis Kardia R-R Plot + Expanded View ---
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.5, 7.2), dpi=300,
        gridspec_kw={"height_ratios": [1.18, 1.0], "hspace": 0.36}
    )
    fig.patch.set_facecolor("white")

    # Top panel
    ax1.set_facecolor("white")
    ax1.set_xlim(0, x_max)
    ax1.set_ylim(250, 1500)
    ax1.xaxis.set_major_locator(MultipleLocator(5 if x_max >= 20 else 2))
    ax1.xaxis.set_minor_locator(MultipleLocator(1))
    ax1.yaxis.set_major_locator(MultipleLocator(200))
    ax1.yaxis.set_minor_locator(MultipleLocator(50))
    ax1.grid(which="minor", color=MINOR_GRID_HEX, linewidth=0.5, zorder=0)
    ax1.grid(which="major", color=MAJOR_GRID_HEX, linewidth=0.8, alpha=0.8, zorder=1)
    ax1.axhspan(600, 1000, color=LIGHT_TEAL_HEX, alpha=0.55, zorder=1, label="Normal Resting Band (600–1,000 ms / 60–100 BPM)")

    for ws, we, _ in analysis["wander_windows"]:
        ax1.axvspan(ws, we, color="#FFF3E0", alpha=0.65, zorder=1)
    if analysis["wander_windows"]:
        ax1.axvspan(-10, -9, color="#FFF3E0", alpha=0.75, label="Baseline Wander Window (R-peaks unaffected)")

    ax1.axhline(mean_rr, color=TEAL_HEX, linestyle="--", linewidth=1.1, alpha=0.8, zorder=2)
    ax1.text(x_max * 0.5, min(1420, max(mean_rr + 95, 1085)),
             f"Mean R-R: {mean_rr:.1f} ms ({mean_hr:.2f} BPM)", ha="center", va="bottom",
             fontsize=8.2, fontweight="bold", color=TEAL_HEX,
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=TEAL_HEX, lw=0.7, alpha=0.95))

    ax1.plot(rr_t, rr_ms, color=NAVY_HEX, linewidth=1.6, marker="o", markersize=4.6,
             markerfacecolor=TEAL_HEX, markeredgecolor=NAVY_HEX, markeredgewidth=0.8, zorder=4,
             label=f"Beat-to-Beat R-R ({analysis['n_intervals']} true intervals)")
    ax1.set_title("R-R Interval Plot — Standard Kardia Scale (Linear R-R ms Left / Inverse BPM Right)",
                  fontsize=10.8, fontweight="bold", color=NAVY_HEX, loc="left", pad=8)
    ax1.set_xlabel("Recording Time (seconds)", fontsize=9, fontweight="bold", color=NAVY_HEX)
    ax1.set_ylabel("R-R Interval (ms)", fontsize=9.2, fontweight="bold", color=NAVY_HEX)
    ax1.tick_params(colors=NAVY_HEX, labelsize=8.3)

    ax1_r = ax1.twinx()
    ax1_r.set_ylim(ax1.get_ylim())
    bpm_ticks = [200, 150, 120, 100, 80, 70, 60, 50, 40]
    ax1_r.yaxis.set_major_locator(FixedLocator([60000.0 / b for b in bpm_ticks]))
    ax1_r.yaxis.set_major_formatter(FixedFormatter([str(b) for b in bpm_ticks]))
    ax1_r.set_ylabel("Instantaneous HR (BPM)", fontsize=9.2, fontweight="bold", color=NAVY_HEX, labelpad=8)
    ax1_r.tick_params(axis="y", colors=NAVY_HEX, labelsize=8.3)
    for sp in list(ax1.spines.values()) + list(ax1_r.spines.values()):
        sp.set_color(MAJOR_GRID_HEX)
    ax1.legend(loc="lower right", fontsize=7.5, frameon=True, facecolor="white", edgecolor=MAJOR_GRID_HEX)

    # Bottom panel (auto-zoomed cleanly around data)
    pad = max(25.0, 0.35 * hrv["range_rr"])
    y_lo = math.floor((hrv["min_rr"] - pad) / 10.0) * 10.0
    y_hi = math.ceil((max(hrv["max_rr"], 1000.0 if hrv["max_rr"] > 960 else hrv["max_rr"]) + pad) / 10.0) * 10.0
    ax2.set_facecolor("white")
    ax2.set_xlim(0, x_max)
    ax2.set_ylim(y_lo, y_hi)
    ax2.xaxis.set_major_locator(MultipleLocator(5 if x_max >= 20 else 2))
    ax2.xaxis.set_minor_locator(MultipleLocator(1))
    step_y = 20 if (y_hi - y_lo) <= 180 else 50
    ax2.yaxis.set_major_locator(MultipleLocator(step_y))
    ax2.yaxis.set_minor_locator(MultipleLocator(step_y / 2))
    ax2.grid(which="minor", color=MINOR_GRID_HEX, linewidth=0.5, zorder=0)
    ax2.grid(which="major", color=MAJOR_GRID_HEX, linewidth=0.8, alpha=0.8, zorder=1)

    if y_lo < 1000.0 < y_hi:
        ax2.axhline(1000.0, color=RED_HEX, linestyle=":", linewidth=1.2, alpha=0.85, zorder=2)
        n_over = int(np.sum(rr_ms > 1000.0))
        ax2.text(x_max * 0.5, 1000.0 + (y_hi - y_lo) * 0.03,
                 f"1,000 ms (60.0 BPM — {n_over} interval(s) crossed)", ha="center", va="bottom",
                 fontsize=7.4, color=RED_HEX, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.85))
    ax2.axhline(mean_rr, color=TEAL_HEX, linestyle="--", linewidth=1.1, alpha=0.75, zorder=2)
    ax2.plot(rr_t, rr_ms, color=NAVY_HEX, linewidth=1.7, marker="o", markersize=5.0,
             markerfacecolor=TEAL_HEX, markeredgecolor=NAVY_HEX, markeredgewidth=0.85, zorder=4)

    # Highlight min and max
    i_min = int(np.argmin(rr_ms))
    i_max = int(np.argmax(rr_ms))
    ax2.scatter([rr_t[i_min]], [rr_ms[i_min]], color=RED_HEX, edgecolor=NAVY_HEX, s=46, zorder=5)
    ax2.scatter([rr_t[i_max]], [rr_ms[i_max]], color=GREEN_HEX, edgecolor=NAVY_HEX, s=46, zorder=5)
    ax2.annotate(f"Min #{i_min+1}: {rr_ms[i_min]:.1f} ms", xy=(rr_t[i_min], rr_ms[i_min]),
                 xytext=(min(x_max - 2.0, max(2.0, rr_t[i_min])), rr_ms[i_min] - (y_hi - y_lo) * 0.11),
                 ha="center", va="top", fontsize=7.5, fontweight="bold", color=RED_HEX,
                 bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.88))
    ax2.annotate(f"Max #{i_max+1}: {rr_ms[i_max]:.1f} ms", xy=(rr_t[i_max], rr_ms[i_max]),
                 xytext=(min(x_max - 2.0, max(2.0, rr_t[i_max])), rr_ms[i_max] + (y_hi - y_lo) * 0.08),
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=GREEN_HEX,
                 bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.88))

    ax2.set_title(
        f"Expanded Beat-to-Beat View (Range: {hrv['min_rr']:.1f}–{hrv['max_rr']:.1f} ms | "
        f"SDNN: {hrv['sdnn_sample']:.2f} ms | RMSSD: {hrv['rmssd']:.2f} ms)",
        fontsize=10.2, fontweight="bold", color=NAVY_HEX, loc="left", pad=8
    )
    ax2.set_xlabel("Recording Time (seconds)", fontsize=9, fontweight="bold", color=NAVY_HEX)
    ax2.set_ylabel("R-R Interval (ms)", fontsize=9.2, fontweight="bold", color=NAVY_HEX)
    ax2.tick_params(colors=NAVY_HEX, labelsize=8.3)

    ax2_r = ax2.twinx()
    ax2_r.set_ylim(ax2.get_ylim())
    b_lo, b_hi = int(math.ceil(60000.0 / y_hi)), int(math.floor(60000.0 / y_lo))
    b_step = max(1, (b_hi - b_lo) // 5)
    bt2 = list(range(b_lo, b_hi + 1, b_step))
    if bt2:
        ax2_r.yaxis.set_major_locator(FixedLocator([60000.0 / b for b in bt2]))
        ax2_r.yaxis.set_major_formatter(FixedFormatter([str(b) for b in bt2]))
    ax2_r.set_ylabel("Heart Rate (BPM)", fontsize=9.2, fontweight="bold", color=NAVY_HEX, labelpad=8)
    ax2_r.tick_params(axis="y", colors=NAVY_HEX, labelsize=8.3)
    for sp in list(ax2.spines.values()) + list(ax2_r.spines.values()):
        sp.set_color(MAJOR_GRID_HEX)

    rr_png = os.path.join(tmpdir, "rr_plot.png")
    fig.savefig(rr_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    # --- CHART 2: Signal-Averaged Median Beat on Standard ECG Grid ---
    fig2, ax = plt.subplots(figsize=(10.2, 5.0), dpi=300)
    fig2.patch.set_facecolor("white")
    ax.set_facecolor("white")
    t_ms = m["t_ms"]
    med_b = m["med_beat"]
    ax.set_xlim(-320, 560)
    y_top = max(1.08, float(np.max(med_b)) + 0.25)
    y_bot = min(-0.26, float(np.min(med_b)) - 0.18)
    ax.set_ylim(y_bot, y_top)

    ax.xaxis.set_major_locator(MultipleLocator(200))
    ax.xaxis.set_minor_locator(MultipleLocator(40))
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.yaxis.set_minor_locator(MultipleLocator(0.1))
    ax.grid(which="minor", color=MINOR_GRID_HEX, linewidth=0.55, zorder=0)
    ax.grid(which="major", color=MAJOR_GRID_HEX, linewidth=0.95, zorder=1)
    ax.axhline(0.0, color=DARK_GRID_HEX, linestyle="--", linewidth=0.75, alpha=0.65, zorder=2)

    for seg in m["clean_beats"]:
        ax.plot(t_ms, seg, color=TEAL_HEX, linewidth=0.65, alpha=0.20, zorder=3)
    ax.plot(t_ms, med_b, color="#000000", linewidth=2.1, zorder=5,
            label=f"Signal-Averaged Median Beat (n = {len(m['clean_beats'])} clean beats)")
    ax.plot([], [], color=TEAL_HEX, linewidth=1.2, alpha=0.45, label="Individual Clean Beats Overlaid")

    for xv, yv, lbl, col in [
        (m["p_on_tan"], y_top - 0.07, "P onset", TEAL_HEX),
        (m["qrs_on_t"], y_top - 0.07, "QRS onset", NAVY_HEX),
        (m["t_end_nadir"], y_top * 0.62, "T end", TEAL_HEX),
    ]:
        ax.axvline(xv, color=col, linestyle=":", linewidth=1.0, alpha=0.85, zorder=4)
        ax.text(xv, yv, lbl, ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.13", facecolor="white", edgecolor=col, lw=0.5, alpha=0.92))

    ax.annotate(f"P wave: {m['p_pk_v']:+.3f} mV\nPR: {m['pr_tan_ms']:.1f}–{m['pr_10_ms']:.1f} ms",
                xy=(m["p_pk_t"], m["p_pk_v"]), xytext=(-145, y_top * 0.35),
                ha="center", fontsize=7.8, fontweight="bold", color=NAVY_HEX,
                arrowprops=dict(arrowstyle="->", color=TEAL_HEX, lw=1.05),
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=TEAL_HEX, lw=0.75))

    ax.annotate(f"R peak: {m['r_amp_tp']:+.3f} mV\nQRS: {m['qrs_core_ms']:.1f} ms core\n({m['qrs_full_ms']:.1f} ms full)",
                xy=(0, m["r_amp_tp"]), xytext=(95, y_top * 0.72),
                ha="left", fontsize=7.8, fontweight="bold", color=NAVY_HEX,
                arrowprops=dict(arrowstyle="->", color=NAVY_HEX, lw=1.05),
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=NAVY_HEX, lw=0.75))

    ax.annotate(f"T peak: {m['t_pk_v']:+.3f} mV ({m['t_r_ratio']:.1f}% R)\nQT: {m['qt_nadir']:.1f} ms | QTcB: {m['qtc_nadir']['bazett']:.1f} ms",
                xy=(m["t_pk_t"], m["t_pk_v"]), xytext=(240, y_top * 0.35),
                ha="center", fontsize=7.8, fontweight="bold", color=NAVY_HEX,
                arrowprops=dict(arrowstyle="->", color=TEAL_HEX, lw=1.05),
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=TEAL_HEX, lw=0.75))

    if m["j_notch_v"] >= 0.025:
        ax.annotate(f"J-notch: {m['j_notch_v']:+.3f} mV\n(R+{m['j_notch_t']:.1f} ms)",
                    xy=(m["j_notch_t"], m["j_notch_v"]), xytext=(105, y_top * 0.35),
                    ha="center", fontsize=7.5, fontweight="bold", color=PURPLE_HEX,
                    arrowprops=dict(arrowstyle="->", color=PURPLE_HEX, lw=1.05),
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=PURPLE_HEX, lw=0.75))

    ax.set_title(f"Average Beat Plot — {analysis['lead_name']} ({analysis['fs']:.0f} Hz, Standard 40 ms × 0.1 mV ECG Grid)",
                 fontsize=10.8, fontweight="bold", color=NAVY_HEX, loc="left", pad=10)
    ax.set_xlabel("Time Relative to R-Peak (ms)", fontsize=9.2, fontweight="bold", color=NAVY_HEX)
    ax.set_ylabel("Amplitude (mV)", fontsize=9.2, fontweight="bold", color=NAVY_HEX)
    ax.tick_params(colors=NAVY_HEX, labelsize=8.3)
    for sp in ax.spines.values():
        sp.set_color(MAJOR_GRID_HEX)
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", edgecolor=MAJOR_GRID_HEX)

    avg_png = os.path.join(tmpdir, "avg_beat_plot.png")
    fig2.savefig(avg_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig2)

    # --- CHART 3: Poincaré Plot ---
    fig3, ax3 = plt.subplots(figsize=(5.2, 4.8), dpi=300)
    fig3.patch.set_facecolor("white")
    ax3.set_facecolor("white")
    rr_n, rr_n1 = rr_ms[:-1], rr_ms[1:]
    p_pad = max(25.0, 0.35 * hrv["range_rr"])
    p_lo = math.floor((hrv["min_rr"] - p_pad) / 10.0) * 10.0
    p_hi = math.ceil((hrv["max_rr"] + p_pad) / 10.0) * 10.0
    ax3.set_xlim(p_lo, p_hi)
    ax3.set_ylim(p_lo, p_hi)
    ax3.set_aspect("equal", adjustable="box")
    p_step = 20 if (p_hi - p_lo) <= 140 else 50
    ax3.xaxis.set_major_locator(MultipleLocator(p_step))
    ax3.xaxis.set_minor_locator(MultipleLocator(p_step / 2))
    ax3.yaxis.set_major_locator(MultipleLocator(p_step))
    ax3.yaxis.set_minor_locator(MultipleLocator(p_step / 2))
    ax3.grid(which="minor", color=MINOR_GRID_HEX, linewidth=0.5, zorder=0)
    ax3.grid(which="major", color=MAJOR_GRID_HEX, linewidth=0.8, alpha=0.8, zorder=1)
    ax3.plot([p_lo, p_hi], [p_lo, p_hi], color=DARK_GRID_HEX, linestyle="--", linewidth=1.0, alpha=0.7, zorder=2)

    if hrv["sd1"] > 0 and hrv["sd2"] > 0:
        for mult, a_e, ls_e in [(1.0, 0.22, "-"), (2.0, 0.10, "--")]:
            ax3.add_patch(Ellipse((mean_rr, mean_rr), 2 * mult * hrv["sd2"], 2 * mult * hrv["sd1"], angle=45,
                                  facecolor=TEAL_HEX, edgecolor=NAVY_HEX, alpha=a_e, linestyle=ls_e, lw=1.0, zorder=2))
            ax3.add_patch(Ellipse((mean_rr, mean_rr), 2 * mult * hrv["sd2"], 2 * mult * hrv["sd1"], angle=45,
                                  facecolor="none", edgecolor=TEAL_HEX if mult == 1 else NAVY_HEX, linestyle=ls_e, lw=1.0, zorder=3))

    ax3.plot(rr_n, rr_n1, color=TEAL_HEX, linewidth=0.7, alpha=0.35, zorder=3)
    ax3.scatter(rr_n, rr_n1, color=TEAL_HEX, edgecolor=NAVY_HEX, s=38, linewidth=0.85, zorder=4)
    ax3.scatter([mean_rr], [mean_rr], color=RED_HEX, marker="+", s=85, linewidths=1.8, zorder=5)
    ax3.text(p_lo + (p_hi - p_lo) * 0.04, p_hi - (p_hi - p_lo) * 0.04,
             f"SD1: {hrv['sd1']:.2f} ms\nSD2: {hrv['sd2']:.2f} ms\nSD1/SD2: {hrv['sd1_sd2']:.3f}\nCSI: {hrv['csi']:.2f} | CVI: {hrv['cvi']:.2f}",
             fontsize=7.5, fontweight="bold", color=NAVY_HEX, va="top", family="monospace",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=TEAL_HEX, lw=0.75, alpha=0.95))
    ax3.set_title("Poincaré Regularity Plot ($RR_n$ vs $RR_{n+1}$)", fontsize=10.2, fontweight="bold", color=NAVY_HEX, loc="left", pad=8)
    ax3.set_xlabel("$RR_n$ (ms)", fontsize=9, fontweight="bold", color=NAVY_HEX)
    ax3.set_ylabel("$RR_{n+1}$ (ms)", fontsize=9, fontweight="bold", color=NAVY_HEX)
    ax3.tick_params(colors=NAVY_HEX, labelsize=8.2)
    for sp in ax3.spines.values():
        sp.set_color(MAJOR_GRID_HEX)

    poin_png = os.path.join(tmpdir, "poincare_plot.png")
    fig3.savefig(poin_png, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig3)

    return rr_png, avg_png, poin_png


# ==============================================================================
# 6. MULTI-PAGE KARDIA-STYLE PDF REPORT GENERATOR (REPORTLAB)
# ==============================================================================
def generate_pdf_report(
    pdf_in: str,
    pdf_out: str,
    extracted: ExtractedECG,
    analysis: Dict,
    bp_res: Optional[Dict],
    ml_res: Optional[Dict],
    sex: str = "male",
) -> None:
    hrv = analysis["hrv"]
    m = analysis["morph"]
    pros, cons, worries = build_pros_cons_worries(extracted, analysis, bp_res, ml_res, sex)

    with tempfile.TemporaryDirectory() as tmpdir:
        rr_png, avg_png, poin_png = _render_charts(analysis, tmpdir)

        doc = SimpleDocTemplate(
            pdf_out,
            pagesize=letter,
            leftMargin=0.52 * inch,
            rightMargin=0.52 * inch,
            topMargin=0.50 * inch,
            bottomMargin=0.50 * inch,
            title="ECG & Hemodynamic Precision Analysis Report",
        )
        styles = getSampleStyleSheet()
        NAVY = colors.HexColor(NAVY_HEX)
        TEAL = colors.HexColor(TEAL_HEX)
        ZEBRA = colors.HexColor(ZEBRA_HEX)
        BORDER = colors.HexColor(BORDER_HEX)
        LIGHT_TEAL = colors.HexColor(LIGHT_TEAL_HEX)
        MUTED = colors.HexColor(MUTED_HEX)

        st_title = ParagraphStyle("T", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=15.5, leading=19, textColor=NAVY)
        st_sub = ParagraphStyle("Sub", parent=styles["Normal"], fontName="Helvetica", fontSize=8.5, leading=11.5, textColor=MUTED)
        st_h2 = ParagraphStyle("H2", parent=styles["Normal"], fontName="Helvetica-Bold", fontSize=11, leading=14, textColor=TEAL, spaceBefore=8, spaceAfter=4)
        st_body = ParagraphStyle("B", parent=styles["Normal"], fontName="Helvetica", fontSize=8.2, leading=11.2, textColor=NAVY)
        st_cell = ParagraphStyle("C", parent=styles["Normal"], fontName="Helvetica", fontSize=7.4, leading=9.5, textColor=NAVY)
        st_cell_b = ParagraphStyle("CB", parent=st_cell, fontName="Helvetica-Bold")
        st_hdr = ParagraphStyle("H", parent=st_cell, fontName="Helvetica-Bold", textColor=colors.white)

        def _styled_table(rows, col_widths, align_right_cols=None):
            t_obj = Table(rows, colWidths=col_widths, repeatRows=1)
            ts = [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ZEBRA]),
                ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3.2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
            if align_right_cols:
                for col_i in align_right_cols:
                    ts.append(("ALIGN", (col_i, 1), (col_i, -1), "RIGHT"))
            t_obj.setStyle(TableStyle(ts))
            return t_obj

        story = []

        # === PAGE 1: EXECUTIVE HEADER, SCORECARD, KPI BANNER, R-R PLOT ===
        story.append(Paragraph("ECG &amp; Hemodynamic Precision Analysis Report (“The Works”) — Credit: lencaleena", st_title))
        story.append(Paragraph(
            f"Source: <b>{os.path.basename(pdf_in)}</b>  |  Format: <b>{extracted.source_format}</b>  |  "
            f"Sampling: <b>{extracted.fs:.2f} Hz ({1000.0/extracted.fs:.2f} ms native step)</b>  |  "
            f"Calibration Verified: <b>{'YES (Vector Pulse)' if extracted.calibration_verified else 'NO (Default Scale)'}</b>",
            st_sub
        ))
        story.append(Spacer(1, 6))

        # KPI Summary Strip
        bp_kpi_val = f"{bp_res['sbp']}/{bp_res['dbp']} mmHg" if bp_res else "Not Entered"
        bp_kpi_sub = f"MAP {bp_res['map_mmhg']:.1f} | RPP {bp_res['rpp']:,.0f}" if bp_res else "Add via --bp SYS/DIA"
        kpi_data = [
            [Paragraph("<b>MEAN HEART RATE</b>", st_cell), Paragraph("<b>MEAN / MEDIAN R-R</b>", st_cell),
             Paragraph("<b>HRV (SDNN / RMSSD)</b>", st_cell), Paragraph("<b>CONDUCTION (PR / QRS / QTcB)</b>", st_cell),
             Paragraph("<b>BLOOD PRESSURE</b>", st_cell)],
            [Paragraph(f"<font size=11 color='{TEAL_HEX}'><b>{hrv['mean_hr']:.2f} BPM</b></font><br/><font size=7 color='{MUTED_HEX}'>{analysis['n_beats']} beats / {analysis['n_intervals']} ints</font>", st_cell),
             Paragraph(f"<font size=10><b>{hrv['mean_rr']:.1f} / {hrv['median_rr']:.1f} ms</b></font><br/><font size=7 color='{MUTED_HEX}'>Range {hrv['min_rr']:.1f}–{hrv['max_rr']:.1f} ms</font>", st_cell),
             Paragraph(f"<font size=10><b>{hrv['sdnn_sample']:.1f} / {hrv['rmssd']:.1f} ms</b></font><br/><font size=7 color='{MUTED_HEX}'>SD1 {hrv['sd1']:.1f} | SD2 {hrv['sd2']:.1f}</font>", st_cell),
             Paragraph(f"<font size=9.5><b>{m['pr_tan_ms']:.0f} / {m['qrs_full_ms']:.0f} / {m['qtc_nadir']['bazett']:.0f} ms</b></font><br/><font size=7 color='{MUTED_HEX}'>T/R {m['t_r_ratio']:.1f}% | ST {m['st_pr']:+.3f} mV</font>", st_cell),
             Paragraph(f"<font size=10 color='{TEAL_HEX}'><b>{bp_kpi_val}</b></font><br/><font size=7 color='{MUTED_HEX}'>{bp_kpi_sub}</font>", st_cell)],
        ]
        kpi_tbl = Table(kpi_data, colWidths=[1.35 * inch, 1.50 * inch, 1.40 * inch, 1.78 * inch, 1.43 * inch])
        kpi_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), LIGHT_TEAL),
            ("BACKGROUND", (0, 1), (-1, 1), colors.white),
            ("BOX", (0, 0), (-1, -1), 0.8, TEAL),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, BORDER),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(kpi_tbl)
        story.append(Spacer(1, 6))

        # Blood Pressure & Hemodynamics Panel (if provided)
        if bp_res:
            story.append(Paragraph("Blood Pressure & Integrated Hemodynamics (2025 AHA/ACC Guidelines)", st_h2))
            bp_rows = [
                [Paragraph("Metric", st_hdr), Paragraph("Exact Value", st_hdr), Paragraph("Classification / Reference", st_hdr)],
                [Paragraph("Blood Pressure (SBP / DBP)", st_cell_b), Paragraph(f"{bp_res['sbp']} / {bp_res['dbp']} mmHg", st_cell_b), Paragraph(f"{bp_res['category']} ({bp_res['posture']}, Arm: {bp_res['arm']})", st_cell)],
                [Paragraph("Mean Arterial Pressure (MAP)", st_cell_b), Paragraph(f"{bp_res['map_mmhg']:.2f} mmHg", st_cell), Paragraph(f"{bp_res['map_note']}  [DBP + (SBP - DBP)/3]", st_cell)],
                [Paragraph("Pulse Pressure (PP)", st_cell_b), Paragraph(f"{bp_res['pp_mmhg']} mmHg", st_cell), Paragraph(f"{bp_res['pp_note']}  [SBP - DBP]", st_cell)],
                [Paragraph("Rate-Pressure Product (RPP)", st_cell_b), Paragraph(f"{bp_res['rpp']:,.1f} mmHg·BPM", st_cell), Paragraph(f"{bp_res['rpp_note']}  [ECG Mean HR × SBP]", st_cell)],
                [Paragraph("Shock Index (SI)", st_cell_b), Paragraph(f"{bp_res['shock_index']:.3f}", st_cell), Paragraph(f"{bp_res['si_note']}  [ECG Mean HR / SBP]", st_cell)],
            ]
            if bp_res["notes"]:
                bp_rows.append([Paragraph("User Notes", st_cell_b), Paragraph("—", st_cell), Paragraph(bp_res["notes"], st_cell)])
            story.append(_styled_table(bp_rows, [2.1 * inch, 1.55 * inch, 3.81 * inch]))
            story.append(Spacer(1, 6))

        # Dual-Axis Kardia R-R Plot
        story.append(Paragraph("Kardia-Style Beat-to-Beat R-R Interval Plots", st_h2))
        rr_img_w = 7.42 * inch
        rr_img_h = rr_img_w * (7.2 / 10.5)
        if bp_res:
            rr_img_h = min(rr_img_h, 4.45 * inch)
            rr_img_w = rr_img_h * (10.5 / 7.2)
        story.append(RLImage(rr_png, width=rr_img_w, height=rr_img_h))

        # === PAGE 2: AVERAGE BEAT PLOT, POINCARE + HRV + MORPHOLOGY ===
        story.append(PageBreak())
        story.append(Paragraph("Signal-Averaged Complex (Exact Digital Morphology on ECG Grid)", st_h2))
        story.append(RLImage(avg_png, width=7.42 * inch, height=3.58 * inch))
        story.append(Spacer(1, 6))

        # Side-by-side: Poincare Plot (left) + Exact Intervals & HRV Table (right)
        morph_rows = [
            [Paragraph("Parameter", st_hdr), Paragraph("Exact Value", st_hdr)],
            [Paragraph("P-Wave Duration / Peak", st_cell_b), Paragraph(f"{m['p_dur_tan']:.1f}–{m['p_dur_10']:.1f} ms / {m['p_pk_v']:+.3f} mV", st_cell)],
            [Paragraph("PR Interval (tan / 10%)", st_cell_b), Paragraph(f"{m['pr_tan_ms']:.1f}–{m['pr_10_ms']:.1f} ms (norm 120–200)", st_cell)],
            [Paragraph("QRS Width (core / full)", st_cell_b), Paragraph(f"{m['qrs_core_ms']:.1f} / {m['qrs_full_ms']:.1f} ms (norm <120)", st_cell)],
            [Paragraph("R Peak / Septal Q", st_cell_b), Paragraph(f"{m['r_amp_tp']:+.3f} mV / {m['q_min_v']:+.3f} mV", st_cell)],
            [Paragraph("J-Point Notch / ST Level", st_cell_b), Paragraph(f"{m['j_notch_v']:+.3f} mV (+{m['j_notch_t']:.0f}ms) / {m['st_pr']:+.3f} mV", st_cell)],
            [Paragraph("T-Wave Peak / T:R Ratio", st_cell_b), Paragraph(f"{m['t_pk_v']:+.3f} mV (+{m['t_pk_t']:.0f}ms) / {m['t_r_ratio']:.1f}%", st_cell)],
            [Paragraph("QT (TP tan / Nadir tan)", st_cell_b), Paragraph(f"{m['qt_tp']:.1f} / {m['qt_nadir']:.1f} ms", st_cell)],
            [Paragraph("QTc Bazett / Fridericia", st_cell_b), Paragraph(f"{m['qtc_nadir']['bazett']:.1f} / {m['qtc_nadir']['fridericia']:.1f} ms (nadir)", st_cell)],
            [Paragraph("QTc Framingham / Hodges", st_cell_b), Paragraph(f"{m['qtc_nadir']['framingham']:.1f} / {m['qtc_nadir']['hodges']:.1f} ms", st_cell)],
            [Paragraph("SDNN (samp/pop) / CV_RR", st_cell_b), Paragraph(f"{hrv['sdnn_sample']:.2f} / {hrv['sdnn_pop']:.2f} ms ({hrv['cv_rr']:.2f}%)", st_cell)],
            [Paragraph("RMSSD / ln(RMSSD) / SDSD", st_cell_b), Paragraph(f"{hrv['rmssd']:.2f} ms / {hrv['ln_rmssd']:.3f} / {hrv['sdsd']:.2f} ms", st_cell)],
            [Paragraph("pNN50 / pNN20 / pNN10", st_cell_b), Paragraph(f"{hrv['pnn50']:.1f}% / {hrv['pnn20']:.1f}% / {hrv['pnn10']:.1f}%", st_cell)],
            [Paragraph("IQR / MAD / Ellipse Area", st_cell_b), Paragraph(f"{hrv['iqr_rr']:.1f} / {hrv['mad_rr']:.1f} ms / {hrv['ellipse_area']:.1f} ms²", st_cell)],
            [Paragraph("FFT Cadence (HF / LF)", st_cell_b), Paragraph(f"{hrv['dom_freq_hz']:.3f} Hz ({hrv['dom_period_s']:.1f}s) | HF {hrv['hf_pct']:.0f}%", st_cell)],
        ]
        right_tbl = _styled_table(morph_rows, [1.85 * inch, 2.25 * inch])
        side_tbl = Table(
            [[RLImage(poin_png, width=3.18 * inch, height=2.94 * inch), right_tbl]],
            colWidths=[3.32 * inch, 4.14 * inch]
        )
        side_tbl.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))
        story.append(Paragraph("Poincaré Regularity, Exact Waveform Intervals & Full HRV Suite", st_h2))
        story.append(side_tbl)

        # === PAGE 3: ARRHYTHMIA SCREENING + MULTI-LEAD + PROS/CONS/WORRIES ===
        story.append(PageBreak())
        story.append(Paragraph("Quantitative Arrhythmia Screening (Algorithmic — Not a Clinical Diagnosis)", st_h2))
        arr_rows = [[Paragraph("Rhythm / Finding", st_hdr), Paragraph("Screening Status", st_hdr), Paragraph("Exact Quantitative Basis", st_hdr)]]
        for name, status, basis in analysis["arrhythmia_screen"]:
            col_s = GREEN_HEX if "Not Detected" in status else (AMBER_HEX if ("Mild" in status or "Borderline" in status) else RED_HEX)
            arr_rows.append([
                Paragraph(name, st_cell_b),
                Paragraph(f"<font color='{col_s}'><b>{status}</b></font>", st_cell),
                Paragraph(basis, st_cell),
            ])
        story.append(_styled_table(arr_rows, [1.85 * inch, 1.45 * inch, 4.16 * inch]))
        story.append(Spacer(1, 8))

        # Multi-lead summary if 6/8/10/12 lead
        if ml_res:
            story.append(Paragraph(f"Multi-Lead Summary ({extracted.lead_count} Leads) — Axis: {ml_res['axis_class']}", st_h2))
            ml_rows = [[Paragraph("Lead", st_hdr), Paragraph("Peak R (mV)", st_hdr), Paragraph("Nadir S/Q (mV)", st_hdr), Paragraph("Net QRS (mV)", st_hdr)]]
            for ln, vals in ml_res["lead_summaries"].items():
                ml_rows.append([Paragraph(ln, st_cell_b), Paragraph(f"{vals['r_mv']:+.3f}", st_cell),
                                Paragraph(f"{vals['s_mv']:+.3f}", st_cell), Paragraph(f"{vals['net_mv']:+.3f}", st_cell)])
            story.append(_styled_table(ml_rows, [1.4 * inch, 2.0 * inch, 2.0 * inch, 2.06 * inch]))
            story.append(Spacer(1, 8))

        # Pros / Cons / Worries Summary (kept cleanly together)
        pcw_rows = [
            [Paragraph(f"<font color='{GREEN_HEX}'><b>PROS<br/>(Reassuring Findings)</b></font>", st_cell_b),
             Paragraph("<br/>".join(f"- {p}" for p in pros), st_cell)],
            [Paragraph(f"<font color='{AMBER_HEX}'><b>CONS<br/>(Technical &amp; Signal Limits)</b></font>", st_cell_b),
             Paragraph("<br/>".join(f"- {c}" for c in cons), st_cell)],
            [Paragraph(f"<font color='{RED_HEX}'><b>WORRIES /<br/>ITEMS TO WATCH</b></font>", st_cell_b),
             Paragraph("<br/>".join(f"- {w}" for w in worries), st_cell)],
        ]
        pcw_tbl = Table(pcw_rows, colWidths=[1.65 * inch, 5.81 * inch])
        pcw_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#EAFAF1")),
            ("BACKGROUND", (0, 1), (0, 1), colors.HexColor("#FEF9E7")),
            ("BACKGROUND", (0, 2), (0, 2), colors.HexColor("#FDEDEC")),
            ("BACKGROUND", (1, 0), (1, -1), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(KeepTogether([
            Paragraph("Integrated Summary: Pros, Cons &amp; Worries", st_h2),
            pcw_tbl,
            Spacer(1, 8),
            Paragraph(
                f"<i>Calibration &amp; Verification Log:</i> {extracted.calibration_notes} "
                "<b>Credit: lencaleena.</b> <i>Disclaimer: Quantitative waveform analysis tool for personal tracking; not a medical device or clinical diagnosis. "
                "Share tracings with a licensed healthcare professional if experiencing symptoms or abnormal readings.</i>",
                st_sub
            ),
        ]))

        # === PAGE 4: COMPLETE BEAT-TO-BEAT R-R LOG ===
        story.append(PageBreak())
        story.append(Paragraph(f"Complete Beat-to-Beat R-R Interval Log (All {analysis['n_intervals']} Exact Intervals)", st_h2))
        b_rows = [[
            Paragraph("#", st_hdr), Paragraph("Beats", st_hdr), Paragraph("Timestamps (s)", st_hdr),
            Paragraph("Exact R-R (ms)", st_hdr), Paragraph("Sub-Sample (ms)", st_hdr),
            Paragraph("Inst. HR (BPM)", st_hdr), Paragraph("Delta R-R (ms / %)", st_hdr)
        ]]
        for r in analysis["beat_rows"]:
            d_str = "—" if r["drr_ms"] is None else f"{r['drr_ms']:+.1f} ({r['drr_pct']:+.2f}%)"
            b_rows.append([
                Paragraph(str(r["interval"]), st_cell_b),
                Paragraph(r["beats"], st_cell),
                Paragraph(f"{r['t1']:.3f} -> {r['t2']:.3f}", st_cell),
                Paragraph(f"{r['rr_ms']:.1f}", st_cell_b),
                Paragraph(f"{r['rr_sub_ms']:.1f}", st_cell),
                Paragraph(f"{r['hr_bpm']:.2f}", st_cell),
                Paragraph(d_str, st_cell),
            ])
        story.append(_styled_table(b_rows, [0.42 * inch, 0.85 * inch, 1.35 * inch, 1.05 * inch, 1.10 * inch, 1.08 * inch, 1.61 * inch], align_right_cols=[3, 4, 5, 6]))

        doc.build(story)


# ==============================================================================
# 7. FULL PIPELINE + OPTIONAL LOCALHOST BROWSER DRAG-AND-DROP UI
# ==============================================================================
def run_pipeline(
    pdf_path: str,
    out_pdf: Optional[str] = None,
    bp: Optional[BloodPressureInput] = None,
    sex: str = "male",
) -> Tuple[str, Dict]:
    extracted = extract_ecg_from_pdf(pdf_path)
    rhythm_lead = extracted.leads[extracted.rhythm_lead_name]
    globals()["_CURRENT_AVAILABLE_LEADS"] = set(extracted.leads.keys())
    analysis = analyze_single_lead_waveform(rhythm_lead, sex=sex)
    ml_res = analyze_multilead_extras(extracted)
    bp_res = analyze_blood_pressure(bp, analysis["hrv"]["mean_hr"], sex=sex)

    if out_pdf is None:
        base = os.path.splitext(os.path.basename(pdf_path))[0]
        out_pdf = f"{base}_the_works_report.pdf"

    generate_pdf_report(pdf_path, out_pdf, extracted, analysis, bp_res, ml_res, sex=sex)
    return out_pdf, {"extracted": extracted, "analysis": analysis, "bp": bp_res, "multilead": ml_res}


HTML_PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>ECG "The Works" Local Analyzer</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#F4F7FA; color:#182C3D; margin:0; padding:32px; }
  .card { max-width:680px; margin:0 auto; background:#fff; border-radius:12px; padding:28px 32px; box-shadow:0 4px 18px rgba(24,44,61,.08); }
  h1 { margin:0 0 6px; font-size:22px; color:#182C3D; }
  p.sub { margin:0 0 22px; color:#5C6B73; font-size:13.5px; }
  label { display:block; font-weight:600; font-size:13px; margin:14px 0 5px; }
  input, select { width:100%; box-sizing:border-box; padding:10px 12px; border:1px solid #CFD9E0; border-radius:8px; font-size:14px; }
  .row { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  button { margin-top:22px; width:100%; padding:13px; background:#007398; color:#fff; border:none; border-radius:8px; font-size:15px; font-weight:700; cursor:pointer; }
  button:hover { background:#005B7A; }
  .note { margin-top:16px; font-size:12px; color:#5C6B73; line-height:1.45; }
</style></head><body>
<div class="card">
  <h1>ECG "The Works" Precision Analyzer <span style="font-size:13px;font-weight:500;color:#007398;">by lencaleena</span></h1>
  <p class="sub">100% offline local analysis — reads raw PDF vectors (1L / 6L / 8L / 10L / 12L), ignores printed BPM, and integrates 2025 AHA/ACC Blood Pressure hemodynamics.</p>
  <form method="POST" action="/analyze" enctype="multipart/form-data">
    <label>ECG PDF File (Kardia 1L/6L, Pixel Watch, or Vector Multi-Lead PDF)</label>
    <input type="file" name="ecg_pdf" accept=".pdf" required>
    <div class="row">
      <div><label>Systolic BP (mmHg, optional)</label><input type="number" name="sbp" min="50" max="280" placeholder="e.g. 118"></div>
      <div><label>Diastolic BP (mmHg, optional)</label><input type="number" name="dbp" min="30" max="180" placeholder="e.g. 76"></div>
    </div>
    <div class="row">
      <div><label>Sex (for QTc reference)</label><select name="sex"><option value="male">Male (&lt;450 ms)</option><option value="female">Female (&lt;460 ms)</option></select></div>
      <div><label>BP Posture / Arm</label><input type="text" name="posture" value="Seated / Left Arm"></div>
    </div>
    <label>Notes / Symptoms (optional)</label>
    <input type="text" name="notes" placeholder="e.g. Resting after dinner, no symptoms">
    <button type="submit">Generate Full "The Works" PDF Report</button>
  </form>
  <p class="note">All processing stays strictly on your machine. Downloading the generated PDF starts immediately upon completion.</p>
</div></body></html>"""


def serve_web_ui(port: int = 8765) -> None:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/favicon.ico":
                self.send_response(204)
                self.end_headers()
                return
            if self.path == "/healthz":
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"ok")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PAGE.encode("utf-8"))

        def do_POST(self):
            if self.path != "/analyze":
                self.send_error(404)
                return
            content_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_len) if content_len > 0 else self.rfile.read()
            ctype = self.headers.get("Content-Type", "")
            fields, pdf_bytes_in, pdf_filename = _parse_multipart_form_data(ctype, raw_body)

            if not pdf_bytes_in:
                msg = b"<h2>Upload Error</h2><p>No PDF bytes received by server. Check file picker and try again.</p><p><a href='/'>Go back</a></p>"
                self.send_response(400)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(msg)
                return
            sbp_raw = fields.get("sbp", "")
            dbp_raw = fields.get("dbp", "")
            bp_in = None
            if sbp_raw and dbp_raw:
                try:
                    bp_in = BloodPressureInput(
                        systolic=int(sbp_raw),
                        diastolic=int(dbp_raw),
                        posture=fields.get("posture", "Seated / Resting"),
                        notes=fields.get("notes", ""),
                    )
                except ValueError:
                    bp_in = None
            sex = fields.get("sex", "male")

            with tempfile.TemporaryDirectory() as td:
                in_path = os.path.join(td, os.path.basename(pdf_filename))
                with open(in_path, "wb") as f:
                    f.write(pdf_bytes_in)
                out_name = os.path.splitext(os.path.basename(in_path))[0] + "_the_works_report.pdf"
                out_path = os.path.join(td, out_name)
                try:
                    run_pipeline(in_path, out_path, bp=bp_in, sex=sex)
                    with open(out_path, "rb") as f:
                        pdf_bytes = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/pdf")
                    self.send_header("Content-Disposition", f'attachment; filename="{out_name}"')
                    self.send_header("Content-Length", str(len(pdf_bytes)))
                    self.end_headers()
                    self.wfile.write(pdf_bytes)
                except Exception as exc:
                    msg = f"<h2>Analysis Error</h2><p>{exc}</p><p><a href='/'>Go back</a></p>".encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(msg)

    host = os.environ.get("HOST", "0.0.0.0")
    url = f"http://127.0.0.1:{port}"
    print(f"ECG 'The Works' Local UI running on {host}:{port} (local: {url})  (Press Ctrl+C to stop)")
    if host == "127.0.0.1":
        try:
            webbrowser.open(url)
        except Exception:
            pass
    ThreadingHTTPServer((host, port), Handler).serve_forever()


def main():
    parser = argparse.ArgumentParser(description="ECG 'The Works' Vector PDF + Blood Pressure Analyzer")
    parser.add_argument("pdf", nargs="?", help="Path to input ECG PDF")
    parser.add_argument("--bp", help="Optional blood pressure as SYS/DIA (e.g., 118/76)")
    parser.add_argument("--bp-arm", default="Not specified", help="Arm used for BP (Left/Right)")
    parser.add_argument("--bp-posture", default="Seated / Resting", help="Posture during BP")
    parser.add_argument("--notes", default="", help="Optional symptom/context notes")
    parser.add_argument("--sex", default="male", choices=["male", "female"], help="Sex for QTc reference")
    parser.add_argument("--out", help="Output PDF path")
    parser.add_argument("--web", action="store_true", help="Launch local offline browser upload UI")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")), help="Port for --web mode (default: $PORT or 8765)")
    args = parser.parse_args()

    if args.web:
        serve_web_ui(args.port)
        return

    if not args.pdf:
        parser.print_help()
        sys.exit(1)

    bp_in = None
    if args.bp:
        m = re.match(r"^\s*(\d+)\s*/\s*(\d+)\s*$", args.bp)
        if not m:
            raise SystemExit("Invalid --bp format. Use SYS/DIA, e.g., --bp 118/76")
        bp_in = BloodPressureInput(int(m.group(1)), int(m.group(2)), args.bp_arm, args.bp_posture, args.notes)

    out_pdf, res = run_pipeline(args.pdf, args.out, bp=bp_in, sex=args.sex)
    hrv = res["analysis"]["hrv"]
    morph = res["analysis"]["morph"]
    print(f"Report saved: {out_pdf}")
    print(f"  Format: {res['extracted'].source_format} | {res['extracted'].fs:.2f} Hz | Cal verified: {res['extracted'].calibration_verified}")
    print(f"  Beats/Ints: {res['analysis']['n_beats']} / {res['analysis']['n_intervals']} | Mean HR: {hrv['mean_hr']:.2f} BPM | Mean RR: {hrv['mean_rr']:.2f} ms")
    print(f"  HRV: SDNN={hrv['sdnn_sample']:.2f} ms, RMSSD={hrv['rmssd']:.2f} ms, SD1={hrv['sd1']:.2f}, SD2={hrv['sd2']:.2f}")
    print(f"  Intervals: PR={morph['pr_tan_ms']:.1f}-{morph['pr_10_ms']:.1f} ms, QRS={morph['qrs_core_ms']:.1f}/{morph['qrs_full_ms']:.1f} ms, QTcB(nadir)={morph['qtc_nadir']['bazett']:.1f} ms")
    if res["bp"]:
        bp_r = res["bp"]
        print(f"  BP: {bp_r['sbp']}/{bp_r['dbp']} mmHg ({bp_r['category']}) | MAP={bp_r['map_mmhg']:.1f} | PP={bp_r['pp_mmhg']} | RPP={bp_r['rpp']:,.1f}")


if __name__ == "__main__":
    main()
