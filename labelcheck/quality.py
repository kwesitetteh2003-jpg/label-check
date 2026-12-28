"""Image-quality checks and field-region crops (OpenCV + Tesseract for locating only).

Tesseract is used ONLY to find where words sit on the label so the app can draw
boxes and cut out the crop shown next to each field. It never supplies the text
values; those come from VisionPsy2's transcription.
"""
from __future__ import annotations

import csv
import io
import re
import subprocess

import cv2
import numpy as np

FIELDS = ["drug_name", "strength", "expiry", "dosage"]
BATCH_CODE = re.compile(r"^(?=.*\d)(?=.*[A-Za-z])[A-Za-z0-9-]{4,}$")
META_WORD = re.compile(r"^(sample|fictional|product)$", re.I)


def load_bgr(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        from PIL import Image
        img = cv2.cvtColor(np.array(Image.open(path).convert("RGB")), cv2.COLOR_RGB2BGR)
    return img


def _norm(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32)
    lo, hi = np.percentile(g, 5), np.percentile(g, 95)
    return (np.clip((g - lo) / max(hi - lo, 1.0), 0, 1) * 255).astype(np.uint8)


def sharpness(gray: np.ndarray) -> dict:
    """Contrast-normalised sharpness so dim photos are not punished for being dim."""
    if gray.size == 0 or min(gray.shape[:2]) < 4:
        return {"laplacian": 0.0, "edge_p95": 0.0, "contrast": 0.0}
    n = _norm(gray)
    lap = float(cv2.Laplacian(n, cv2.CV_64F).var())
    gx = cv2.Sobel(n, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(n, cv2.CV_32F, 0, 1)
    g = np.sqrt(gx * gx + gy * gy)
    contrast = float(np.percentile(gray, 95) - np.percentile(gray, 5))
    return {"laplacian": round(lap, 1), "edge_p95": round(float(np.percentile(g, 95)), 1), "contrast": round(contrast, 1)}


def glare_fraction(bgr: np.ndarray) -> float:
    if bgr.size == 0:
        return 0.0
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    v, s = hsv[..., 2], hsv[..., 1]
    # blown-out highlights: very bright and desaturated
    return round(float(((v > 245) & (s < 30)).mean()), 4)


def glare_streak(gray: np.ndarray) -> dict:
    """Detect a broad light streak (e.g. a reflection band) crossing the photo.

    Text strokes are removed with a large morphological opening, then the column
    profile of the top background band is compared with its darker baseline.
    """
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
    opened = cv2.morphologyEx(gray, cv2.MORPH_OPEN, k).astype(np.float32)
    H = opened.shape[0]
    col = np.median(opened[: max(1, int(H * 0.16)), :], axis=0)
    lift = col - np.percentile(col, 20)
    frac = float((lift > 25).mean())
    return {"streak_lift": round(float(lift.max()), 1), "streak_columns": round(frac, 3),
            "detected": bool(lift.max() > 35 and frac > 0.05)}


def overall_quality(bgr: np.ndarray) -> dict:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sh = sharpness(gray)
    glare = glare_fraction(bgr)
    streak = glare_streak(gray)
    brightness = float(gray.mean())
    # 0..100 score for the meter
    score = max(0.0, min(100.0, sh["edge_p95"] / 9.0))
    if sh["edge_p95"] >= 700:
        label = "Sharp"
    elif sh["edge_p95"] >= 300:
        label = "Soft / low light"
    else:
        label = "Blurry"
    return {
        "sharpness": sh,
        "sharpness_score": round(score, 1),
        "sharpness_label": label,
        "glare_fraction": glare,
        "glare_streak": streak,
        "glare_label": "Glare streak detected" if streak["detected"] else "No significant glare",
        "brightness": round(brightness, 1),
        "brightness_label": "Low light" if brightness < 130 else "Well lit",
    }


def ocr_words(path: str) -> list[dict]:
    """Word boxes from Tesseract (locator only)."""
    try:
        out = subprocess.run(
            ["tesseract", path, "stdout", "--psm", "11", "tsv"],
            capture_output=True, text=True, timeout=30,
        ).stdout
    except Exception:
        return []
    words = []
    for row in csv.DictReader(io.StringIO(out), delimiter="\t", quoting=csv.QUOTE_NONE):
        try:
            conf = float(row["conf"])
        except (TypeError, ValueError):
            continue
        text = (row.get("text") or "").strip()
        if conf < 30 or not text:
            continue
        words.append({
            "text": text, "conf": conf,
            "x": int(row["left"]), "y": int(row["top"]),
            "w": int(row["width"]), "h": int(row["height"]),
            "line": (row["block_num"], row["par_num"], row["line_num"]),
        })
    if words:
        med_h = float(np.median([w["h"] for w in words]))
        # drop barcode-like blobs (tall and low confidence) but keep large title text
        words = [w for w in words if not (w["h"] > med_h * 2.2 and w["conf"] < 60)]
    return words


def _union(boxes: list[dict]) -> list[int] | None:
    if not boxes:
        return None
    x0 = min(b["x"] for b in boxes)
    y0 = min(b["y"] for b in boxes)
    x1 = max(b["x"] + b["w"] for b in boxes)
    y1 = max(b["y"] + b["h"] for b in boxes)
    return [x0, y0, x1 - x0, y1 - y0]


def _same_row(a: dict, b: dict) -> bool:
    ac, bc = a["y"] + a["h"] / 2, b["y"] + b["h"] / 2
    return abs(ac - bc) < max(a["h"], b["h"]) * 0.55


def _row_words(words: list[dict], anchor: dict, img_w: int) -> list[dict]:
    row = [w for w in words if _same_row(w, anchor) and w["x"] >= anchor["x"] - 4]
    row.sort(key=lambda w: w["x"])
    return row


EXP_RE = re.compile(r"^(exp|expiry|expires|use\s*by|best\s*before)\b\.?:?$", re.I)
DOSE_RE = re.compile(r"^(dosage|directions?|dose|sig|instructions?)\b\.?:?$", re.I)
STRENGTH_RE = re.compile(r"^\d+(\.\d+)?(/\d+(\.\d+)?)?$")


def locate_regions(path: str, bgr: np.ndarray) -> dict:
    """Return {field: [x, y, w, h]} in original image pixels, plus locator notes."""
    H, W = bgr.shape[:2]
    words = ocr_words(path)
    regions: dict = {}
    notes: dict = {}

    # Expiry: anchor on EXP / Expiry caption, take the rest of that row.
    exp_anchor = next((w for w in words if EXP_RE.match(w["text"]) or w["text"].upper().startswith("EXP")), None)
    if exp_anchor:
        row = _row_words(words, exp_anchor, W)
        box = _union(row)
        # If the value itself was not located (blurred), extend to the right of the caption.
        value_words = [w for w in row if w is not exp_anchor]
        if not value_words:
            ext = int(exp_anchor["w"] * 3.2)
            box = [exp_anchor["x"], exp_anchor["y"] - int(exp_anchor["h"] * 0.3),
                   exp_anchor["w"] + ext, int(exp_anchor["h"] * 1.6)]
            notes["expiry"] = "Expiry value not located by the text locator; region estimated to the right of the EXP caption."
        regions["expiry"] = box

    dose_anchor = next((w for w in words if DOSE_RE.match(w["text"])), None)
    if dose_anchor:
        row = _row_words(words, dose_anchor, W)
        kept = [row[0]] if row else []
        for prev, cur in zip(row, row[1:]):
            gap = cur["x"] - (prev["x"] + prev["w"])
            # A far-away token that looks like a batch code (e.g. AMX-204B) belongs to
            # another column; a far-away ordinary word is still part of the directions.
            if gap > dose_anchor["h"] * 1.8 and BATCH_CODE.match(cur["text"]):
                break
            kept.append(cur)
        regions["dosage"] = _union(kept)

    # Strength: a number followed by mg / g / mcg / ml / IU.
    strength_box = None
    for i, w in enumerate(words):
        if STRENGTH_RE.match(w["text"]):
            nxt = [v for v in words if _same_row(v, w) and 0 <= v["x"] - (w["x"] + w["w"]) < w["h"] * 2.5]
            unit = next((v for v in nxt if re.match(r"^(mg|g|mcg|ml|iu|%)\b", v["text"], re.I)), None)
            if unit:
                strength_box = (w, unit)
                break
    if strength_box:
        w, unit = strength_box
        row = [v for v in words if _same_row(v, w)]
        regions["strength"] = _union(row)
        regions["drug_name"] = _union(row)
        # include the line above if it is a brand / name line close by
        above = [v for v in words if v["y"] + v["h"] <= w["y"] + w["h"] * 0.4
                 and w["y"] - (v["y"] + v["h"]) < w["h"] * 1.8 and v["h"] > w["h"] * 0.6
                 and not META_WORD.search(v["text"])]
        if above:
            regions["drug_name"] = _union(row + above)

    # Fallback crops when the locator finds nothing: broad horizontal bands.
    fallback = {
        "drug_name": [int(W * 0.12), int(H * 0.18), int(W * 0.76), int(H * 0.22)],
        "strength": [int(W * 0.12), int(H * 0.18), int(W * 0.76), int(H * 0.22)],
        "dosage": [int(W * 0.12), int(H * 0.50), int(W * 0.76), int(H * 0.14)],
        "expiry": [int(W * 0.12), int(H * 0.62), int(W * 0.76), int(H * 0.14)],
    }
    for f in FIELDS:
        if f not in regions or regions[f] is None:
            regions[f] = fallback[f]
            notes[f] = "Region estimated (caption not located)."

    # pad and clip
    for f, (x, y, w, h) in regions.items():
        px, py = int(h * 0.35), int(h * 0.35)
        x0, y0 = max(0, x - px), max(0, y - py)
        x1, y1 = min(W, x + w + px), min(H, y + h + py)
        regions[f] = [x0, y0, x1 - x0, y1 - y0]
    return {"regions": regions, "notes": notes, "words_located": len(words)}


def crop_quality(bgr: np.ndarray, box: list[int]) -> dict:
    x, y, w, h = box
    crop = bgr[y:y + h, x:x + w]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.size else np.zeros((0, 0), np.uint8)
    sh = sharpness(gray)
    return {**sh, "glare_fraction": glare_fraction(crop)}
