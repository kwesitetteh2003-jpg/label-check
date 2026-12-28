"""End-to-end Label Check analysis: VisionPsy2 read + image-quality checks + field decisions."""
from __future__ import annotations

import base64
import io
import time

import cv2
import numpy as np
from PIL import Image

from . import model
from .extract import decide_field, parse_transcription
from .quality import FIELDS, crop_quality, load_bgr, locate_regions, overall_quality

LABELS = {"drug_name": "Drug name", "strength": "Strength", "expiry": "Expiry date", "dosage": "Dosage / instructions"}


def _crop_png(bgr: np.ndarray, box: list[int], target_h: int = 120) -> str:
    x, y, w, h = box
    crop = bgr[y:y + h, x:x + w]
    if crop.size == 0:
        crop = np.full((10, 10, 3), 255, np.uint8)
    scale = target_h / crop.shape[0]
    if crop.shape[1] * scale > 900:
        scale = 900 / crop.shape[1]
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))),
                      interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", crop)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def _preview(path: str, max_side: int = 1400) -> tuple[str, list[int]]:
    img = Image.open(path).convert("RGB")
    size = list(img.size)
    img.thumbnail((max_side, max_side))
    b = io.BytesIO()
    img.save(b, "JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode(), size


def analyze(path: str, raw_override: str | None = None) -> dict:
    """Analyze one label photo. raw_override is only for tests of the decision logic."""
    t0 = time.time()
    bgr = load_bgr(path)
    quality = overall_quality(bgr)
    loc = locate_regions(path, bgr)

    if raw_override is None:
        m = model.transcribe(path)
    else:
        m = {"raw": raw_override, "latency_s": 0.0, "model_id": model.MODEL_ID, "input_tokens": 0, "output_tokens": 0}
    parsed = parse_transcription(m["raw"])

    fields = []
    crop_edges = []
    for f in FIELDS:
        box = loc["regions"][f]
        cq = crop_quality(bgr, box)
        crop_edges.append(cq["edge_p95"])
        d = decide_field(f, parsed["fields"].get(f), f in parsed["model_unreadable"], cq)
        fields.append({
            "key": f,
            "label": LABELS[f],
            "model_value": parsed["fields"].get(f),
            "value": d["value"],
            "status": d["status"],
            "reason": d["reason"],
            "model_guess": d.get("model_guess"),
            "box": box,
            "crop": _crop_png(bgr, box),
            "crop_quality": cq,
            "region_note": loc["notes"].get(f),
        })

    # Label sharpness from the text regions (the background of a photo says little).
    med_edge = float(np.median(crop_edges)) if crop_edges else 0.0
    quality["label_edge_p95"] = round(med_edge, 1)
    quality["sharpness_score"] = round(max(0.0, min(100.0, med_edge / 9.0)), 1)
    quality["sharpness_label"] = "Sharp" if med_edge >= 600 else ("Soft / low light" if med_edge >= 300 else "Blurry")

    preview, size = _preview(path)
    blocked = [f["key"] for f in fields if f["status"] == "unreadable"]
    return {
        "model": {
            "id": m["model_id"],
            "runtime": "Hugging Face Transformers on CPU (bfloat16, greedy decoding, enable_thinking=False)",
            "prompt": model.TRANSCRIBE_PROMPT,
            "latency_s": m["latency_s"],
            "raw": m["raw"],
            "privacy": "100% on-device · zero cloud upload",
        },
        "quality": quality,
        "fields": fields,
        "batch": parsed["fields"].get("batch"),
        "image": {"preview": preview, "size": size},
        "regions_located_words": loc["words_located"],
        "signoff_blocked": bool(blocked),
        "blocked_fields": blocked,
        "total_s": round(time.time() - t0, 2),
    }
