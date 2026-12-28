"""Turn VisionPsy2's raw transcription into label fields, then decide each field's status.

The parser only reads what the model wrote. It never fills a value from the
sample definitions or from the text locator.
"""
from __future__ import annotations

import re

UNREADABLE_RE = re.compile(r"\[?\s*(unreadable|not readable|blurred|illegible|unclear)\s*\]?", re.I)
DATE_RE = re.compile(r"\b(\d{1,2}\s*[/.-]\s*\d{2,4}|\d{4}\s*[/.-]\s*\d{1,2}|[A-Z]{3,9}\.?\s+\d{4})\b", re.I)
STRENGTH_RE = re.compile(r"\b\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?\s*(?:mg|mcg|g|ml|iu|%)\b(?:\s*/\s*\d+\s*ml)?", re.I)
FORM_RE = re.compile(r"\b(capsules?|tablets?|syrup|suspension|injection|cream|drops|solution)\b", re.I)
META_RE = re.compile(r"(sample product|fictional sample|fictional label|fictional|not a real|label check demo|keep out of reach|store below|oral use|rx only|^\d[\d\s]{6,}$)", re.I)
EXP_LINE_RE = re.compile(r"\b(exp|expiry|expires|use by|best before)\b", re.I)
BATCH_LINE_RE = re.compile(r"\b(batch|lot|b\.\s*no)\b\.?\s*:?\s*([A-Z0-9][A-Z0-9-]*)", re.I)
DOSE_LINE_RE = re.compile(r"\b(dosage|directions?|dose|sig|instructions?)\b\s*:?\s*(.*)", re.I)


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip(" .:\u00b7-")


def parse_transcription(raw: str) -> dict:
    lines = [_clean(l) for l in raw.splitlines()]
    lines = [l for l in lines if l]
    fields = {"drug_name": None, "strength": None, "expiry": None, "dosage": None, "batch": None}
    model_flags = set()

    for l in lines:
        if EXP_LINE_RE.search(l) and fields["expiry"] is None:
            rest = EXP_LINE_RE.sub("", l, count=1)
            if UNREADABLE_RE.search(rest) or UNREADABLE_RE.fullmatch(l.strip()):
                model_flags.add("expiry")
                continue
            m = DATE_RE.search(rest)
            if m:
                fields["expiry"] = re.sub(r"\s+", "", m.group(1))
            elif _clean(rest):
                fields["expiry"] = _clean(rest)
        m = BATCH_LINE_RE.search(l)
        if m and fields["batch"] is None:
            fields["batch"] = m.group(2)
        m = DOSE_LINE_RE.search(l)
        if m and fields["dosage"] is None:
            val = _clean(m.group(2))
            if UNREADABLE_RE.search(val) and len(UNREADABLE_RE.sub("", val).strip()) < 3:
                model_flags.add("dosage")
            elif val:
                fields["dosage"] = val

    content = [l for l in lines if not META_RE.search(l)]
    name_lines = []
    for l in content:
        if EXP_LINE_RE.search(l) or BATCH_LINE_RE.search(l) or DOSE_LINE_RE.search(l):
            continue
        if re.search(r"\b\d+\s*(capsules|tablets)\b", l, re.I) and not STRENGTH_RE.search(l):
            continue
        name_lines.append(l)
        if len(name_lines) >= 2 and STRENGTH_RE.search(l):
            break
        if STRENGTH_RE.search(l):
            break
    if name_lines:
        # Prefer the line that carries the generic name + strength, keep brand if separate.
        with_strength = [l for l in name_lines if STRENGTH_RE.search(l)]
        primary = with_strength[0] if with_strength else name_lines[0]
        brand = name_lines[0] if name_lines[0] != primary else None
        generic = FORM_RE.sub("", primary)
        generic = STRENGTH_RE.sub("", generic)
        generic = _clean(generic)
        if not generic and brand:
            # e.g. "Artemether-Lumefantrine" / "20/120 mg Tablets"
            generic, brand = brand, None
        fields["drug_name"] = f"{brand} ({generic})" if brand and generic else (generic or primary)
        sm = STRENGTH_RE.search(primary)
        if sm:
            fields["strength"] = _clean(sm.group(0))
    if fields["strength"] is None:
        for l in content:
            sm = STRENGTH_RE.search(l)
            if sm:
                fields["strength"] = _clean(sm.group(0))
                break
    return {"fields": fields, "model_unreadable": sorted(model_flags), "lines": lines}


# Thresholds calibrated on the three bundled samples (see RESULTS.md).
EDGE_UNREADABLE = 250.0   # edge_p95 below this: strokes have dissolved
CONTRAST_UNREADABLE = 80.0


def decide_field(field: str, value: str | None, model_unreadable: bool, cq: dict | None) -> dict:
    """Return status + reason for one field.

    status: 'needs_check' (readable, waiting for a person), 'unreadable' (retake),
            'needs_check' with reason when the model and the image disagree.
    """
    crop_bad = False
    if cq is not None:
        # Edge strength is the main cue; very low contrast only counts together with soft edges.
        crop_bad = cq["edge_p95"] < EDGE_UNREADABLE or (
            cq["contrast"] < CONTRAST_UNREADABLE and cq["edge_p95"] < EDGE_UNREADABLE * 1.3)
    if model_unreadable or (value and UNREADABLE_RE.fullmatch(value.strip())):
        return {"status": "unreadable", "value": None,
                "reason": "VisionPsy2 reported this text as unreadable."}
    if crop_bad:
        return {"status": "unreadable", "value": None, "model_guess": value,
                "reason": "The cropped region is too blurred or low-contrast to read reliably, so Label Check does not accept a value here."}
    if not value:
        return {"status": "needs_check", "value": None,
                "reason": "VisionPsy2 did not return this field. Check the photo and type it in if it is printed."}
    return {"status": "needs_check", "value": value, "reason": "Read by VisionPsy2. Confirm it against the crop."}
