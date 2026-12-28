"""Tests for Label Check.

Fast tests cover parsing, refusal logic, the review flow and the API without loading
the model. Tests marked `model` run the real QVAC VisionPsy2 weights on CPU.
"""
from __future__ import annotations

import io
import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from labelcheck.extract import decide_field, parse_transcription
from labelcheck.quality import crop_quality, load_bgr, locate_regions, overall_quality
from labelcheck.review import can_sign_off, confirm, correct, new_review

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S1 = os.path.join(ROOT, "samples", "sample_amoxicillin_clear.png")
S2 = os.path.join(ROOT, "samples", "sample_metformin_clear.png")
S3 = os.path.join(ROOT, "samples", "sample_tricky_blurry.png")

RAW1 = """Amoxil-Sample
Amoxicillin 500 mg Capsules
SAMPLE PRODUCT · FICTIONAL LABEL
20 Capsules
Dosage: 1 capsule every 8 hours
EXP 08/2028
BATCH AMX-204B"""
RAW2 = """Metformin HCl 850 mg Tablets
Rx only · 60 tablets
Directions: 1 tablet twice daily with meals
Expiry: 11/2027
Batch: MTF-881K"""
RAW3 = """Artemether-Lumefantrine
20/120 mg Tablets
Dosage: 4 tablets twice daily for 3 days
EXP blurred
BATCH AL-317Q"""


def test_parse_clear_box():
    f = parse_transcription(RAW1)["fields"]
    assert f["drug_name"] == "Amoxil-Sample (Amoxicillin)"
    assert f["strength"] == "500 mg"
    assert f["expiry"] == "08/2028"
    assert f["dosage"] == "1 capsule every 8 hours"
    assert f["batch"] == "AMX-204B"


def test_parse_directions_not_pack_size():
    f = parse_transcription(RAW2)["fields"]
    assert f["drug_name"] == "Metformin HCl"
    assert f["strength"] == "850 mg"
    assert f["expiry"] == "11/2027"
    assert f["dosage"] == "1 tablet twice daily with meals"


def test_parse_model_blur_flag():
    p = parse_transcription(RAW3)
    assert p["fields"]["drug_name"] == "Artemether-Lumefantrine"
    assert p["fields"]["strength"] == "20/120 mg"
    assert p["fields"]["expiry"] is None
    assert "expiry" in p["model_unreadable"]


def test_blurry_expiry_crop_is_flagged_even_if_model_guesses():
    bgr = load_bgr(S3)
    box = locate_regions(S3, bgr)["regions"]["expiry"]
    cq = crop_quality(bgr, box)
    d = decide_field("expiry", "03/2027", False, cq)
    assert d["status"] == "unreadable"
    assert d["value"] is None
    assert d["model_guess"] == "03/2027"


def test_clear_expiry_crops_pass_quality():
    for path in (S1, S2):
        bgr = load_bgr(path)
        box = locate_regions(path, bgr)["regions"]["expiry"]
        d = decide_field("expiry", "01/2030", False, crop_quality(bgr, box))
        assert d["status"] == "needs_check"


def test_quality_meter_detects_tricky_conditions():
    q3 = overall_quality(load_bgr(S3))
    assert q3["glare_streak"]["detected"] is True
    assert q3["brightness_label"] == "Low light"
    q1 = overall_quality(load_bgr(S1))
    assert q1["glare_streak"]["detected"] is False


def _analysis_stub(statuses):
    return {"fields": [{"key": k, "value": v, "status": s} for k, (v, s) in statuses.items()]}


def test_confirm_and_correct_flow():
    review = new_review(_analysis_stub({
        "drug_name": ("Metformin HCl", "needs_check"),
        "strength": ("850 mg", "needs_check"),
        "expiry": ("11/2027", "needs_check"),
        "dosage": ("1 tablet twice daily with meals", "needs_check"),
    }))
    assert not can_sign_off(review)
    for k in ("drug_name", "strength", "expiry"):
        confirm(review, k)
    assert not can_sign_off(review)
    correct(review, "dosage", "1 tablet twice daily with food")
    assert review["dosage"]["human"] == "corrected"
    assert can_sign_off(review)


def test_unreadable_field_cannot_be_confirmed_but_can_be_corrected():
    review = new_review(_analysis_stub({
        "drug_name": ("Artemether-Lumefantrine", "needs_check"),
        "strength": ("20/120 mg", "needs_check"),
        "expiry": (None, "unreadable"),
        "dosage": ("4 tablets twice daily for 3 days", "needs_check"),
    }))
    with pytest.raises(ValueError):
        confirm(review, "expiry")
    for k in ("drug_name", "strength", "dosage"):
        confirm(review, k)
    assert not can_sign_off(review)
    correct(review, "expiry", "03/2027")
    assert can_sign_off(review)


@pytest.fixture(scope="module")
def client():
    os.environ["LABELCHECK_SKIP_PRELOAD"] = "1"
    from labelcheck.server import app
    with TestClient(app) as c:
        yield c


def test_health_and_samples(client):
    h = client.get("/api/health").json()
    assert h["ok"] and h["model_id"].startswith("qvac/VisionPsy2")
    ids = [s["id"] for s in client.get("/api/samples").json()]
    assert ids == ["amoxicillin", "metformin", "tricky"]
    assert client.get("/").status_code == 200


def test_analyze_requires_input(client):
    assert client.post("/api/analyze").status_code == 400
    assert client.post("/api/analyze", data={"sample": "nope"}).status_code == 404


def test_upload_rejects_non_image(client):
    r = client.post("/api/analyze", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400


@pytest.mark.model
def test_real_model_three_samples(client):
    results = {}
    for sid in ("amoxicillin", "metformin", "tricky"):
        r = client.post("/api/analyze", data={"sample": sid})
        assert r.status_code == 200, r.text
        results[sid] = r.json()
        assert results[sid]["analysis"]["model"]["raw"].strip()

    f1 = {f["key"]: f for f in results["amoxicillin"]["analysis"]["fields"]}
    assert f1["expiry"]["value"] == "08/2028"
    assert f1["strength"]["value"] == "500 mg"
    assert "Amoxicillin" in f1["drug_name"]["value"]
    assert f1["dosage"]["value"] == "1 capsule every 8 hours"

    f2 = {f["key"]: f for f in results["metformin"]["analysis"]["fields"]}
    assert f2["expiry"]["value"] == "11/2027"
    assert f2["dosage"]["value"] == "1 tablet twice daily with meals"

    s3 = results["tricky"]
    f3 = {f["key"]: f for f in s3["analysis"]["fields"]}
    assert f3["expiry"]["status"] == "unreadable"
    assert f3["expiry"]["value"] is None
    assert s3["analysis"]["signoff_blocked"] is True
    sid = s3["session_id"]
    assert client.post("/api/review/confirm", json={"session_id": sid, "field": "expiry"}).status_code == 409
    assert client.post("/api/review/signoff", json={"session_id": sid}).status_code == 409

    sid1 = results["amoxicillin"]["session_id"]
    data = None
    for k in ("drug_name", "strength", "expiry", "dosage"):
        data = client.post("/api/review/confirm", json={"session_id": sid1, "field": k}).json()
    assert data["can_sign_off"] is True
    assert client.post("/api/review/signoff", json={"session_id": sid1}).json()["signed_off"] is True


@pytest.mark.model
def test_real_model_upload_path(client):
    buf = io.BytesIO()
    Image.open(S2).save(buf, "PNG")
    r = client.post("/api/analyze", files={"file": ("upload.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200
    fields = {f["key"]: f["value"] for f in r.json()["analysis"]["fields"]}
    assert fields["expiry"] == "11/2027"
