"""FastAPI server: serves the Label Check UI and runs real VisionPsy2 locally."""
from __future__ import annotations

import os
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import model
from .pipeline import analyze
from .review import can_sign_off, confirm, correct, new_review

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES_DIR = os.path.join(ROOT, "samples")
STATIC_DIR = os.path.join(ROOT, "static")

SAMPLES = {
    "amoxicillin": {"file": "sample_amoxicillin_clear.png", "title": "Sample 1 · Clear box",
                    "subtitle": "Amoxil-Sample · Amoxicillin 500 mg"},
    "metformin": {"file": "sample_metformin_clear.png", "title": "Sample 2 · Bottle label",
                  "subtitle": "Metformin HCl 850 mg"},
    "tricky": {"file": "sample_tricky_blurry.png", "title": "Sample 3 · Blurry + glare",
               "subtitle": "Low light, expiry obscured"},
}

SESSIONS: dict[str, dict] = {}
ALLOWED = {".png", ".jpg", ".jpeg", ".webp"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.environ.get("LABELCHECK_SKIP_PRELOAD") != "1":
        threading.Thread(target=model.load, daemon=True).start()
    yield


app = FastAPI(title="Label Check", lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/health")
def health():
    return {"ok": True, "model_id": model.MODEL_ID, "model_loaded": model.is_loaded(),
            "device": "cpu", "privacy": "100% on-device · zero cloud upload"}


@app.get("/api/samples")
def samples():
    return [{"id": k, **v, "url": f"/samples/{v['file']}"} for k, v in SAMPLES.items()]


def _session_payload(sid: str) -> dict:
    s = SESSIONS[sid]
    review = s["review"]
    return {"session_id": sid, "analysis": s["analysis"], "review": review,
            "can_sign_off": can_sign_off(review), "signed_off": s.get("signed_off", False)}


@app.post("/api/analyze")
async def api_analyze(file: UploadFile | None = File(None), sample: str | None = Form(None)):
    if sample:
        if sample not in SAMPLES:
            raise HTTPException(404, "Unknown sample")
        path = os.path.join(SAMPLES_DIR, SAMPLES[sample]["file"])
        tmp = None
    elif file is not None:
        ext = os.path.splitext(file.filename or "")[1].lower()
        if ext not in ALLOWED:
            raise HTTPException(400, "Please upload a PNG, JPEG or WebP photo.")
        data = await file.read()
        if len(data) > 25 * 1024 * 1024:
            raise HTTPException(400, "Image too large (max 25 MB).")
        fd, path = tempfile.mkstemp(suffix=ext)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        tmp = path
    else:
        raise HTTPException(400, "Provide a sample id or an image file.")
    try:
        analysis = analyze(path)
    except Exception as exc:  # unreadable upload etc.
        raise HTTPException(422, f"Could not analyze this image: {exc}") from exc
    finally:
        if sample is None and tmp and os.path.exists(tmp):
            os.remove(tmp)
    analysis["source"] = {"sample": sample} if sample else {"upload": file.filename}
    sid = uuid.uuid4().hex[:12]
    SESSIONS[sid] = {"analysis": analysis, "review": new_review(analysis), "signed_off": False}
    return _session_payload(sid)


class ReviewAction(BaseModel):
    session_id: str
    field: str
    value: str | None = None


def _get(sid: str) -> dict:
    if sid not in SESSIONS:
        raise HTTPException(404, "Unknown session")
    return SESSIONS[sid]


@app.post("/api/review/confirm")
def api_confirm(body: ReviewAction):
    s = _get(body.session_id)
    try:
        confirm(s["review"], body.field)
    except KeyError:
        raise HTTPException(404, "Unknown field")
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    s["signed_off"] = False
    return _session_payload(body.session_id)


@app.post("/api/review/correct")
def api_correct(body: ReviewAction):
    s = _get(body.session_id)
    try:
        correct(s["review"], body.field, body.value or "")
    except KeyError:
        raise HTTPException(404, "Unknown field")
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    s["signed_off"] = False
    return _session_payload(body.session_id)


class SessionRef(BaseModel):
    session_id: str


@app.post("/api/review/signoff")
def api_signoff(body: SessionRef):
    s = _get(body.session_id)
    if not can_sign_off(s["review"]):
        raise HTTPException(409, "Sign-off is blocked until every field is confirmed or corrected.")
    s["signed_off"] = True
    return _session_payload(body.session_id)


@app.get("/api/session/{sid}")
def api_session(sid: str):
    _get(sid)
    return _session_payload(sid)


app.mount("/samples", StaticFiles(directory=SAMPLES_DIR), name="samples")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
