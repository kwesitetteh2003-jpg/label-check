"""Real on-device QVAC VisionPsy2 inference (Hugging Face Transformers, CPU)."""
from __future__ import annotations

import os
import threading
import time

MODEL_ID = os.environ.get("LABELCHECK_MODEL", "qvac/VisionPsy2-490M")

# Raw transcription prompt. VisionPsy2 is asked to copy printed lines and to mark
# anything it cannot read, rather than to fill a JSON schema (which made the
# 490M model confuse "dosage" with pack size on one sample; see RESULTS.md).
TRANSCRIBE_PROMPT = (
    "Transcribe every line of text printed on this medicine label, one line per line, "
    "exactly as printed. If any text is too blurred to read, write [unreadable] in its place."
)

_lock = threading.Lock()
_state: dict = {"model": None, "processor": None, "load_s": None, "error": None}


def load() -> None:
    if _state["model"] is not None:
        return
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.set_num_threads(int(os.environ.get("LABELCHECK_THREADS", "8")))
    t = time.time()
    _state["processor"] = AutoProcessor.from_pretrained(MODEL_ID)
    m = AutoModelForImageTextToText.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    m.eval()
    _state["model"] = m
    _state["load_s"] = round(time.time() - t, 2)


def is_loaded() -> bool:
    return _state["model"] is not None


def transcribe(image_path: str, max_side: int = 1280) -> dict:
    """Run VisionPsy2 on one image. Returns raw text, latency and token counts."""
    import torch
    from PIL import Image

    with _lock:
        load()
        processor, model = _state["processor"], _state["model"]
        img = Image.open(image_path).convert("RGB")
        scale = min(1.0, max_side / max(img.size))
        if scale < 1.0:
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": img},
            {"type": "text", "text": TRANSCRIBE_PROMPT},
        ]}]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", enable_thinking=False,
        )
        t = time.time()
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        latency = time.time() - t
        n_in = inputs["input_ids"].shape[1]
        text = processor.decode(out[0, n_in:], skip_special_tokens=True).strip()
        return {
            "raw": text,
            "latency_s": round(latency, 2),
            "input_tokens": int(n_in),
            "output_tokens": int(out.shape[1] - n_in),
            "model_id": MODEL_ID,
            "image_sent_size": list(img.size),
        }
