#!/usr/bin/env python3
"""Run the three bundled samples through the real VisionPsy2 model and save the outputs.

Usage: python scripts/run_samples.py
Writes results/sample_runs.json (raw model text, parsed fields, decisions, latency).
"""
from __future__ import annotations

import json
import os
import platform
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from labelcheck import model  # noqa: E402
from labelcheck.pipeline import analyze  # noqa: E402
from labelcheck.review import can_sign_off, confirm, new_review  # noqa: E402

SAMPLES = [
    "samples/sample_amoxicillin_clear.png",
    "samples/sample_metformin_clear.png",
    "samples/sample_tricky_blurry.png",
]


def main() -> None:
    import torch
    import transformers

    model.load()
    runs = []
    for rel in SAMPLES:
        a = analyze(os.path.join(ROOT, rel))
        review = new_review(a)
        # Simulate the pharmacist confirming every readable field.
        for f in a["fields"]:
            if review[f["key"]]["status"] == "needs_check" and review[f["key"]]["value"]:
                confirm(review, f["key"])
        runs.append({
            "image": rel,
            "raw_model_answer": a["model"]["raw"],
            "model_latency_s": a["model"]["latency_s"],
            "total_s": a["total_s"],
            "batch": a["batch"],
            "quality": {k: a["quality"][k] for k in ("sharpness_label", "sharpness_score", "glare_label", "brightness_label")},
            "fields": [{k: f[k] for k in ("key", "model_value", "value", "status", "reason", "crop_quality")} for f in a["fields"]],
            "review_after_confirming_readable_fields": review,
            "can_sign_off": can_sign_off(review),
        })
        print(f"== {rel}  model {a['model']['latency_s']} s")
        print(a["model"]["raw"])
        for f in a["fields"]:
            print(f"   {f['key']:10s} {str(f['value']):40s} {f['status']}")
    out = {
        "model_id": model.MODEL_ID,
        "device": "CPU",
        "cpu": platform.processor() or platform.machine(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "prompt": model.TRANSCRIBE_PROMPT,
        "decoding": "greedy (do_sample=False), bfloat16, enable_thinking=False",
        "runs": runs,
    }
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "sample_runs.json"), "w") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print("wrote results/sample_runs.json")


if __name__ == "__main__":
    main()
