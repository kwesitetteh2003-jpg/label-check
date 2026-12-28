"""Human verification state: confirm, correct, and sign-off rules."""
from __future__ import annotations

from .quality import FIELDS


def new_review(analysis: dict) -> dict:
    return {
        f["key"]: {
            "value": f["value"],
            "status": f["status"],
            "human": None,  # None | "confirmed" | "corrected"
        }
        for f in analysis["fields"]
    }


def confirm(review: dict, key: str) -> dict:
    if key not in review:
        raise KeyError(key)
    item = review[key]
    if item["status"] == "unreadable" and not item["value"]:
        raise ValueError("This field is unreadable. Retake the photo or type the value from the pack.")
    if not item["value"]:
        raise ValueError("Nothing to confirm. Type the value first.")
    item["status"] = "verified"
    item["human"] = "confirmed"
    return review


def correct(review: dict, key: str, value: str) -> dict:
    if key not in review:
        raise KeyError(key)
    value = (value or "").strip()
    if not value:
        raise ValueError("Correction cannot be empty.")
    item = review[key]
    item["value"] = value
    item["status"] = "verified"
    item["human"] = "corrected"
    return review


def can_sign_off(review: dict) -> bool:
    return all(review[k]["status"] == "verified" for k in FIELDS)
