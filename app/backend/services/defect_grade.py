"""Defect grade of a walkthrough on a five-level scale, from the classes of the defects found in it:

    A  no defects found
    B  moderate defects (door scratches, small wall marks, window holes ...)
    C  heavy defects - more work needed (large ceiling / floor discoloration, damage, cracks ...)
    D  severe defects - major repair needed
    E  critical defects - not fit for use as it is

The scale and the grade of every defect class are data, not code: "grades" and "class_grade" in the detector's
detector.json. A walkthrough gets the worst grade among its findings; no findings = the first (best) grade.
Returns None when the active detector has no "class_grade" (then the rule-engine grade is shown).
"""
from __future__ import annotations

import json
from collections import Counter

from backend.config.settings import Settings

# used when detector.json does not carry its own "grades"; best first
LABELS = {"A": "No defects", "B": "Moderate defects", "C": "Heavy defects - more work needed",
          "D": "Severe defects - major repair needed", "E": "Critical defects - not fit for use as it is"}


def _norm(s: str) -> str:
    return str(s or "").strip().lower().replace(" ", "_")


def class_grades(s: Settings) -> tuple[dict[tuple[str, str], str], dict[str, str], str] | None:
    """({(component, defect type): grade}, {grade: label} best first, model folder name) of the PaliGemma 2
    detector, when PI_LOCATE_BACKEND uses it and its model has grades."""
    from backend.services.paligemma_service import paligemma_dir
    if "paligemma" not in (n.strip() for n in s.locate_backend.split("+")):
        return None
    model = s.paligemma_adapter
    f = paligemma_dir(s) / "models" / model / "detector.json"
    if not f.exists():
        return None
    meta = json.loads(f.read_text(encoding="utf-8"))
    grades = meta.get("class_grade")
    if not grades:
        return None
    keys = meta.get("class_keys", {})
    table = {(_norm(keys[n][0]), _norm(keys[n][1])): g for n, g in grades.items() if n in keys}
    return table, dict(meta.get("grades") or LABELS), model


def assess(findings: list[dict], s: Settings) -> dict | None:
    """findings: [{"component": key, "defect": type}] of one walkthrough."""
    cg = class_grades(s)
    if cg is None:
        return None
    table, labels, model = cg
    best, *worse = labels                                   # scale, best first: A, then B ... E
    per: dict[str, Counter] = {g: Counter() for g in worse}
    for x in findings:
        comp, typ = _norm(x.get("component")), _norm(x.get("defect"))
        g = table.get((comp, typ), worse[0])              # a defect the grade classes do not know counts as the mildest
        per[g if g in per else worse[0]][f"{comp} {typ}".replace("_", " ")] += 1
    worst_first = worse[::-1]
    grade = next((g for g in worst_first if per[g]), best)
    reasons = [f"Grade {g} defects: " + ", ".join(f"{n} x{k}" for n, k in per[g].most_common()) for g in worst_first if per[g]]
    return {"grade": grade, "label": labels[grade], "reasons": reasons or ["No defects found in the inspected frames"],
            **{f"grade_{g}_findings": sum(per[g].values()) for g in worse}, "model": model}
