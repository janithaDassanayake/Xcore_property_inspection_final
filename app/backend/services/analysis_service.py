"""Gemini analysis: summary, per-finding analysis, insurance / lending view, action plan, site-visit questions.

Runs automatically after each photo inspection (pipeline finalize stage) and once per video walkthrough
(scripts/inspect_walkthrough.py); can be regenerated from the UI. Gemini only EXPLAINS the record: the
detected / needs-review states, grade, costs and decision come from the rule + risk engines and are passed
in read-only. Issue ids Gemini mentions are checked against the record; unknown ids are dropped.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from typing import Any

from backend.config.settings import Settings
from backend.services.json_utils import extract_json

log = logging.getLogger(__name__)

RULES = """You are a senior property inspector writing for property owners, insurers, mortgage valuers and claims handlers.
Work ONLY from the record below. It was produced by a vision pipeline (Gemini scene, PaliGemma 2 boxes,
Gemma 4 verification), a deterministic rule engine and a risk engine. Rules:
- Never change or contradict a finding's state, the grade, the costs or the decision - explain them.
- Never invent defects, measurements, costs or values. Use only issue ids that appear in the record.
- NEEDS_REVIEW / MANUAL_CHECK_REQUIRED / UNKNOWN findings are unconfirmed: say a person must check them.
- Possible causes are hypotheses ("may indicate", "commonly caused by"); never state a root cause as fact.
- Never declare a structure safe or unsafe; recommend a qualified surveyor / engineer where relevant.
- Costs and valuation effects are indicative ranges from configurable rules, not quotes. Currency: {currency}.
- Plain, practical English. No marketing language."""

_STR = {"type": "string"}
SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "headline": {"type": "string", "description": "one sentence, max 20 words"},
        "executive_summary": {"type": "string", "description": "3-5 sentences: condition, main issues, decision"},
        "condition_overview": {"type": "string", "description": "2-4 sentences on overall visible condition"},
        "findings_analysis": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "issue_id": _STR, "title": _STR,
                "what_we_see": {"type": "string", "description": "1-2 sentences"},
                "possible_causes": {"type": "array", "items": _STR},
                "if_ignored": {"type": "string", "description": "likely consequence if not addressed"},
                "urgency": {"type": "string", "enum": ["urgent", "soon", "plan", "monitor", "verify_first"]},
                "recommended_action": _STR,
                "who": {"type": "string", "enum": ["owner", "contractor", "specialist", "surveyor"]},
            },
            "required": ["issue_id", "title", "what_we_see", "urgency", "recommended_action", "who"]}},
        "insurance_view": {"type": "string", "description": "perils, premium loading, claim relevance"},
        "lending_valuation_view": {"type": "string", "description": "collateral risk, valuation impact, retention"},
        "evidence_quality": {"type": "string", "description": "image quality, coverage, integrity flags"},
        "action_plan": {"type": "array", "items": {
            "type": "object",
            "properties": {"priority": {"type": "integer"}, "action": _STR,
                           "who": {"type": "string", "enum": ["owner", "contractor", "specialist", "surveyor", "underwriter"]},
                           "timeframe": _STR},
            "required": ["priority", "action", "who", "timeframe"]}},
        "site_visit_questions": {"type": "array", "items": _STR},
        "limitations": {"type": "array", "items": _STR},
    },
    "required": ["headline", "executive_summary", "condition_overview", "findings_analysis", "insurance_view",
                 "lending_valuation_view", "evidence_quality", "action_plan", "site_visit_questions", "limitations"],
}

PHOTO_TASK = """Write the inspection analysis for this ONE photo as JSON matching the schema.
findings_analysis: one entry per finding in the record (skip none, add none), most serious first.
action_plan: 2-6 steps, priority 1 = first. site_visit_questions: 2-5. limitations: 1-4."""

WALK_TASK = """Write the PROPERTY analysis for this video walkthrough as JSON matching the schema.
findings_analysis: one entry per finding in the record (skip none, add none), most serious first.
evidence_quality must cover the AI-inspected coverage and the gaps that must be re-filmed.
action_plan: 3-8 steps, priority 1 = first (include re-filming gaps if coverage is incomplete).
site_visit_questions: 3-6. limitations: 1-4."""


def gemini_ready(s: Settings) -> bool:
    if s.mock_models or s.vlm_backend == "mock":
        return True
    if s.vlm_backend != "gemini":
        return False
    return bool(s.gemini_vertex or s.gemini_api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def photo_record(ins) -> dict:
    return {"inspection_id": ins.inspection_id, "property_id": ins.property_id, "room": ins.room_label or ins.room,
            "image": ins.source_image,
            "image_quality": ins.image_quality.model_dump() if ins.image_quality else None,
            "components": [{"component": c.label, "status": c.visible_state.value, "summary": c.visible_summary}
                           for c in ins.components],
            "findings": [{"issue_id": d.issue_id, "component": d.component_label, "defect": d.defect.label,
                          "severity": d.defect.severity, "state": d.state.value, "description": d.description,
                          "review_reasons": d.review_reasons, "professional_review": d.professional_review}
                         for d in ins.detections],
            "manual_checks": ins.manual_checks, "unknown_items": ins.unknown_items,
            "risk": ins.risk, "integrity": ins.integrity}


def walkthrough_record(w: dict) -> dict:
    rec = {k: w.get(k) for k in ("name", "property_id", "duration_s", "rooms", "risk", "gaps", "warnings")}
    rec["coverage"] = (w.get("coverage") or {}).get("overall")
    rec["coverage_by_surface"] = {k: {kk: v.get(kk) for kk in ("label", "seen_pct", "inspectable_pct", "inspected_pct")}
                                  for k, v in ((w.get("coverage") or {}).get("by_group") or {}).items()}
    rec["findings"] = [{k: x.get(k) for k in ("issue_id", "component", "defect", "severity", "state",
                                                "surface_label", "time_s", "description")}
                       for x in w.get("findings", [])]
    return rec


def _clean(a: dict, record: dict, model: str) -> dict:
    ids = {f.get("issue_id") for f in record.get("findings", [])}
    a = {k: a.get(k) for k in SCHEMA["properties"]}
    for k in ("findings_analysis", "action_plan", "site_visit_questions", "limitations"):
        a[k] = [x for x in (a.get(k) or []) if x]
    a["findings_analysis"] = [f for f in a["findings_analysis"] if isinstance(f, dict) and f.get("issue_id") in ids]
    a["action_plan"] = sorted([x for x in a["action_plan"] if isinstance(x, dict)], key=lambda x: x.get("priority") or 99)
    for k in ("headline", "executive_summary", "condition_overview", "insurance_view", "lending_valuation_view",
              "evidence_quality"):
        a[k] = str(a.get(k) or "").strip()
    a["model"], a["generated_at"] = model, datetime.now().isoformat(timespec="seconds")
    return a


def _mock(record: dict) -> dict:
    fs = record.get("findings", [])
    r = record.get("risk") or {}
    return {"headline": f"Mock analysis: {len(fs)} finding(s), grade {r.get('grade', '?')}.",
            "executive_summary": "Mock Gemini analysis generated without a model (PI_MOCK_MODELS=1).",
            "condition_overview": "Mock overview.",
            "findings_analysis": [{"issue_id": f["issue_id"], "title": f"{f.get('component')} - {f.get('defect')}",
                                   "what_we_see": f.get("description") or "-", "possible_causes": ["mock cause"],
                                   "if_ignored": "mock", "urgency": "verify_first" if f.get("state") != "DETECTED" else "soon",
                                   "recommended_action": "Have a person check it.", "who": "surveyor"} for f in fs],
            "insurance_view": "Mock.", "lending_valuation_view": "Mock.", "evidence_quality": "Mock.",
            "action_plan": [{"priority": 1, "action": "Review the findings on site.", "who": "surveyor", "timeframe": "within 2 weeks"}],
            "site_visit_questions": ["Mock question?"], "limitations": ["Mock analysis."]}


def analyze(record: dict, task: str, text_vlm, s: Settings, images=None) -> dict:
    """One Gemini call -> validated analysis dict. Raises on model / parse errors."""
    if s.mock_models or getattr(text_vlm, "name", "") == "mock":
        return _clean(_mock(record), record, "mock")
    prompt = (RULES.format(currency=s.currency) + "\n\nRECORD:\n" + json.dumps(record, default=str)[:60000]
              + "\n\nTASK:\n" + task)
    raw = text_vlm.text(prompt, images, max_tokens=4096, schema=SCHEMA)
    a = extract_json(raw) if isinstance(raw, str) else raw
    if not isinstance(a, dict) or not a.get("executive_summary"):
        raise ValueError(f"Gemini returned no analysis: {str(raw)[:200]}")
    return _clean(a, record, getattr(text_vlm, "model_name", s.gemini_model))


def analyze_inspection(ins, text_vlm, s: Settings, images=None) -> dict:
    return analyze(photo_record(ins), PHOTO_TASK, text_vlm, s, images)


def analyze_walkthrough(w: dict, text_vlm, s: Settings) -> dict:
    return analyze(walkthrough_record(w), WALK_TASK, text_vlm, s)


def to_markdown(a: dict | None) -> list[str]:
    if not a:
        return []
    L = ["## Gemini analysis", "", f"**{a.get('headline', '')}**", "", a.get("executive_summary", ""), ""]
    if a.get("condition_overview"):
        L += ["### Condition", "", a["condition_overview"], ""]
    if a.get("findings_analysis"):
        L += ["### Findings analysis", ""]
        for f in a["findings_analysis"]:
            L += [f"- **#{f['issue_id']} {f.get('title', '')}** ({f.get('urgency', '')}, {f.get('who', '')}): "
                  f"{f.get('what_we_see', '')} Possible causes: {', '.join(f.get('possible_causes') or []) or '-'}. "
                  f"If ignored: {f.get('if_ignored') or '-'}. Action: {f.get('recommended_action', '')}"]
        L.append("")
    for k, t in (("insurance_view", "Insurance view"), ("lending_valuation_view", "Lending / valuation view"),
                 ("evidence_quality", "Evidence quality")):
        if a.get(k):
            L += [f"### {t}", "", a[k], ""]
    if a.get("action_plan"):
        L += ["### Action plan", ""] + [f"{x.get('priority')}. {x.get('action')} — {x.get('who')}, {x.get('timeframe')}"
                                         for x in a["action_plan"]] + [""]
    if a.get("site_visit_questions"):
        L += ["### Questions for the site visit", ""] + [f"- {q}" for q in a["site_visit_questions"]] + [""]
    if a.get("limitations"):
        L += ["### Limitations", ""] + [f"- {q}" for q in a["limitations"]] + [""]
    L += [f"_Written by {a.get('model', 'Gemini')} on {a.get('generated_at', '')}; it explains, but does not change, "
          f"the rule-engine results._", ""]
    return L
