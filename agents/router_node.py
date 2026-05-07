"""
router_node.py — Clinical Router Node

Deterministic routing based on clinical signals. Routes each patient to the
correct clinical manual using rule-based triage logic — no LLM needed here.

Priority order (highest to lowest):
  1. Sepsis signals     → Sepsis manual (life-threatening, immediate)
  2. Hypertension       → Hypertension manual (primary presenting condition)
  3. Throat / URI       → WHO AWaRe Antibiotics (antibiotic stewardship)
  4. Diabetes isolated  → Diabetes medicines manual
  5. Unknown            → Flagged for human review
"""

import re
from agents.state import AuditorState, ManualType


# ─── Clinical Signal Extractors ───────────────────────────────────────────────

def _has_sepsis_signals(state: AuditorState) -> tuple[bool, str]:
    """
    Detect sepsis/septic shock using:
      - NEWS-2 compatible vitals thresholds
      - Lab markers (lactate ≥ 2, high WBC, raised procalcitonin)
      - Presenting complaint keywords
    """
    vitals = state["patient_record"].get("vitals", {})
    labs   = state["patient_record"].get("lab_results", {})
    complaint = state["patient_record"].get("presenting_complaint", "").lower()
    comorbidities = [c.lower() for c in state["patient_record"].get("comorbidities", [])]

    reasons = []

    # Vital sign thresholds (NICE Sepsis NG51 criteria)
    sbp = vitals.get("blood_pressure_systolic", 120)
    rr  = vitals.get("respiratory_rate", 14)
    hr  = vitals.get("heart_rate", 70)
    spo2 = vitals.get("oxygen_saturation", 98)
    temp = vitals.get("temperature_celsius", 36.8)

    if sbp < 90:
        reasons.append(f"Hypotension (SBP {sbp} mmHg < 90)")
    if rr >= 25:
        reasons.append(f"Tachypnoea (RR {rr} ≥ 25)")
    if hr >= 110:
        reasons.append(f"Tachycardia (HR {hr} ≥ 110)")
    if spo2 < 94:
        reasons.append(f"Hypoxia (SpO₂ {spo2}% < 94)")
    if temp >= 38.3 or temp < 36.0:
        reasons.append(f"Abnormal temperature ({temp}°C)")

    # Lab markers
    lactate = labs.get("lactate", 0)
    wbc     = labs.get("WBC", 8)
    pct     = labs.get("procalcitonin", 0)

    if lactate >= 2.0:
        reasons.append(f"Elevated lactate ({lactate} mmol/L ≥ 2.0)")
    if wbc > 12 or wbc < 4:
        reasons.append(f"Abnormal WBC ({wbc} ×10⁹/L)")
    if pct > 2.0:
        reasons.append(f"Raised procalcitonin ({pct} ng/mL)")

    # Keyword screening of complaint
    sepsis_keywords = [
        "sepsis", "septic", "infection", "confusion", "altered mental",
        "fever", "rigors", "hypotension", "shock", "uti", "pneumonia",
        "bacteraemia", "meningitis", "peritonitis"
    ]
    found_keywords = [kw for kw in sepsis_keywords if kw in complaint]
    if found_keywords:
        reasons.append(f"Sepsis keywords in complaint: {', '.join(found_keywords)}")

    # Require ≥ 2 clinical signals to route to sepsis (avoid over-routing)
    is_sepsis = len(reasons) >= 2
    rationale = "; ".join(reasons) if reasons else "No sepsis signals"
    return is_sepsis, rationale


def _has_hypertension(state: AuditorState) -> tuple[bool, str]:
    """Detect hypertension using BP readings and stated diagnosis."""
    vitals = state["patient_record"].get("vitals", {})
    complaint = state["patient_record"].get("presenting_complaint", "").lower()
    plan_dx = state["patient_record"].get("proposed_plan", {}).get("diagnosis", "").lower()

    sbp = vitals.get("blood_pressure_systolic", 0)
    dbp = vitals.get("blood_pressure_diastolic", 0)

    reasons = []
    if sbp >= 140:
        reasons.append(f"Elevated SBP {sbp} mmHg (≥140)")
    if dbp >= 90:
        reasons.append(f"Elevated DBP {dbp} mmHg (≥90)")
    if "hypertension" in complaint or "blood pressure" in complaint:
        reasons.append("Hypertension in presenting complaint")
    if "hypertension" in plan_dx:
        reasons.append("Hypertension stated in proposed diagnosis")

    is_htn = len(reasons) >= 1
    return is_htn, "; ".join(reasons) if reasons else "No hypertension signals"


def _has_throat_infection(state: AuditorState) -> tuple[bool, str]:
    """Detect sore throat / upper respiratory infection."""
    complaint = state["patient_record"].get("presenting_complaint", "").lower()
    plan_dx   = state["patient_record"].get("proposed_plan", {}).get("diagnosis", "").lower()
    plan_meds = " ".join(state["patient_record"].get("proposed_plan", {}).get("medications", [])).lower()

    keywords = ["sore throat", "pharyngitis", "tonsil", "strep", "upper respiratory", "uri", "throat"]
    found_in_complaint = [kw for kw in keywords if kw in complaint]
    found_in_dx        = [kw for kw in keywords if kw in plan_dx]

    reasons = []
    if found_in_complaint:
        reasons.append(f"Throat symptoms: {', '.join(found_in_complaint)}")
    if found_in_dx:
        reasons.append(f"Throat diagnosis: {', '.join(found_in_dx)}")

    # Also trigger if antibiotics are prescribed for non-sepsis patient
    antibiotic_keywords = ["amoxicillin", "penicillin", "azithromycin", "clarithromycin", "cefalexin"]
    prescribed_abx = [ab for ab in antibiotic_keywords if ab in plan_meds]
    if prescribed_abx and not found_in_complaint:
        reasons.append(f"Antibiotics prescribed ({', '.join(prescribed_abx)}) — checking WHO AWaRe appropriateness")

    return bool(reasons), "; ".join(reasons) if reasons else "No throat infection signals"


def _has_diabetes_concern(state: AuditorState) -> tuple[bool, str]:
    """Detect isolated diabetes management concern."""
    comorbidities = [c.lower() for c in state["patient_record"].get("comorbidities", [])]
    plan_meds = " ".join(state["patient_record"].get("proposed_plan", {}).get("medications", [])).lower()
    hba1c = state["patient_record"].get("lab_results", {}).get("HbA1c", 0)

    reasons = []
    if any("diabetes" in c for c in comorbidities):
        reasons.append("Diabetes in comorbidities")
    if hba1c > 7.0:
        reasons.append(f"Elevated HbA1c ({hba1c}%)")

    diabetes_meds = ["metformin", "sitagliptin", "empagliflozin", "dapagliflozin",
                     "semaglutide", "liraglutide", "glipizide", "glibenclamide", "insulin"]
    found_meds = [m for m in diabetes_meds if m in plan_meds]
    if found_meds:
        reasons.append(f"Diabetes medications in plan: {', '.join(found_meds)}")

    return bool(reasons), "; ".join(reasons) if reasons else "No diabetes signals"


# ─── Query Builder ────────────────────────────────────────────────────────────

def _build_retrieval_query(state: AuditorState, manual_type: ManualType) -> str:
    """
    Construct a precise structural query for PageIndex retrieval.
    Focuses on section headers and protocol titles rather than patient vitals.
    """
    p = state["patient_record"]
    comorbidities = [c.lower() for c in p.get("comorbidities", [])]
    
    # ─── Clinical Logic Branching ─────────────────────────────────────────────
    has_dm  = any("diabetes" in c for c in comorbidities)
    has_ckd = any("ckd" in c or "kidney" in c for c in comorbidities)
    age     = p.get("age", 0)

    # ─── Hypertension Manual (NICE/ESH Style) ────────────────────────────────
    if manual_type == "hypertension":
        if has_dm:
            return "Hypertension in type 2 diabetes management algorithm"
        if has_ckd:
            return "Chronic kidney disease and blood pressure control"
        if age >= 80:
            return "Hypertension treatment for people aged 80 and over"
        return "Step 1 antihypertensive drug treatment algorithm"

    # ─── Sepsis Manual (NICE NG51 / Surviving Sepsis) ────────────────────────
    elif manual_type == "sepsis":
        # We want the risk table or the "Sepsis Six" protocol
        return "Sepsis risk stratification and high risk criteria"

    # ─── Antibiotics Manual (WHO AWaRe / NICE) ───────────────────────────────
    elif manual_type == "antibiotics":
        complaint = p.get("presenting_complaint", "infection").lower()
        # Structural search for the specific pathology
        if "throat" in complaint or "pharyngitis" in complaint:
            return "WHO AWaRe antibiotic choice for sore throat and pharyngitis"
        if "uti" in complaint or "urinary" in complaint:
            return "WHO AWaRe antibiotic choice for urinary tract infection"
        return f"WHO AWaRe management of {complaint}"

    # ─── Diabetes Manual ─────────────────────────────────────────────────────
    elif manual_type == "diabetes":
        if has_ckd:
            return "Diabetes treatment with chronic kidney disease"
        return "Stepwise glucose lowering therapy for type 2 diabetes"

    # ─── Drug Interactions ───────────────────────────────────────────────────
    elif manual_type == "drug_interaction":
        meds = p.get("proposed_plan", {}).get("medications", [])
        if meds:
            return f"Drug-drug interactions for {', '.join(meds[:2])}"
        return "Contraindications and drug interactions"

    # ─── Fallback ─────────────────────────────────────────────────────────────
    return p.get("presenting_complaint", "clinical management protocol")


# ─── Main Router Node ─────────────────────────────────────────────────────────

def router_node(state: AuditorState) -> AuditorState:
    """
    LangGraph node: Route patient to the correct clinical manual.

    Priority order:
      1. Sepsis (life-threatening)
      2. Hypertension (primary complaint)
      3. Throat infection / antibiotic decision
      4. Diabetes management
      5. Unknown
    """
    log = list(state.get("processing_log", []))
    log.append(f"[ROUTER] Processing patient: {state['patient_record'].get('id')}")

    # ── Priority 1: Sepsis ────────────────────────────────────────────────────
    is_sepsis, sepsis_reason = _has_sepsis_signals(state)
    if is_sepsis:
        # Match from image_63a09d.png: suspected-sepsis-managing-and-evaluating-risk.pdf
        manual: ManualType = "suspected-sepsis-managing-and-evaluating-risk"
        rationale = f"SEPSIS pathway triggered — {sepsis_reason}"
        log.append(f"[ROUTER] → Sepsis manual: {rationale}")
        return {
            **state,
            "routing_decision": manual,
            "routing_rationale": rationale,
            "retrieval_query": _build_retrieval_query(state, manual),
            "processing_log": log,
        }

    # ── Priority 2: Hypertension ──────────────────────────────────────────────
    is_htn, htn_reason = _has_hypertension(state)
    if is_htn:
        # Match from image_63a09d.png: hypertension-in-adults-diagnosis-and-management.pdf
        manual = "hypertension-in-adults-diagnosis-and-management"
        rationale = f"Hypertension pathway — {htn_reason}"
        log.append(f"[ROUTER] → Hypertension manual: {rationale}")
        return {
            **state,
            "routing_decision": manual,
            "routing_rationale": rationale,
            "retrieval_query": _build_retrieval_query(state, manual),
            "processing_log": log,
        }

    # ── Priority 3: Throat / Antibiotic ───────────────────────────────────────
    is_throat, throat_reason = _has_throat_infection(state)
    if is_throat:
        # Match from image_63a09d.png: WHO AWaRe Antibiotic Book (Summary).pdf
        manual = "WHO AWaRe Antibiotic Book (Summary)"
        rationale = f"Antibiotic stewardship pathway — {throat_reason}"
        log.append(f"[ROUTER] → WHO AWaRe Antibiotics manual: {rationale}")
        return {
            **state,
            "routing_decision": manual,
            "routing_rationale": rationale,
            "retrieval_query": _build_retrieval_query(state, manual),
            "processing_log": log,
        }

    # ── Priority 4: Diabetes / Medicines ─────────────────────────────────────
    is_dm, dm_reason = _has_diabetes_concern(state)
    if is_dm:
        # Match from image_63a09d.png: visual-summary-full-version-choosing-medicines.pdf
        manual = "visual-summary-full-version-choosing-medicines"
        rationale = f"Diabetes/Medicines management pathway — {dm_reason}"
        log.append(f"[ROUTER] → Medicines manual: {rationale}")
        return {
            **state,
            "routing_decision": manual,
            "routing_rationale": rationale,
            "retrieval_query": _build_retrieval_query(state, manual),
            "processing_log": log,
        }

    # ── Fallback: Unknown ─────────────────────────────────────────────────────
    log.append("[ROUTER] → No clear routing signal — flagged as unknown")
    return {
        **state,
        "routing_decision": "unknown",
        "routing_rationale": "No definitive clinical signal matched. Manual review required.",
        "retrieval_query": state["patient_record"].get("presenting_complaint", "clinical guideline"),
        "processing_log": log,
    }
# ─── Conditional Edge Function (for LangGraph) ────────────────────────────────

def route_to_manual(state: AuditorState) -> str:
    """
    LangGraph conditional edge: returns the next node name based on routing_decision.
    All valid manual types go to 'retrieve'; 'unknown' goes to 'flag'.
    """
    decision = state.get("routing_decision", "unknown")
    if decision in ("hypertension", "sepsis", "antibiotics", "diabetes", "drug_interaction"):
        return "retrieve"
    return "flag_unknown"
