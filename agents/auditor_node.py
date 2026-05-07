"""
auditor_node.py — Clinical Compliance Auditor Node

Uses DeepSeek (via OpenAI-compatible API) to compare the doctor's proposed_plan
against the retrieved clinical guideline rule, returning a structured verdict.

DeepSeek API is OpenAI-compatible — we just point the base_url to DeepSeek's endpoint.

Output: AuditFinding with verdict, violations, matched_criteria, recommendation, citation.
"""

import os
import json
import re
from openai import OpenAI
from agents.state import AuditorState, AuditFinding, AuditVerdict

# ─── DeepSeek Client (OpenAI-compatible) ──────────────────────────────────────
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY", ""),
    base_url="https://api.deepseek.com",        # DeepSeek's OpenAI-compatible endpoint
)

DEEPSEEK_MODEL = "deepseek-chat"                # deepseek-chat = DeepSeek-V3 (best for reasoning)

# ─── System Prompt ─────────────────────────────────────────────────────────────

AUDITOR_SYSTEM_PROMPT = """You are a Clinical Guideline Compliance Auditor — a senior physician and medical informaticist.

Your task is to compare a doctor's proposed clinical plan against an official retrieved guideline rule and produce a structured compliance verdict.

## Rules of Engagement:
1. Be specific and cite the retrieved section exactly.
2. Focus on the most clinically significant mismatches — prioritize safety.
3. For hypertension: check drug class appropriateness (ACE inhibitor vs CCB vs ARB), patient demographics (age, ethnicity, diabetes, CKD).
4. For sepsis: check antibiotic spectrum appropriateness, fluid resuscitation, monitoring intensity.
5. For antibiotics: apply the WHO AWaRe framework — is the antibiotic necessary? Is it the right Access/Watch/Reserve class?
6. For diabetes: check stepwise intensification, HbA1c thresholds, eGFR-adjusted dosing.
7. Drug-drug interactions (if flagged) should be noted separately.

## Verdicts:
- **COMPLIANT**: Plan matches the guideline for this patient profile.
- **NON-COMPLIANT**: Plan contradicts or omits a key guideline recommendation.
- **INSUFFICIENT_DATA**: Cannot audit — guideline retrieval failed or clinical data missing.

## Output Format (STRICT JSON):
Return ONLY a JSON object — no markdown, no explanation outside the JSON:
{
  "verdict": "COMPLIANT" | "NON-COMPLIANT" | "INSUFFICIENT_DATA",
  "matched_criteria": ["..."],
  "violations": ["..."],
  "recommendation": "...",
  "severity": "critical" | "moderate" | "advisory" | "none",
  "citation": "..."
}
"""


# ─── Main Auditor Node ────────────────────────────────────────────────────────

def auditor_node(state: AuditorState) -> AuditorState:
    """
    LangGraph node: LLM-powered compliance audit.

    Constructs a rich prompt with:
      - Patient demographics, vitals, labs, comorbidities
      - The proposed plan
      - The retrieved guideline rule (with citation)
      - DDI flags

    Returns structured AuditFinding.
    """
    log = list(state.get("processing_log", []))
    patient = state["patient_record"]
    rule = state.get("retrieved_rule", {})
    ddi_flags = state.get("drug_interaction_flags", [])

    log.append(f"[AUDITOR] Starting compliance audit for {patient.get('id')}")

    # Handle missing retrieval
    if not rule.get("rule_text"):
        log.append("[AUDITOR] No rule text available — returning INSUFFICIENT_DATA")
        finding = AuditFinding(
            verdict="INSUFFICIENT_DATA",
            matched_criteria=[],
            violations=["Guideline retrieval returned no usable content."],
            recommendation="Retry retrieval or review manually using the relevant clinical manual.",
            severity="advisory",
            citation="No citation available.",
        )
        return {**state, "audit_finding": finding, "processing_log": log}

    # ── Build Audit Prompt ────────────────────────────────────────────────────
    user_prompt = _build_audit_prompt(patient, rule, ddi_flags, state)
    log.append("[AUDITOR] Sending audit prompt to DeepSeek...")

    # ── Call DeepSeek (OpenAI-compatible format) ──────────────────────────────
    try:
        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            max_tokens=1500,
            temperature=0,              # 0 = deterministic — critical for medical auditing
            messages=[
                {"role": "system", "content": AUDITOR_SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
        )
        raw_text = response.choices[0].message.content.strip()
        log.append(f"[AUDITOR] DeepSeek response received (tokens: {response.usage.total_tokens})")

    except Exception as e:
        log.append(f"[AUDITOR] DeepSeek call failed: {e}")
        finding = AuditFinding(
            verdict="INSUFFICIENT_DATA",
            matched_criteria=[],
            violations=[f"LLM audit call failed: {str(e)}"],
            recommendation="Retry the audit.",
            severity="advisory",
            citation="",
        )
        return {**state, "audit_finding": finding, "processing_log": log}

    # ── Parse JSON Response ───────────────────────────────────────────────────
    finding = _parse_audit_response(raw_text, rule, log)

    log.append(f"[AUDITOR] Verdict: {finding.get('verdict')} | Severity: {finding.get('severity')}")

    return {
        **state,
        "audit_finding": finding,
        "messages": state.get("messages", []) + [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": raw_text},
        ],
        "processing_log": log,
    }


# ─── Prompt Builder ───────────────────────────────────────────────────────────

def _build_audit_prompt(patient: dict, rule: dict, ddi_flags: list, state: AuditorState) -> str:
    """Construct the detailed audit prompt."""

    # Patient summary
    comorbidities = ", ".join(patient.get("comorbidities", [])) or "None"
    current_meds  = ", ".join(patient.get("current_medications", [])) or "None"
    vitals = patient.get("vitals", {})
    labs   = patient.get("lab_results", {})
    plan   = patient.get("proposed_plan", {})
    proposed_meds = ", ".join(plan.get("medications", [])) or "None"

    vitals_str = "\n".join([
        f"  - BP: {vitals.get('blood_pressure_systolic','?')}/{vitals.get('blood_pressure_diastolic','?')} mmHg",
        f"  - HR: {vitals.get('heart_rate','?')} bpm",
        f"  - Temp: {vitals.get('temperature_celsius','?')}°C",
        f"  - SpO₂: {vitals.get('oxygen_saturation','?')}%",
        f"  - RR: {vitals.get('respiratory_rate','?')} /min",
    ])

    labs_str = "\n".join([f"  - {k}: {v}" for k, v in labs.items()]) or "  - Not available"

    ddi_str = "\n".join(ddi_flags) if ddi_flags else "  None detected"

    routing_rationale = state.get("routing_rationale", "")
    manual_name = rule.get("manual_name", "Unknown manual")
    section = rule.get("section", "Unknown section")
    page_ref = rule.get("page_reference", "")
    decision_step = rule.get("decision_step", "")
    rule_text = rule.get("rule_text", "")
    context = rule.get("relevant_context", "")

    prompt = f"""## PATIENT PROFILE

**Patient ID:** {patient.get('id')} | **Name:** {patient.get('name')}
**Age:** {patient.get('age')} | **Sex:** {patient.get('sex')} | **Weight:** {patient.get('weight_kg', '?')} kg
**Ethnicity:** {patient.get('demographics', {}).get('ethnicity', 'Not stated')}
**Presenting Complaint:** {patient.get('presenting_complaint', 'Not stated')}

### Vitals:
{vitals_str}

### Lab Results:
{labs_str}

### Comorbidities:
  {comorbidities}

### Current Medications:
  {current_meds}

---

## DOCTOR'S PROPOSED PLAN

**Diagnosis:** {plan.get('diagnosis', 'Not stated')}
**Proposed Medications:** {proposed_meds}
**Follow-up:** {plan.get('follow_up', 'Not stated')}
**Lifestyle Advice:** {plan.get('lifestyle', plan.get('monitoring', 'Not stated'))}

---

## RETRIEVED CLINICAL GUIDELINE

**Source:** {manual_name}
**Section:** {section}
**Page Reference:** {page_ref}
**Guideline Step/Level:** {decision_step}

**Rule Text (verbatim from manual):**
\"\"\"{rule_text}\"\"\"

**Surrounding Context:**
{context[:800] if context else 'Not available'}

---

## DRUG-DRUG INTERACTION FLAGS

{ddi_str}

---

## YOUR TASK

Routing rationale: {routing_rationale}

Compare the doctor's proposed plan against the guideline above for this specific patient.
Return ONLY a valid JSON object matching the required schema. No preamble, no markdown.
"""
    return prompt


# ─── Response Parser ───────────────────────────────────────────────────────────

def _parse_audit_response(raw_text: str, rule: dict, log: list) -> AuditFinding:
    """Parse the LLM JSON response into AuditFinding."""
    # Strip markdown code fences if present
    clean = re.sub(r"```(?:json)?", "", raw_text).strip()
    clean = clean.strip("`").strip()

    try:
        data = json.loads(clean)
    except json.JSONDecodeError as e:
        log.append(f"[AUDITOR] JSON parse error: {e}")
        # Try to extract verdict at minimum
        verdict: AuditVerdict = "INSUFFICIENT_DATA"
        if "NON-COMPLIANT" in raw_text:
            verdict = "NON-COMPLIANT"
        elif "COMPLIANT" in raw_text:
            verdict = "COMPLIANT"

        return AuditFinding(
            verdict=verdict,
            matched_criteria=[],
            violations=["Could not parse structured audit response. Raw LLM text logged."],
            recommendation=raw_text[:500],
            severity="advisory",
            citation=_format_citation(rule),
        )

    # Validate verdict
    valid_verdicts = ("COMPLIANT", "NON-COMPLIANT", "INSUFFICIENT_DATA")
    verdict = data.get("verdict", "INSUFFICIENT_DATA")
    if verdict not in valid_verdicts:
        verdict = "INSUFFICIENT_DATA"

    # Auto-populate citation if missing
    citation = data.get("citation") or _format_citation(rule)

    return AuditFinding(
        verdict=verdict,
        matched_criteria=data.get("matched_criteria", []),
        violations=data.get("violations", []),
        recommendation=data.get("recommendation", ""),
        severity=data.get("severity", "advisory"),
        citation=citation,
    )


def _format_citation(rule: dict) -> str:
    """Build a citation string from a RetrievedRule."""
    manual = rule.get("manual_name", "Unknown manual")
    section = rule.get("section", "")
    page = rule.get("page_reference", "")
    step = rule.get("decision_step", "")

    parts = [manual]
    if section:
        parts.append(f"§ {section}")
    if step:
        parts.append(f"({step})")
    if page:
        parts.append(f"[{page}]")

    return " — ".join(parts) if parts else "No citation available"