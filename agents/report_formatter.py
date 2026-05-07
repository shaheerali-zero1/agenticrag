"""
report_formatter.py — Markdown Report Generator Node

Converts the AuditorState into a richly formatted Markdown audit report
with citations, verdict badges, DDI warnings, and clinical recommendations.
"""

from datetime import datetime
from agents.state import AuditorState, AuditFinding, RetrievedRule
from tools.pageindex_tool import MANUAL_CATALOGUE


# ─── Verdict Styling ───────────────────────────────────────────────────────────

VERDICT_BADGES = {
    "COMPLIANT":          "✅ **COMPLIANT**",
    "NON-COMPLIANT":      "❌ **NON-COMPLIANT**",
    "INSUFFICIENT_DATA":  "⚠️ **INSUFFICIENT DATA**",
    "PENDING":            "🔄 **PENDING**",
}

SEVERITY_LABELS = {
    "critical":  "🔴 CRITICAL",
    "moderate":  "🟠 MODERATE",
    "advisory":  "🟡 ADVISORY",
    "none":      "🟢 NONE",
}

MANUAL_DISPLAY = {
    "hypertension": "NICE Hypertension in Adults: Diagnosis and Management",
    "sepsis":       "NICE Sepsis: Risk Stratification and Management",
    "diabetes":     "NICE Diabetes: Choosing Medicines (Visual Summary)",
    "antibiotics":  "WHO AWaRe Antibiotic Book — Community Infections",
    "drug_interaction": "Drug-Drug Interaction Reference",
    "unknown":      "No Manual — Manual Review Required",
}


# ─── Main Report Formatter Node ───────────────────────────────────────────────

def report_formatter_node(state: AuditorState) -> AuditorState:
    """
    LangGraph node: format the audit result into a Markdown report.
    """
    log = list(state.get("processing_log", []))
    log.append("[FORMATTER] Generating Markdown audit report...")

    report = _generate_patient_report(state)

    log.append("[FORMATTER] Report generated successfully")
    return {
        **state,
        "final_report": report,
        "processing_log": log,
    }


# ─── Report Generator ─────────────────────────────────────────────────────────

def _generate_patient_report(state: AuditorState) -> str:
    """Build the full Markdown report for one patient."""

    patient  = state["patient_record"]
    rule     = state.get("retrieved_rule", {})
    finding  = state.get("audit_finding", {})
    ddi      = state.get("drug_interaction_flags", [])
    manual   = state.get("routing_decision", "unknown")
    rationale = state.get("routing_rationale", "")
    confidence = state.get("retrieval_confidence", 0.0)
    timestamp  = datetime.now().strftime("%Y-%m-%d %H:%M UTC")

    verdict   = finding.get("verdict", "INSUFFICIENT_DATA")
    severity  = finding.get("severity", "advisory")
    badge     = VERDICT_BADGES.get(verdict, verdict)
    sev_label = SEVERITY_LABELS.get(severity, severity)
    manual_display = MANUAL_DISPLAY.get(manual, manual)

    # ── Patient Header ────────────────────────────────────────────────────────
    lines = [
        f"# 🏥 Clinical Guideline Compliance Audit Report",
        f"",
        f"> **Generated:** {timestamp}  ",
        f"> **Auditor System:** Clinical Guideline Compliance Auditor v1.0  ",
        f"> **Knowledge Base:** PageIndex Structural RAG  ",
        f"",
        "---",
        "",
        f"## Patient: {patient.get('name', 'Unknown')} `{patient.get('id', '')}`",
        "",
        f"| Field | Value |",
        f"|-------|-------|",
        f"| **Age / Sex** | {patient.get('age')} years / {patient.get('sex')} |",
        f"| **Weight** | {patient.get('weight_kg', '?')} kg |",
        f"| **Ethnicity** | {patient.get('demographics', {}).get('ethnicity', 'Not stated')} |",
        f"| **Presenting Complaint** | {patient.get('presenting_complaint', 'Not stated')} |",
        f"| **Comorbidities** | {', '.join(patient.get('comorbidities', [])) or 'None'} |",
        f"| **Current Medications** | {', '.join(patient.get('current_medications', [])) or 'None'} |",
        "",
    ]

    # ── Vitals & Labs ─────────────────────────────────────────────────────────
    vitals = patient.get("vitals", {})
    labs   = patient.get("lab_results", {})

    if vitals:
        lines += [
            "### 📊 Clinical Vitals",
            "",
            "| Vital | Value | Status |",
            "|-------|-------|--------|",
        ]
        bp_status = _flag_bp(vitals.get("blood_pressure_systolic", 120), vitals.get("blood_pressure_diastolic", 80))
        lines.append(f"| Blood Pressure | {vitals.get('blood_pressure_systolic','?')}/{vitals.get('blood_pressure_diastolic','?')} mmHg | {bp_status} |")
        lines.append(f"| Heart Rate | {vitals.get('heart_rate','?')} bpm | {_flag_hr(vitals.get('heart_rate',70))} |")
        lines.append(f"| Temperature | {vitals.get('temperature_celsius','?')}°C | {_flag_temp(vitals.get('temperature_celsius',36.8))} |")
        lines.append(f"| SpO₂ | {vitals.get('oxygen_saturation','?')}% | {_flag_spo2(vitals.get('oxygen_saturation',98))} |")
        lines.append(f"| Respiratory Rate | {vitals.get('respiratory_rate','?')} /min | {_flag_rr(vitals.get('respiratory_rate',14))} |")
        lines.append("")

    if labs:
        lines += ["### 🔬 Laboratory Results", ""]
        for k, v in labs.items():
            lines.append(f"- **{k}:** {v}")
        lines.append("")

    # ── Proposed Plan ─────────────────────────────────────────────────────────
    plan = patient.get("proposed_plan", {})
    meds = plan.get("medications", [])
    lines += [
        "### 💊 Doctor's Proposed Plan",
        "",
        f"**Diagnosis:** {plan.get('diagnosis', 'Not stated')}",
        "",
        "**Medications Prescribed:**",
    ]
    for m in meds:
        lines.append(f"- {m}")
    if plan.get("follow_up"):
        lines.append(f"\n**Follow-up:** {plan['follow_up']}")
    if plan.get("lifestyle"):
        lines.append(f"\n**Lifestyle Advice:** {plan['lifestyle']}")
    if plan.get("monitoring"):
        lines.append(f"\n**Monitoring:** {plan['monitoring']}")
    lines.append("")

    # ── Guideline Routing ─────────────────────────────────────────────────────
    lines += [
        "---",
        "",
        "## 📚 Guideline Reference",
        "",
        f"**Manual Selected:** {manual_display}  ",
        f"**Routing Rationale:** {rationale}  ",
        f"**Retrieval Confidence:** {'⭐' * int(confidence * 5)} ({confidence:.0%})  ",
        "",
    ]

    if rule.get("section"):
        lines += [
            f"**Section:** {rule.get('section')}  ",
            f"**Page Reference:** {rule.get('page_reference', 'N/A')}  ",
            f"**Decision Step / Level:** `{rule.get('decision_step', 'N/A')}`  ",
            "",
        ]

    if rule.get("rule_text"):
        lines += [
            "### 📖 Retrieved Guideline Text",
            "",
            f"> {rule['rule_text'].replace(chr(10), chr(10) + '> ')}",
            "",
        ]

    # ── Audit Verdict ─────────────────────────────────────────────────────────
    lines += [
        "---",
        "",
        "## 🔍 Compliance Audit Verdict",
        "",
        f"### {badge}  &nbsp;&nbsp; Severity: {sev_label}",
        "",
    ]

    # Matched criteria
    matched = finding.get("matched_criteria", [])
    if matched:
        lines += ["### ✅ Compliant Elements", ""]
        for item in matched:
            lines.append(f"- {item}")
        lines.append("")

    # Violations
    violations = finding.get("violations", [])
    if violations:
        lines += ["### ❌ Non-Compliant / Missing Elements", ""]
        for v in violations:
            lines.append(f"- {v}")
        lines.append("")

    # Recommendation
    rec = finding.get("recommendation", "")
    if rec:
        lines += [
            "### 💡 Auditor Recommendation",
            "",
            rec,
            "",
        ]

    # Citation
    citation = finding.get("citation", "")
    if citation:
        lines += [
            "### 📎 Citation",
            "",
            f"> {citation}",
            "",
        ]

    # ── DDI Warnings ─────────────────────────────────────────────────────────
    if ddi:
        lines += [
            "---",
            "",
            "## ⚠️ Drug-Drug Interaction Warnings",
            "",
        ]
        for flag in ddi:
            lines.append(f"- {flag}")
        lines.append("")
        lines.append("> *Source: Drug-Drug Interaction Reference manual. Please verify with pharmacist.*")
        lines.append("")

    # ── Processing Log (collapsed) ────────────────────────────────────────────
    plog = state.get("processing_log", [])
    if plog:
        lines += [
            "---",
            "",
            "<details>",
            "<summary>🔧 Processing Log (expand)</summary>",
            "",
            "```",
        ]
        lines.extend(plog)
        lines += ["```", "", "</details>", ""]

    lines += ["---", f"*Report generated by Clinical Guideline Compliance Auditor — {timestamp}*", ""]

    return "\n".join(lines)


# ─── Vital Flag Helpers ───────────────────────────────────────────────────────

def _flag_bp(sbp: int, dbp: int) -> str:
    if sbp >= 180 or dbp >= 110:
        return "🔴 Hypertensive Crisis"
    if sbp >= 160 or dbp >= 100:
        return "🟠 Stage 2 HTN"
    if sbp >= 140 or dbp >= 90:
        return "🟡 Stage 1 HTN"
    if sbp < 90:
        return "🔴 Hypotension"
    return "🟢 Normal"

def _flag_hr(hr: int) -> str:
    if hr >= 120: return "🔴 Tachycardia"
    if hr >= 100: return "🟠 Elevated"
    if hr < 50:   return "🔴 Bradycardia"
    return "🟢 Normal"

def _flag_temp(temp: float) -> str:
    if temp >= 38.3: return "🟠 Fever"
    if temp >= 39.0: return "🔴 High Fever"
    if temp < 36.0:  return "🟠 Hypothermia"
    return "🟢 Normal"

def _flag_spo2(spo2: int) -> str:
    if spo2 < 92: return "🔴 Critical Hypoxia"
    if spo2 < 94: return "🟠 Hypoxia"
    return "🟢 Normal"

def _flag_rr(rr: int) -> str:
    if rr >= 25: return "🔴 Tachypnoea"
    if rr >= 20: return "🟠 Elevated"
    return "🟢 Normal"


# ─── Batch Summary Report ─────────────────────────────────────────────────────

def generate_batch_summary(completed_states: list[AuditorState]) -> str:
    """Generate a combined summary report for all patients."""

    total = len(completed_states)
    compliant = sum(1 for s in completed_states if s.get("audit_finding", {}).get("verdict") == "COMPLIANT")
    non_compliant = sum(1 for s in completed_states if s.get("audit_finding", {}).get("verdict") == "NON-COMPLIANT")
    insufficient = total - compliant - non_compliant
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M UTC")

    critical_cases = [
        s for s in completed_states
        if s.get("audit_finding", {}).get("severity") == "critical"
    ]

    lines = [
        "# 🏥 Clinical Compliance Audit — Batch Summary Report",
        f"\n**Date:** {timestamp}  ",
        f"**Total Patients Audited:** {total}  ",
        "\n---\n",
        "## 📊 Aggregate Results",
        "",
        "| Verdict | Count | % |",
        "|---------|-------|---|",
        f"| ✅ COMPLIANT | {compliant} | {compliant/total*100:.0f}% |",
        f"| ❌ NON-COMPLIANT | {non_compliant} | {non_compliant/total*100:.0f}% |",
        f"| ⚠️ INSUFFICIENT DATA | {insufficient} | {insufficient/total*100:.0f}% |",
        "",
    ]

    if critical_cases:
        lines += [
            "## 🔴 Critical Cases Requiring Immediate Attention",
            "",
        ]
        for s in critical_cases:
            p = s["patient_record"]
            v = s.get("audit_finding", {}).get("violations", [])
            lines.append(f"- **{p.get('name')} ({p.get('id')})**: {v[0] if v else 'See full report'}")
        lines.append("")

    lines += [
        "## 📋 Patient-by-Patient Summary",
        "",
        "| ID | Patient | Manual | Verdict | Severity |",
        "|----|---------|--------|---------|----------|",
    ]

    for s in completed_states:
        p  = s["patient_record"]
        f  = s.get("audit_finding", {})
        m  = s.get("routing_decision", "unknown")
        v  = f.get("verdict", "?")
        sv = f.get("severity", "?")
        badge = {"COMPLIANT": "✅", "NON-COMPLIANT": "❌", "INSUFFICIENT_DATA": "⚠️"}.get(v, "?")
        sev_icon = {"critical": "🔴", "moderate": "🟠", "advisory": "🟡", "none": "🟢"}.get(sv, "?")
        lines.append(f"| {p.get('id')} | {p.get('name')} | {MANUAL_DISPLAY.get(m, m)[:35]} | {badge} {v} | {sev_icon} {sv.upper()} |")

    lines += [
        "",
        "---",
        "*Individual patient reports generated separately.*",
        f"\n*Batch audit completed at {timestamp}*",
    ]

    return "\n".join(lines)
