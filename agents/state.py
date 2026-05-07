"""
state.py — LangGraph State Definition for Clinical Guideline Compliance Auditor

Each field is annotated with its type and purpose. The state flows through:
  Patient Input → Router → Retrieval → Auditor → Report Formatter
"""

from typing import TypedDict, Optional, Literal, Any


# ─── Enums / Literals ─────────────────────────────────────────────────────────

ManualType = Literal[
    "hypertension",
    "sepsis",
    "diabetes",
    "antibiotics",
    "drug_interaction",
    "unknown"
]

AuditVerdict = Literal["COMPLIANT", "NON-COMPLIANT", "INSUFFICIENT_DATA", "PENDING"]


# ─── Sub-Schemas (nested TypedDicts) ──────────────────────────────────────────

class PatientVitals(TypedDict, total=False):
    blood_pressure_systolic: int
    blood_pressure_diastolic: int
    heart_rate: int
    temperature_celsius: float
    oxygen_saturation: int
    respiratory_rate: int


class PatientLabResults(TypedDict, total=False):
    eGFR: float
    HbA1c: float
    potassium: float
    creatinine: float
    WBC: float
    lactate: float
    procalcitonin: float
    BNP: float
    ACR: float
    sodium: float
    cultures_pending: bool


class ProposedPlan(TypedDict, total=False):
    diagnosis: str
    medications: list[str]
    follow_up: str
    lifestyle: str
    monitoring: str


class PatientRecord(TypedDict, total=False):
    id: str
    name: str
    age: int
    sex: str
    weight_kg: float
    demographics: dict[str, Any]
    vitals: PatientVitals
    comorbidities: list[str]
    current_medications: list[str]
    lab_results: PatientLabResults
    presenting_complaint: str
    proposed_plan: ProposedPlan


class RetrievedRule(TypedDict, total=False):
    """Structured result from PageIndex vector retrieval."""
    manual_name: str          # e.g. "hypertension-in-adults-diagnosis-and-management.pdf"
    section: str              # e.g. "Step 2 — Antihypertensive Drug Treatment"
    page_reference: str       # e.g. "Page 14, Table 3"
    rule_text: str            # The exact guideline text retrieved
    decision_step: str        # e.g. "Step 1", "Risk Level HIGH"
    relevant_context: str     # Supporting context around the rule


class AuditFinding(TypedDict, total=False):
    """Result from the Auditor node."""
    verdict: AuditVerdict
    matched_criteria: list[str]    # What parts of the plan are correct
    violations: list[str]          # What parts are non-compliant
    recommendation: str            # What the correct plan should be
    severity: Literal["critical", "moderate", "advisory", "none"]
    citation: str                  # Full citation string for the report


# ─── Main Graph State ──────────────────────────────────────────────────────────

class AuditorState(TypedDict, total=False):
    """
    The central state object that flows through every LangGraph node.

    Lifecycle:
      1. patient_record      → populated by the input loader
      2. routing_decision    → set by the Router node
      3. retrieval_query     → constructed by Router for semantic search
      4. retrieved_rule      → populated by the Retrieval node (PageIndex)
      5. audit_finding       → populated by the Auditor LLM node
      6. final_report        → formatted Markdown output
      7. error / messages    → diagnostics and LLM call logs
    """

    # ── Stage 1: Input ────────────────────────────────────────────────────────
    patient_record: PatientRecord         # Full patient object from patients.json
    patient_id: str                        # Shorthand ID for routing/logging

    # ── Stage 2: Router ───────────────────────────────────────────────────────
    routing_decision: ManualType           # Which clinical manual to use
    routing_rationale: str                 # Why this manual was selected
    retrieval_query: str                   # Semantic query to send to PageIndex

    # ── Stage 3: Retrieval ────────────────────────────────────────────────────
    retrieved_rule: RetrievedRule          # The guideline passage retrieved
    retrieval_confidence: float            # Score from vector search (0-1)
    retrieval_raw_response: dict           # Raw JSON from PageIndex API

    # ── Stage 4: Audit ────────────────────────────────────────────────────────
    audit_finding: AuditFinding            # Structured audit verdict
    drug_interaction_flags: list[str]      # Any DDI warnings detected

    # ── Stage 5: Output ───────────────────────────────────────────────────────
    final_report: str                      # Final Markdown audit report

    # ── Meta ──────────────────────────────────────────────────────────────────
    messages: list[dict]                   # LLM conversation history (for multi-turn)
    error: Optional[str]                   # Error message if any node fails
    processing_log: list[str]             # Step-by-step trace for debugging


# ─── Batch State (wraps multiple patients) ────────────────────────────────────

class BatchAuditState(TypedDict, total=False):
    """Used by the batch runner to process all patients."""
    all_patients: list[PatientRecord]
    completed_audits: list[AuditorState]
    summary_report: str
    total_compliant: int
    total_non_compliant: int
    total_insufficient: int
