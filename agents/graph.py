"""
graph.py — LangGraph Clinical Compliance Auditor — Graph Definition

Defines the full LangGraph StateGraph that orchestrates:
  Input → Router → [Conditional Edge] → Retrieval → Auditor → Formatter → END

                    ┌──────────────┐
                    │  Input Node  │
                    └──────┬───────┘
                           │
                    ┌──────▼───────┐
                    │  Router Node │  (deterministic triage)
                    └──────┬───────┘
                           │
              ┌────────────▼────────────┐
              │  Conditional Edge       │
              │  route_to_manual()      │
              └─────┬──────────┬────────┘
                    │          │
            ┌───────▼──┐  ┌────▼──────┐
            │ Retrieve │  │ Flag Node │  (unknown routing)
            └───────┬──┘  └────┬──────┘
                    │          │
            ┌───────▼──────────▼──┐
            │    Auditor Node      │  (LLM compliance check)
            └───────────┬──────────┘
                        │
            ┌───────────▼──────────┐
            │  Report Formatter    │  (Markdown generation)
            └───────────┬──────────┘
                        │
                      END
"""

from langgraph.graph import StateGraph, END
from agents.state import AuditorState
from agents.router_node import router_node, route_to_manual
from agents.retrieval_node import retrieval_node
from agents.auditor_node import auditor_node
from agents.report_formatter import report_formatter_node


# ─── Flag Unknown Node ────────────────────────────────────────────────────────

def flag_unknown_node(state: AuditorState) -> AuditorState:
    """
    Handles patients that couldn't be routed to any manual.
    Inserts a placeholder AuditFinding and passes to formatter.
    """
    from agents.state import AuditFinding
    log = list(state.get("processing_log", []))
    log.append("[FLAG] Patient could not be routed — insufficient clinical signals")

    return {
        **state,
        "audit_finding": AuditFinding(
            verdict="INSUFFICIENT_DATA",
            matched_criteria=[],
            violations=["No clinical manual could be matched to this patient's presentation."],
            recommendation=(
                "Please review the patient's presenting complaint and comorbidities. "
                "Ensure vitals and primary diagnosis are documented. Route to appropriate specialist."
            ),
            severity="advisory",
            citation="No manual selected.",
        ),
        "retrieved_rule": {
            "manual_name": "",
            "section": "No manual selected",
            "page_reference": "",
            "rule_text": "No guideline rule was retrieved.",
            "decision_step": "",
            "relevant_context": "Routing failed — see processing log.",
        },
        "processing_log": log,
    }


# ─── Graph Builder ────────────────────────────────────────────────────────────

def build_auditor_graph() -> StateGraph:
    """
    Construct and compile the LangGraph StateGraph for clinical auditing.

    Returns a compiled graph ready for .invoke() / .stream() calls.
    """
    graph = StateGraph(AuditorState)

    # ── Register Nodes ────────────────────────────────────────────────────────
    graph.add_node("router",    router_node)
    graph.add_node("retrieve",  retrieval_node)
    graph.add_node("audit",     auditor_node)
    graph.add_node("format",    report_formatter_node)
    graph.add_node("flag_unknown", flag_unknown_node)

    # ── Entry Point ────────────────────────────────────────────────────────────
    graph.set_entry_point("router")

    # ── Router → Conditional Edge ─────────────────────────────────────────────
    graph.add_conditional_edges(
        source="router",
        path=route_to_manual,
        path_map={
            "retrieve":     "retrieve",
            "flag_unknown": "flag_unknown",
        }
    )

    # ── Linear Edges ──────────────────────────────────────────────────────────
    graph.add_edge("retrieve",     "audit")
    graph.add_edge("flag_unknown", "audit")   # Flag node still passes to auditor
    graph.add_edge("audit",        "format")
    graph.add_edge("format",       END)

    return graph.compile()


# ─── Convenience: Single Patient Runner ───────────────────────────────────────

def run_single_patient(patient_record: dict) -> AuditorState:
    """
    Run the full audit graph for one patient record.

    Args:
        patient_record: A single patient dict from patients.json

    Returns:
        Final AuditorState with all fields populated
    """
    graph = build_auditor_graph()

    initial_state: AuditorState = {
        "patient_record": patient_record,
        "patient_id": patient_record.get("id", "unknown"),
        "messages": [],
        "processing_log": [f"[START] Audit initiated for {patient_record.get('id')}"],
    }

    final_state = graph.invoke(initial_state)
    return final_state
