"""
retrieval_node.py — PageIndex Retrieval Node

Calls the PageIndex structural RAG API to fetch the precise guideline passage
(Step 1, Risk Level, etc.) matching the patient's clinical profile.

Also performs drug-drug interaction lookup as a secondary retrieval.
"""

import os
import json
import time
import httpx
from agents.state import AuditorState, RetrievedRule
from tools.pageindex_tool import (
    query_pageindex,
    query_drug_interactions,
    MANUAL_CATALOGUE,
)


# ─── Main Retrieval Node ───────────────────────────────────────────────────────

def retrieval_node(state: AuditorState) -> AuditorState:
    """
    LangGraph node: retrieve the clinical guideline rule from PageIndex.

    Steps:
      1. Build the API call from state.retrieval_query + state.routing_decision
      2. Call PageIndex structural RAG
      3. Parse section, page, rule_text into RetrievedRule
      4. Run DDI check on proposed medications
      5. Update state
    """
    log = list(state.get("processing_log", []))
    manual_type = state.get("routing_decision", "unknown")
    query = state.get("retrieval_query", "")
    patient_id = state.get("patient_id", "unknown")

    log.append(f"[RETRIEVAL] Querying {manual_type} manual for patient {patient_id}")
    log.append(f"[RETRIEVAL] Query: '{query}'")

    if manual_type == "unknown":
        log.append("[RETRIEVAL] Skipping — unknown routing decision")
        return {
            **state,
            "retrieved_rule": RetrievedRule(
                manual_name="",
                section="No Manual Selected",
                page_reference="",
                rule_text="No applicable guideline found. Manual review required.",
                decision_step="",
                relevant_context="Routing was unknown — insufficient clinical signals.",
            ),
            "retrieval_confidence": 0.0,
            "processing_log": log,
        }

    # ── Primary Retrieval ─────────────────────────────────────────────────────
    retrieved_rule = query_pageindex(
        query=query,
        manual_type=manual_type,
        top_k=3,
    )

    confidence = _estimate_confidence(retrieved_rule, query)
    log.append(f"[RETRIEVAL] Retrieved section: '{retrieved_rule.get('section', 'unknown')}'")
    log.append(f"[RETRIEVAL] Decision step: '{retrieved_rule.get('decision_step', 'unknown')}'")
    log.append(f"[RETRIEVAL] Confidence: {confidence:.2f}")

    # ── Secondary: Drug-Drug Interaction Check ────────────────────────────────
    proposed_meds = state["patient_record"].get("proposed_plan", {}).get("medications", [])
    current_meds  = state["patient_record"].get("current_medications", [])
    all_meds = list(set(proposed_meds + current_meds))

    ddi_flags = []
    if len(all_meds) >= 2:
        log.append(f"[RETRIEVAL] Checking DDI for: {all_meds}")
        ddi_flags = query_drug_interactions(all_meds)
        if ddi_flags:
            log.append(f"[RETRIEVAL] DDI warnings found: {len(ddi_flags)}")
        else:
            log.append("[RETRIEVAL] No DDI warnings detected")

    return {
        **state,
        "retrieved_rule": retrieved_rule,
        "retrieval_confidence": confidence,
        "drug_interaction_flags": ddi_flags,
        "processing_log": log,
    }


# ─── Confidence Heuristic ─────────────────────────────────────────────────────

def _estimate_confidence(rule: RetrievedRule, query: str) -> float:
    """
    Estimate retrieval confidence based on completeness of the returned rule.
    Returns a 0.0–1.0 score.
    """
    score = 0.0

    if rule.get("rule_text"):
        score += 0.4
    if rule.get("section") and rule["section"] != "Retrieval Failed":
        score += 0.2
    if rule.get("page_reference") and rule["page_reference"] != "":
        score += 0.1
    if rule.get("decision_step") and rule["decision_step"] != "":
        score += 0.2
    if rule.get("relevant_context"):
        score += 0.1

    # Penalise if the rule text is suspiciously short (< 30 chars)
    rule_text = rule.get("rule_text", "")
    if rule_text and len(rule_text.strip()) < 30:
        score -= 0.2

    return max(0.0, min(1.0, score))
