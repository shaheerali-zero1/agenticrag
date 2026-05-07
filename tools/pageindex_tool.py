"""
pageindex_tool.py — PageIndex API Integration for Structural/Vectorless RAG

PageIndex parses PDFs structurally (headers, tables, decision trees) instead of
chunking by token count. This gives us precise section-aware retrieval.

API endpoint: https://api.pageindex.net/query
"""

import os
import json
import time
import httpx
from typing import Optional
from agents.state import RetrievedRule, ManualType

# ─── Manual Catalogue ─────────────────────────────────────────────────────────
# Maps routing decisions → PageIndex document IDs / file names

MANUAL_CATALOGUE: dict[ManualType, dict] = {
    "hypertension": {
        "filename": "hypertension-in-adults-diagnosis-and-management.pdf",
        "display_name": "NICE Hypertension in Adults: Diagnosis and Management",
        "focus_sections": ["drug treatment", "step", "ACE inhibitor", "ARB", "calcium channel", "thiazide", "target blood pressure", "diabetes", "CKD"]
    },
    "sepsis": {
        "filename": "suspected-sepsis-managing-and-evaluating-risk.pdf",
        "display_name": "NICE Sepsis: Risk Stratification and Management",
        "focus_sections": ["NEWS score", "risk stratification", "antibiotic", "IV fluid", "lactate", "blood culture", "septic shock", "high risk criteria"]
    },
    "diabetes": {
        "filename": "visual-summary-full-version-choosing-medicines.pdf",
        "display_name": "NICE Diabetes: Choosing Medicines Visual Summary",
        "focus_sections": ["HbA1c", "first line", "second line", "SGLT2", "GLP-1", "metformin", "sulfonylurea", "insulin", "eGFR", "cardiovascular risk"]
    },
    "antibiotics": {
        "filename": "WHO AWaRe Antibiotic Book (Summary).pdf",
        "display_name": "WHO AWaRe Antibiotic Book — Community Infections Summary",
        "focus_sections": ["sore throat", "pharyngitis", "Access antibiotic", "Watch antibiotic", "first choice", "second choice", "no antibiotic", "FeverPAIN", "Centor"]
    },
    "drug_interaction": {
        "filename": "drug-drug-interaction.pdf",
        "display_name": "Drug-Drug Interaction Reference",
        "focus_sections": ["interaction", "contraindicated", "avoid", "monitor", "ACE inhibitor", "NSAID", "warfarin", "potassium"]
    }
}

PAGEINDEX_API_BASE = "https://api.pageindex.net"
PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY", "")


# ─── Core Retrieval Function ───────────────────────────────────────────────────

def query_pageindex(
    query: str,
    manual_type: ManualType,
    top_k: int = 3,
    retry_attempts: int = 2,
) -> RetrievedRule:
    """
    Query PageIndex for the most relevant clinical guideline passage.

    Args:
        query:        Semantic query string (e.g. "Step 1 antihypertensive for diabetic CKD patient")
        manual_type:  Which manual to search (maps to filename)
        top_k:        Number of passages to retrieve
        retry_attempts: Retry on transient failures

    Returns:
        RetrievedRule with section, page, rule text and citation
    """
    if manual_type not in MANUAL_CATALOGUE:
        return _empty_rule(f"Unknown manual type: {manual_type}")

    catalogue_entry = MANUAL_CATALOGUE[manual_type]
    filename = catalogue_entry["filename"]

    headers = {
        "Authorization": f"Bearer {PAGEINDEX_API_KEY}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    payload = {
        "query": query,
        "filename": filename,
        "top_k": top_k,
        "include_metadata": True,
        "structural_mode": True,        # PageIndex structural parsing
        "section_aware": True,          # Respect document hierarchy
    }

    last_error = None
    for attempt in range(retry_attempts + 1):
        try:
            response = httpx.post(
                f"{PAGEINDEX_API_BASE}/query",
                headers=headers,
                json=payload,
                timeout=30.0,
            )
            response.raise_for_status()
            raw = response.json()
            return _parse_pageindex_response(raw, catalogue_entry, query)

        except httpx.HTTPStatusError as e:
            last_error = f"HTTP {e.response.status_code}: {e.response.text[:200]}"
            if e.response.status_code in (401, 403, 404):
                break   # Don't retry auth or not-found errors
        except httpx.RequestError as e:
            last_error = f"Network error: {str(e)}"

        if attempt < retry_attempts:
            time.sleep(1.5 * (attempt + 1))

    # Return a structured failure — the auditor node handles gracefully
    return _empty_rule(f"PageIndex retrieval failed: {last_error}")


def query_drug_interactions(medications: list[str]) -> list[str]:
    """
    Query the DDI manual for interactions between a list of medications.

    Returns a list of interaction warning strings.
    """
    if len(medications) < 2:
        return []

    med_list_str = " + ".join(medications)
    query = f"drug interaction between {med_list_str}"

    rule = query_pageindex(
        query=query,
        manual_type="drug_interaction",
        top_k=5,
    )

    if not rule.get("rule_text"):
        return []

    # Parse interaction warnings from retrieved text
    warnings = []
    rule_text = rule.get("rule_text", "")
    for line in rule_text.split("\n"):
        line = line.strip()
        if any(kw in line.lower() for kw in ["avoid", "contraindicated", "monitor", "caution", "interaction", "risk"]):
            if line:
                warnings.append(f"⚠️ {line}")

    return warnings[:5]  # Cap at 5 warnings


# ─── Response Parser ───────────────────────────────────────────────────────────

def _parse_pageindex_response(raw: dict, catalogue_entry: dict, original_query: str) -> RetrievedRule:
    """
    Parse the PageIndex API response into a structured RetrievedRule.

    PageIndex returns a list of 'chunks' with structural metadata:
      - chunk.section_title
      - chunk.page_number
      - chunk.text
      - chunk.score
      - chunk.breadcrumb  (e.g. "Table 6 > Row: Diabetic patient > Column: Step 1")
    """
    chunks = raw.get("results", raw.get("chunks", []))

    if not chunks:
        return _empty_rule("No results returned from PageIndex")

    # Pick the highest-scored chunk
    best = max(chunks, key=lambda c: c.get("score", 0))

    # Build a combined rule text from top chunks for context
    top_chunks = sorted(chunks, key=lambda c: c.get("score", 0), reverse=True)[:3]
    combined_context = "\n\n---\n\n".join(
        c.get("text", "").strip() for c in top_chunks if c.get("text")
    )

    # Extract structural metadata
    section = best.get("section_title", best.get("section", ""))
    page = best.get("page_number", best.get("page", "?"))
    breadcrumb = best.get("breadcrumb", "")
    score = best.get("score", 0.0)

    # Infer decision step from section title or breadcrumb
    decision_step = _extract_decision_step(section, breadcrumb, best.get("text", ""))

    # Format citation
    manual_display = catalogue_entry.get("display_name", catalogue_entry["filename"])
    page_ref = f"p.{page}" if page != "?" else "page unknown"
    section_ref = section if section else "General Guidance"
    citation = f"**{manual_display}** — {section_ref} ({page_ref})"

    return RetrievedRule(
        manual_name=catalogue_entry["filename"],
        section=section_ref,
        page_reference=page_ref,
        rule_text=best.get("text", "").strip(),
        decision_step=decision_step,
        relevant_context=combined_context,
    )


def _extract_decision_step(section: str, breadcrumb: str, text: str) -> str:
    """Heuristic extraction of decision step labels from structural metadata."""
    import re
    combined = f"{section} {breadcrumb} {text[:300]}"

    # Look for step/level patterns
    patterns = [
        r"Step\s+\d+",
        r"Stage\s+[A-Z0-9]+",
        r"Risk\s+Level\s+\w+",
        r"Level\s+\d+",
        r"Grade\s+[A-Z]",
        r"First.?line",
        r"Second.?line",
        r"Tier\s+\d+",
        r"HIGH\s+RISK|MEDIUM\s+RISK|LOW\s+RISK",
    ]
    for pat in patterns:
        m = re.search(pat, combined, re.IGNORECASE)
        if m:
            return m.group(0)

    return "Relevant Guideline Section"


def _empty_rule(reason: str) -> RetrievedRule:
    return RetrievedRule(
        manual_name="",
        section="Retrieval Failed",
        page_reference="",
        rule_text="",
        decision_step="",
        relevant_context=reason,
    )
