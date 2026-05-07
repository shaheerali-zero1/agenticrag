"""
main.py — Clinical Guideline Compliance Auditor — Main Entry Point

Loads patients.json, runs the LangGraph audit pipeline for each patient,
saves individual Markdown reports, and generates a batch summary.

Usage:
    python main.py
    python main.py --patient PT-001          # Audit single patient
    python main.py --verbose                 # Show processing logs
    python main.py --dry-run                 # Test routing without API calls
"""

import os
import sys
import json
import argparse
import time
from pathlib import Path
from datetime import datetime

# Ensure package imports work from project root
sys.path.insert(0, str(Path(__file__).parent))

from agents.graph import build_auditor_graph, run_single_patient
from agents.report_formatter import generate_batch_summary
from agents.state import AuditorState


# ─── Configuration ─────────────────────────────────────────────────────────────

PATIENTS_FILE = Path("D:\AgenticRAG\patients.json")
REPORTS_DIR   = Path("reports")
REPORTS_DIR.mkdir(exist_ok=True)


# ─── Argument Parser ──────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Clinical Guideline Compliance Auditor"
    )
    parser.add_argument(
        "--patient", type=str, default=None,
        help="Audit a specific patient by ID (e.g. PT-001). Omit for all patients."
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Print processing logs to console"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Run routing and display queries without calling PageIndex or LLM"
    )
    return parser.parse_args()


# ─── Dry Run Mode ─────────────────────────────────────────────────────────────

def dry_run_patient(patient: dict) -> None:
    """Test routing logic without making API calls."""
    from agents.router_node import router_node

    initial_state: AuditorState = {
        "patient_record": patient,
        "patient_id": patient.get("id", "unknown"),
        "messages": [],
        "processing_log": [],
    }

    routed = router_node(initial_state)
    print(f"\n{'─'*60}")
    print(f"Patient: {patient.get('name')} ({patient.get('id')})")
    print(f"  → Manual:    {routed.get('routing_decision', '?')}")
    print(f"  → Rationale: {routed.get('routing_rationale', '?')}")
    print(f"  → Query:     {routed.get('retrieval_query', '?')}")


# ─── Single Patient Audit ─────────────────────────────────────────────────────

def audit_patient(patient: dict, verbose: bool = False) -> tuple[AuditorState, str]:
    """
    Run full audit for a single patient. Returns (final_state, report_path).
    """
    pid = patient.get("id", "unknown")
    name = patient.get("name", "Unknown")
    print(f"\n{'═'*60}")
    print(f"  Auditing: {name} ({pid})")
    print(f"{'═'*60}")

    start = time.time()
    final_state = run_single_patient(patient)
    elapsed = time.time() - start

    # Extract results
    verdict  = final_state.get("audit_finding", {}).get("verdict", "?")
    severity = final_state.get("audit_finding", {}).get("severity", "?")
    manual   = final_state.get("routing_decision", "?")
    section  = final_state.get("retrieved_rule", {}).get("section", "?")

    # Print summary
    verdict_icon = {"COMPLIANT": "✅", "NON-COMPLIANT": "❌", "INSUFFICIENT_DATA": "⚠️"}.get(verdict, "?")
    print(f"  Manual:   {manual}")
    print(f"  Section:  {section}")
    print(f"  Verdict:  {verdict_icon} {verdict}")
    print(f"  Severity: {severity.upper()}")
    print(f"  Time:     {elapsed:.1f}s")

    if verbose:
        print("\n  Processing Log:")
        for entry in final_state.get("processing_log", []):
            print(f"    {entry}")

    # Save individual report
    report_md = final_state.get("final_report", "")
    report_path = REPORTS_DIR / f"{pid}_audit_report.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(f"  Report:   {report_path}")

    # Print violations if non-compliant
    if verdict == "NON-COMPLIANT":
        violations = final_state.get("audit_finding", {}).get("violations", [])
        if violations:
            print("\n  ⚠️  Violations detected:")
            for v in violations[:3]:
                print(f"    → {v}")

    return final_state, str(report_path)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # Check API key
    if not args.dry_run:
        if not os.getenv("DEEPSEEK_API_KEY"):
            print("❌ ERROR: DEEPSEEK_API_KEY environment variable not set.")
            print("   Export it: export DEEPSEEK_API_KEY=your-deepseek-key")
            sys.exit(1)
        if not os.getenv("PAGEINDEX_API_KEY"):
            print("⚠️  WARNING: PAGEINDEX_API_KEY not set. Retrieval will return empty rules.")
            print("   Export it: export PAGEINDEX_API_KEY=your-key-here")

    # Load patients
    if not PATIENTS_FILE.exists():
        print(f"❌ patients.json not found at {PATIENTS_FILE}")
        sys.exit(1)

    with open(PATIENTS_FILE, "r") as f:
        data = json.load(f)

    all_patients = data.get("patients", [])
    print(f"\n🏥 Clinical Guideline Compliance Auditor")
    print(f"   Loaded {len(all_patients)} patient(s) from {PATIENTS_FILE}")
    print(f"   Mode: {'DRY RUN' if args.dry_run else 'LIVE AUDIT'}")
    print(f"   Reports: {REPORTS_DIR.absolute()}")

    # Filter by patient ID if specified
    if args.patient:
        all_patients = [p for p in all_patients if p.get("id") == args.patient]
        if not all_patients:
            print(f"❌ No patient found with ID: {args.patient}")
            sys.exit(1)

    # ── Dry Run ───────────────────────────────────────────────────────────────
    if args.dry_run:
        print("\n🔍 DRY RUN — Routing test only\n")
        for patient in all_patients:
            dry_run_patient(patient)
        print(f"\n✅ Dry run complete. No API calls made.")
        return

    # ── Live Audit ────────────────────────────────────────────────────────────
    completed_states: list[AuditorState] = []
    report_paths: list[str] = []

    print(f"\n{'─'*60}")
    print(f"  Starting audit run at {datetime.now().strftime('%H:%M:%S')}")
    print(f"{'─'*60}")

    for patient in all_patients:
        try:
            final_state, report_path = audit_patient(patient, verbose=args.verbose)
            completed_states.append(final_state)
            report_paths.append(report_path)
        except Exception as e:
            print(f"\n  ❌ ERROR auditing {patient.get('id')}: {e}")
            if args.verbose:
                import traceback
                traceback.print_exc()

    # ── Batch Summary ─────────────────────────────────────────────────────────
    if len(completed_states) > 1:
        print(f"\n{'═'*60}")
        print("  Generating Batch Summary Report...")
        summary_md = generate_batch_summary(completed_states)
        summary_path = REPORTS_DIR / "BATCH_SUMMARY.md"
        summary_path.write_text(summary_md, encoding="utf-8")
        print(f"  Summary: {summary_path}")

    # ── Final Stats ───────────────────────────────────────────────────────────
    total = len(completed_states)
    compliant     = sum(1 for s in completed_states if s.get("audit_finding", {}).get("verdict") == "COMPLIANT")
    non_compliant = sum(1 for s in completed_states if s.get("audit_finding", {}).get("verdict") == "NON-COMPLIANT")
    insufficient  = total - compliant - non_compliant

    print(f"\n{'═'*60}")
    print(f"  ✅ Audit Complete — {total} patient(s) processed")
    print(f"{'═'*60}")
    print(f"  ✅ Compliant:        {compliant}")
    print(f"  ❌ Non-Compliant:    {non_compliant}")
    print(f"  ⚠️  Insufficient Data: {insufficient}")
    print(f"\n  Reports saved to: {REPORTS_DIR.absolute()}/")
    print(f"{'─'*60}\n")


if __name__ == "__main__":
    main()