# 🏥 Clinical Compliance Audit — Batch Summary Report

**Date:** 2026-05-04 08:47 UTC
**Total Patients Audited:** 6
**System:** Clinical Guideline Compliance Auditor v1.0 (LangGraph + PageIndex Structural RAG)

---

## 📊 Aggregate Results

| Verdict | Count | % |
|---------|-------|---|
| ✅ COMPLIANT | 2 | 33% |
| ❌ NON-COMPLIANT | 4 | 67% |

## 🔴 Critical Cases Requiring Immediate Attention

- **Maria Santos (PT-004)**: CRITICAL — ANTIBIOTIC ESCALATION: Meropenem prescribed as first-line empiric antibiotic. P...

## 📋 Patient-by-Patient Summary

| ID | Patient | Manual Used | Verdict | Severity |
|----|---------|-------------|---------|----------|
| PT-001 | Ahmed Hassan | NICE Hypertension in Adults: Diagnosis... | ❌ NON-COMPLIANT | 🟠 MODERATE |
| PT-002 | Fatima Al-Rashid | NICE Hypertension in Adults: Diagnosis... | ✅ COMPLIANT | 🟢 NONE |
| PT-003 | James Okonkwo | NICE Hypertension in Adults: Diagnosis... | ❌ NON-COMPLIANT | 🟠 MODERATE |
| PT-004 | Maria Santos | NICE Sepsis: Risk Stratification and M... | ❌ NON-COMPLIANT | 🔴 CRITICAL |
| PT-005 | Rania Khalid | WHO AWaRe Antibiotic Book — Community ... | ❌ NON-COMPLIANT | 🟠 MODERATE |
| PT-006 | Omar Farooq | NICE Hypertension in Adults: Diagnosis... | ✅ COMPLIANT | 🟢 NONE |

## 🗂 Clinical Manuals Referenced

| Manual | Patients Audited |
|--------|-----------------|
| NICE Hypertension in Adults (NG136) | PT-001, PT-002, PT-003, PT-006 |
| NICE Sepsis: Risk Stratification (NG51) | PT-004 |
| WHO AWaRe Antibiotic Book | PT-005 |

---

## 🔑 Key Findings

1. **Diabetic Hypertension**: 2/4 hypertensive patients were prescribed wrong drug class (CCB instead of ACE inhibitor)
2. **Sepsis Antibiotic Stewardship**: 1 case of Meropenem over-escalation — 'Reserve' antibiotic used as first-line
3. **Antibiotic Overprescribing**: Amoxicillin prescribed for diagnosed viral pharyngitis — direct contradiction
4. **HFrEF Gap**: Patient with Heart Failure not started on ACE inhibitor (cornerstone of HFrEF therapy)

---

*Batch audit completed at 2026-05-04 08:47 UTC*
*Reports saved to: reports/*
