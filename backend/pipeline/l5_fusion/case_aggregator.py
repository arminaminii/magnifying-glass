"""Layer 5.5 — Case-Level Multi-Page / Multi-Document Aggregation."""
from typing import Any, Dict, List


def aggregate_case_verdict(pages_payload: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not pages_payload:
        return {"case_risk_score": 0.0, "case_decision": "pending", "case_alerts": []}

    risks = [float(p.get("risk_score") or 0.0) for p in pages_payload]
    decisions = [str(p.get("decision") or "pending") for p in pages_payload]
    max_risk = max(risks)

    high_pages = [p for p in pages_payload if p.get("decision") == "high_risk"]
    review_pages = [p for p in pages_payload if p.get("decision") == "review_low_confidence"]
    warn_pages = [p for p in pages_payload if p.get("decision") == "warning"]

    case_risk = min(99.0, round(max_risk + 4.0 * (len(high_pages) - 1), 2)) if len(high_pages) >= 2 else round(max_risk, 2)

    if high_pages:
        case_decision = "high_risk"
    elif review_pages:
        case_decision = "review_low_confidence"
    elif warn_pages:
        case_decision = "warning"
    else:
        case_decision = "low_risk"

    alerts: List[Dict[str, Any]] = []
    if high_pages:
        alerts.append({
            "code": "CASE-HIGH-RISK-PAGES",
            "severity": "critical" if len(high_pages) >= 2 else "high",
            "message_fa": f"در این پرونده تعداد {len(high_pages)} برگ از {len(pages_payload)} برگ در وضعیت ریسک بالا قرار دارد.",
        })
    if review_pages:
        alerts.append({
            "code": "CASE-NEEDS-HUMAN-REVIEW",
            "severity": "medium",
            "message_fa": f"تعداد {len(review_pages)} برگ به دلیل اطمینان پایین نیازمند بازبینی انسانی است.",
        })
    if any(p.get("has_abc_convergence") for p in pages_payload):
        alerts.append({
            "code": "CASE-ABC-CONVERGENCE",
            "severity": "critical",
            "message_fa": "در حداقل یک برگ این پرونده الگوی جعل ترکیبی چندناحیه‌ای (A+B→C) تایید شد.",
        })

    return {
        "case_risk_score": case_risk,
        "case_decision": case_decision,
        "page_counts": {
            "total": len(pages_payload),
            "high_risk": len(high_pages),
            "warning": len(warn_pages),
            "review_low_confidence": len(review_pages),
            "low_risk": sum(1 for d in decisions if d == "low_risk"),
        },
        "case_alerts": alerts,
    }
