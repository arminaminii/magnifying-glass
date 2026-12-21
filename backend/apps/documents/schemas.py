from typing import Any, Dict
from .models import DocumentSubmission, SplitPage

DECISION_LABELS_FA = {
    SplitPage.Decision.PENDING: "در حال بررسی",
    SplitPage.Decision.LOW_RISK: "سالم / ریسک پایین",
    SplitPage.Decision.WARNING: "هشدار نرم",
    SplitPage.Decision.HIGH_RISK: "ریسک بالا (مشکوک به دستکاری)",
    SplitPage.Decision.REVIEW_LOW_CONF: "نیاز به بازبینی انسانی",
}


def serialize_page_report(page: SplitPage) -> Dict[str, Any]:
    return {
        "page_id": str(page.id),
        "page_index": page.page_index,
        "doc_index": page.doc_index,
        "status": page.status,
        "dimensions": {"width": page.width, "height": page.height},
        "bbox_in_parent": page.bbox_in_parent,
        "med_roi_masks": page.med_roi_masks,
        "triage_alerts": page.submission.triage_alerts,
        "sha256_hash": page.submission.sha256_hash,
        "phash": page.submission.phash,
        "risk_score": round(page.risk_score, 2) if page.risk_score is not None else None,
        "confidence_score": round(page.confidence_score, 2) if page.confidence_score is not None else None,
        "decision": page.decision,
        "decision_label_fa": DECISION_LABELS_FA.get(page.decision, page.decision),
        "random_audit_selected": page.random_audit_selected,
        "persian_summary": page.persian_summary,
        "forensic_report_fa": page.forensic_report_fa,
        "evidence_graph": page.evidence_graph,
        "feature_vector": page.feature_vector,
        "layers_manifest": page.layers_manifest,
        "layer_scores": page.layer_scores,
        "audit_meta": page.audit_meta,
        "image_url": f"/api/v1/pages/{page.id}/image/",
        "evidences": [
            {
                "id": str(ev.id),
                "rule_code": ev.rule_code,
                "layer_name": ev.layer_name,
                "severity": ev.severity,
                "confidence": round(ev.confidence, 2),
                "bbox": ev.bbox,
                "linked_group_id": ev.linked_group_id,
                "role_in_graph": ev.role_in_graph,
                "title_fa": ev.title_fa,
                "description_fa": ev.description_fa,
                "metadata": ev.metadata,
            }
            for ev in page.evidences.all()
        ],
        "evidence_links": [
            {
                "id": str(link.id),
                "source_id": str(link.source_evidence_id),
                "target_id": str(link.target_evidence_id),
                "relation_label": link.relation_label,
                "confidence": round(link.confidence, 2),
            }
            for link in page.evidence_links.all()
        ],
        "feedbacks": [
            {
                "id": str(fb.id),
                "analyst": fb.analyst.username if fb.analyst else None,
                "verdict": fb.verdict,
                "verdict_label_fa": fb.get_verdict_display(),
                "notes": fb.notes,
                "created_at": fb.created_at.isoformat(),
            }
            for fb in page.feedbacks.select_related("analyst").all()
        ],
    }


def serialize_submission_report(sub: DocumentSubmission, include_pages: bool = True) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "submission_id": str(sub.id),
        "case_id": str(sub.case_id),
        "case_reference": sub.case.reference_code,
        "case_title": sub.case.title,
        "case_risk_score": sub.case.case_risk_score,
        "case_decision": sub.case.case_decision,
        "case_alerts": sub.case.case_alerts,
        "original_filename": sub.original_filename,
        "mime_type": sub.mime_type,
        "file_size_bytes": sub.file_size_bytes,
        "sha256_hash": sub.sha256_hash,
        "status": sub.status,
        "status_label_fa": sub.get_status_display(),
        "progress_percent": sub.progress_percent,
        "is_duplicate": sub.is_duplicate,
        "ui_wrap_detected": sub.ui_wrap_detected,
        "triage_alerts": sub.triage_alerts,
        "audit_meta": sub.audit_meta,
        "phase8_semantic_hook": sub.semantic_phase8_payload or {"enabled": False, "status": "reserved"},
        "created_at": sub.created_at.isoformat(),
        "sse_stream_url": f"/api/v1/submissions/{sub.id}/stream/",
    }
    if include_pages:
        data["split_pages"] = [
            serialize_page_report(p)
            for p in sub.pages.prefetch_related("evidences", "evidence_links", "feedbacks__analyst").all()
        ]
    return data
