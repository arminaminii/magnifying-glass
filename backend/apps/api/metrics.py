"""Phase 5B — Lightweight Prometheus-format operational & drift metrics endpoint."""


def build_prometheus_metrics_text(
    total_subs: int,
    failed_subs: int,
    completed_pages: int,
    avg_risk: float,
    avg_conf: float,
    by_decision: dict,
    fb_counts: dict,
) -> str:
    """Pure formatter (unit-testable without live DB)."""
    fp_cnt = int(fb_counts.get("false_positive", 0))
    total_fb = sum(int(v) for v in fb_counts.values())
    fp_rate = round(fp_cnt / float(total_fb), 4) if total_fb > 0 else 0.0

    lines = [
        "# HELP docforensics_submissions_total Total document submissions received",
        "# TYPE docforensics_submissions_total counter",
        f"docforensics_submissions_total {total_subs}",
        "# HELP docforensics_submissions_failed_total Total failed document submissions",
        "# TYPE docforensics_submissions_failed_total counter",
        f"docforensics_submissions_failed_total {failed_subs}",
        "# HELP docforensics_pages_completed_total Total analyzed pages",
        "# TYPE docforensics_pages_completed_total counter",
        f"docforensics_pages_completed_total {completed_pages}",
        "# HELP docforensics_avg_risk_score Mean risk score across completed pages",
        "# TYPE docforensics_avg_risk_score gauge",
        f"docforensics_avg_risk_score {round(float(avg_risk), 2)}",
        "# HELP docforensics_avg_confidence_score Mean confidence score across completed pages",
        "# TYPE docforensics_avg_confidence_score gauge",
        f"docforensics_avg_confidence_score {round(float(avg_conf), 2)}",
        "# HELP docforensics_hitl_false_positive_rate Ratio of analyst-marked false positives (drift indicator)",
        "# TYPE docforensics_hitl_false_positive_rate gauge",
        f"docforensics_hitl_false_positive_rate {fp_rate}",
    ]
    for dec, cnt in sorted((by_decision or {}).items()):
        lines.append(f'docforensics_pages_by_decision{{decision="{dec}"}} {int(cnt)}')
    for verd, cnt in sorted((fb_counts or {}).items()):
        lines.append(f'docforensics_hitl_feedback_total{{verdict="{verd}"}} {int(cnt)}')
    return "\n".join(lines) + "\n"


def prometheus_metrics_view(request):
    from django.db.models import Avg, Count
    from django.http import HttpResponse
    from apps.documents.models import AnalystFeedback, DocumentSubmission, SplitPage

    total_subs = DocumentSubmission.objects.count()
    failed_subs = DocumentSubmission.objects.filter(status=DocumentSubmission.Status.FAILED).count()
    page_agg = SplitPage.objects.filter(status=SplitPage.Status.COMPLETED).aggregate(
        total=Count("id"),
        avg_risk=Avg("risk_score"),
        avg_conf=Avg("confidence_score"),
    )
    by_decision = {
        row["decision"]: row["cnt"]
        for row in SplitPage.objects.values("decision").annotate(cnt=Count("id"))
    }
    fb_counts = {
        row["verdict"]: row["cnt"]
        for row in AnalystFeedback.objects.values("verdict").annotate(cnt=Count("id"))
    }
    body = build_prometheus_metrics_text(
        total_subs=total_subs,
        failed_subs=failed_subs,
        completed_pages=int(page_agg["total"] or 0),
        avg_risk=float(page_agg["avg_risk"] or 0.0),
        avg_conf=float(page_agg["avg_conf"] or 0.0),
        by_decision=by_decision,
        fb_counts=fb_counts,
    )
    return HttpResponse(body, content_type="text/plain; version=0.0.4; charset=utf-8")
