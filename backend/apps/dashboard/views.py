import json
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.db.models import Q
from django.shortcuts import redirect, render
from django.views.decorators.csrf import ensure_csrf_cookie
from apps.documents.models import AnalystFeedback, DocumentSubmission, SplitPage, StampSignatureRegistry
from apps.documents.schemas import serialize_page_report


def login_view(request):
    if request.user.is_authenticated:
        return redirect("console")
    error = ""
    if request.method == "POST":
        user = authenticate(request, username=(request.POST.get("username") or "").strip(), password=request.POST.get("password") or "")
        if user:
            login(request, user)
            return redirect("console")
        error = "نام کاربری یا رمز عبور اشتباه است."
    return render(request, "auth/login.html", {"error": error})


def logout_view(request):
    logout(request)
    return redirect("login")


@login_required
@ensure_csrf_cookie
def console_view(request):
    decision_filter = (request.GET.get("decision") or "").strip()
    q_search = (request.GET.get("q") or "").strip()

    qs = (
        SplitPage.objects.select_related("submission", "submission__case")
        .prefetch_related("evidences", "evidence_links", "feedbacks__analyst")
        .order_by("-created_at")
    )
    if decision_filter == "random_audit":
        qs = qs.filter(random_audit_selected=True)
    elif decision_filter in {"high_risk", "warning", "review_low_confidence", "low_risk"}:
        qs = qs.filter(decision=decision_filter)
    if q_search:
        qs = qs.filter(
            Q(submission__original_filename__icontains=q_search)
            | Q(submission__case__reference_code__icontains=q_search)
            | Q(submission__case__title__icontains=q_search)
        )

    pages = list(qs[:50])
    selected_id = request.GET.get("page")
    active_page = next((p for p in pages if str(p.id) == selected_id), pages[0] if pages else None)
    active_report = serialize_page_report(active_page) if active_page else None

    registry_items = list(
        StampSignatureRegistry.objects.select_related("source_page").order_by("-created_at")[:12]
    )
    return render(
        request,
        "console.html",
        {
            "pages": pages,
            "active_page": active_page,
            "active_report_json": json.dumps(active_report, ensure_ascii=False) if active_report else "null",
            "verdicts": AnalystFeedback.Verdict.choices,
            "registry_items": registry_items,
            "decision_filter": decision_filter,
            "q_search": q_search,
        },
    )
