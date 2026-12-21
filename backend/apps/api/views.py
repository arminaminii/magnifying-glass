import json
import mimetypes
import time
import uuid
from pathlib import Path
from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.db import connection
from django.http import HttpResponse, HttpResponseForbidden, StreamingHttpResponse
from django.shortcuts import get_object_or_404
from rest_framework import status
from rest_framework.parsers import FormParser, JSONParser, MultiPartParser
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from rest_framework.views import APIView
from apps.documents.models import AnalystFeedback, AuditLog, Case, DocumentSubmission, SplitPage, StampSignatureRegistry
from apps.documents.schemas import serialize_page_report, serialize_submission_report
from apps.documents.storage import get_storage_backend
from .exporters import render_printable_html_report, sign_forensic_dossier
from pipeline.tasks import triage_submission_task


class HealthCheckView(APIView):
    permission_classes = [AllowAny]

    def get(self, request):
        db_ok = True
        try:
            with connection.cursor() as cursor:
                cursor.execute("SELECT 1")
        except Exception:
            db_ok = False
        return Response({
            "status": "ok" if db_ok else "degraded",
            "version": "0.8.0",
            "db": db_ok,
            "storage_backend": settings.STORAGE_BACKEND,
            "storage_ok": get_storage_backend().health_check(),
            "celery_eager": settings.CELERY_TASK_ALWAYS_EAGER,
        })


class SubmissionListCreateView(APIView):
    permission_classes = [IsAuthenticated]
    parser_classes = [MultiPartParser, FormParser]

    def get(self, request):
        qs = DocumentSubmission.objects.select_related("case").prefetch_related("pages__evidences", "pages__evidence_links", "pages__feedbacks__analyst")[:40]
        return Response({"results": [serialize_submission_report(s, True) for s in qs]})

    def post(self, request):
        files = request.FILES.getlist("files") or request.FILES.getlist("file")
        if not files:
            return Response({"error": "هیچ فایلی انتخاب نشده است."}, status=status.HTTP_400_BAD_REQUEST)

        case_title = (request.data.get("case_title") or "ارزیابی سند").strip()[:255]
        semantic_payload = {}
        raw_sem = request.data.get("semantic_payload")
        if raw_sem:
            try:
                semantic_payload = json.loads(raw_sem) if isinstance(raw_sem, str) else dict(raw_sem)
            except Exception:
                semantic_payload = {}
        if str(request.data.get("enable_phase8", "")).lower() == "true":
            semantic_payload["_user_enabled"] = True
        case = Case.objects.create(title=case_title, owner=request.user)
        storage = get_storage_backend()
        max_bytes = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        created = []
        rejected = []

        for uploaded in files:
            ext = Path(uploaded.name).suffix.lower()
            if ext not in settings.ALLOWED_UPLOAD_EXTENSIONS:
                rejected.append({"filename": uploaded.name, "reason": "فرمت غیرمجاز"})
                continue
            if uploaded.size > max_bytes:
                rejected.append({"filename": uploaded.name, "reason": "حجم بیش از حد مجاز"})
                continue

            raw_bytes = uploaded.read()
            mime = uploaded.content_type or mimetypes.guess_type(uploaded.name)[0] or "application/octet-stream"
            sub_id = uuid.uuid4()
            safe_name = Path(uploaded.name).name.replace(" ", "_")
            key = f"raw/{case.id}/{sub_id}/{safe_name}"
            storage.save_bytes(key, raw_bytes, content_type=mime)

            sub = DocumentSubmission.objects.create(
                id=sub_id,
                case=case,
                owner=request.user,
                original_filename=uploaded.name,
                mime_type=mime,
                file_size_bytes=len(raw_bytes),
                storage_key=key,
                status=DocumentSubmission.Status.PENDING,
                progress_percent=5,
                semantic_phase8_payload=semantic_payload,
            )
            if settings.CELERY_TASK_ALWAYS_EAGER:
                triage_submission_task(str(sub.id))
            else:
                triage_submission_task.delay(str(sub.id))
            sub.refresh_from_db()
            _record_audit(request, "submission.upload", "submission", str(sub.id), {"filename": sub.original_filename})
            created.append(serialize_submission_report(sub, True))

        if not created:
            return Response({"error": "فایل معتبری دریافت نشد.", "rejected": rejected}, status=status.HTTP_400_BAD_REQUEST)
        return Response({"case_id": str(case.id), "submissions": created, "rejected": rejected}, status=status.HTTP_202_ACCEPTED)


class SubmissionDetailView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request, submission_id):
        sub = get_object_or_404(DocumentSubmission.objects.select_related("case"), id=submission_id)
        return Response(serialize_submission_report(sub, True))


@login_required
def submission_sse_stream(request, submission_id):
    get_object_or_404(DocumentSubmission, id=submission_id)

    def gen():
        terminal = {DocumentSubmission.Status.COMPLETED, DocumentSubmission.Status.FAILED}
        for _ in range(40):
            fresh = DocumentSubmission.objects.select_related("case").prefetch_related("pages__evidences", "pages__evidence_links", "pages__feedbacks__analyst").get(id=submission_id)
            yield f"data: {json.dumps(serialize_submission_report(fresh, True), ensure_ascii=False)}\n\n"
            if fresh.status in terminal:
                break
            time.sleep(0.75)

    resp = StreamingHttpResponse(gen(), content_type="text/event-stream")
    resp["Cache-Control"] = "no-cache"
    return resp


class PageDetailView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request, page_id):
        page = get_object_or_404(SplitPage.objects.select_related("submission", "submission__case").prefetch_related("evidences", "evidence_links", "feedbacks__analyst"), id=page_id)
        return Response(serialize_page_report(page))


@login_required
def page_image_view(request, page_id):
    page = get_object_or_404(SplitPage.objects.select_related("submission"), id=page_id)
    storage = get_storage_backend()
    if not storage.exists(page.raw_object_key):
        return HttpResponse(status=404)
    mime = mimetypes.guess_type(page.raw_object_key)[0] or page.submission.mime_type or "application/octet-stream"
    return HttpResponse(storage.read_bytes(page.raw_object_key), content_type=mime)


class PageFeedbackCreateView(APIView):
    permission_classes = [IsAuthenticated]
    parser_classes = [JSONParser]

    def post(self, request, page_id):
        page = get_object_or_404(SplitPage, id=page_id)
        verdict = request.data.get("verdict")
        if verdict not in {c[0] for c in AnalystFeedback.Verdict.choices}:
            return Response({"error": "رای معتبر نیست."}, status=status.HTTP_400_BAD_REQUEST)
        fb = AnalystFeedback.objects.create(
            page=page,
            analyst=request.user,
            verdict=verdict,
            notes=(request.data.get("notes") or "").strip(),
            model_version_snapshot=page.audit_meta or {},
        )
        _record_audit(request, "hitl.feedback", "page", str(page.id), {"verdict": fb.verdict})
        return Response({"id": str(fb.id), "verdict": fb.verdict, "verdict_label_fa": fb.get_verdict_display(), "notes": fb.notes, "analyst": request.user.username, "created_at": fb.created_at.isoformat()}, status=status.HTTP_201_CREATED)


ALLOWED_LAYER_NAMES = {
    "ela", "jpeg_grid", "noise_residual", "noise_variance",
    "copy_move", "edge_sharpness", "deep_mask", "combined",
}


@login_required
def page_layer_image_view(request, page_id, layer_name):
    if layer_name not in ALLOWED_LAYER_NAMES:
        return HttpResponse(status=404)
    page = get_object_or_404(SplitPage, id=page_id)
    entry = (page.layers_manifest or {}).get(layer_name) or {}
    obj_key = entry.get("object_key")
    if not obj_key:
        return HttpResponse(status=404)
    storage = get_storage_backend()
    if not storage.exists(obj_key):
        return HttpResponse(status=404)
    resp = HttpResponse(storage.read_bytes(obj_key), content_type="image/png")
    resp["Cache-Control"] = "private, max-age=300"
    return resp


class StampRegistryListView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request):
        qs = StampSignatureRegistry.objects.select_related("source_page", "source_page__submission").order_by("-created_at")[:60]
        return Response({
            "results": [
                {
                    "id": str(r.id),
                    "entity_label": r.entity_label,
                    "kind": r.kind,
                    "kind_label_fa": r.get_kind_display(),
                    "phash": r.phash,
                    "source_page_id": str(r.source_page_id) if r.source_page_id else None,
                    "crop_url": f"/api/v1/registry/{r.id}/crop/" if r.crop_object_key else None,
                    "created_at": r.created_at.isoformat(),
                }
                for r in qs
            ]
        })


@login_required
def registry_crop_image_view(request, entry_id):
    reg = get_object_or_404(StampSignatureRegistry, id=entry_id)
    if not reg.crop_object_key:
        return HttpResponse(status=404)
    storage = get_storage_backend()
    if not storage.exists(reg.crop_object_key):
        return HttpResponse(status=404)
    return HttpResponse(storage.read_bytes(reg.crop_object_key), content_type="image/png")


def _client_ip(request):
    xff = request.META.get("HTTP_X_FORWARDED_FOR")
    if xff:
        return xff.split(",")[0].strip()
    return request.META.get("REMOTE_ADDR")


def _record_audit(request, action: str, target_type: str, target_id: str, details: dict = None):
    try:
        AuditLog.objects.create(
            actor=request.user if getattr(request, "user", None) and request.user.is_authenticated else None,
            action=action,
            target_type=target_type,
            target_id=target_id,
            ip_address=_client_ip(request),
            details=details or {},
        )
    except Exception:
        pass


@login_required
def page_export_json_view(request, page_id):
    page = get_object_or_404(
        SplitPage.objects.select_related("submission", "submission__case")
        .prefetch_related("evidences", "evidence_links", "feedbacks__analyst"),
        id=page_id,
    )
    dossier = serialize_page_report(page)
    dossier["case_reference"] = page.submission.case.reference_code
    dossier["case_title"] = page.submission.case.title
    dossier["original_filename"] = page.submission.original_filename
    signed = sign_forensic_dossier(dossier, secret_key=settings.SECRET_KEY)
    _record_audit(request, "report.export_json", "page", str(page.id), {"sha256": signed["integrity_seal"]["content_sha256"]})
    resp = HttpResponse(json.dumps(signed, indent=2, ensure_ascii=False), content_type="application/json; charset=utf-8")
    resp["Content-Disposition"] = f'attachment; filename="forensic_report_{str(page.id)[:8]}.json"'
    return resp


@login_required
def page_export_html_view(request, page_id):
    page = get_object_or_404(
        SplitPage.objects.select_related("submission", "submission__case")
        .prefetch_related("evidences", "evidence_links", "feedbacks__analyst"),
        id=page_id,
    )
    dossier = serialize_page_report(page)
    dossier["case_reference"] = page.submission.case.reference_code
    dossier["case_title"] = page.submission.case.title
    dossier["original_filename"] = page.submission.original_filename
    signed = sign_forensic_dossier(dossier, secret_key=settings.SECRET_KEY)
    html_doc = render_printable_html_report(signed)
    _record_audit(request, "report.export_html", "page", str(page.id))
    return HttpResponse(html_doc, content_type="text/html; charset=utf-8")


class AuditLogListView(APIView):
    permission_classes = [IsAuthenticated]

    def get(self, request):
        qs = AuditLog.objects.select_related("actor").all()[:100]
        return Response({
            "results": [
                {
                    "id": str(log.id),
                    "actor": log.actor.username if log.actor else None,
                    "action": log.action,
                    "target_type": log.target_type,
                    "target_id": log.target_id,
                    "ip_address": log.ip_address,
                    "details": log.details,
                    "created_at": log.created_at.isoformat(),
                }
                for log in qs
            ]
        })
