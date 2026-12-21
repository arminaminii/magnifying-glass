import uuid
from django.conf import settings
from django.db import models


class Case(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    reference_code = models.CharField(max_length=64, unique=True, blank=True)
    title = models.CharField(max_length=255, default="پرونده جدید")
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True, related_name="cases")
    case_risk_score = models.FloatField(null=True, blank=True)
    case_decision = models.CharField(max_length=32, default="pending")
    case_alerts = models.JSONField(default=list, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def save(self, *args, **kwargs):
        if not self.reference_code:
            self.reference_code = f"CASE-{str(self.id)[:8].upper()}"
        super().save(*args, **kwargs)


class DocumentSubmission(models.Model):
    class Status(models.TextChoices):
        PENDING = "pending", "در صف دریافت"
        TRIAGING = "triaging", "بررسی اولیه (لایه ۰)"
        SPLITTING = "splitting", "تفکیک اسناد (لایه ۱)"
        ANALYZING = "analyzing", "تحلیل موازی عمیق"
        FUSING = "fusing", "ترکیب شواهد"
        COMPLETED = "completed", "تکمیل‌شده"
        FAILED = "failed", "خطا"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    case = models.ForeignKey(Case, on_delete=models.CASCADE, related_name="submissions")
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True, related_name="submissions")
    original_filename = models.CharField(max_length=255)
    mime_type = models.CharField(max_length=120, blank=True, default="")
    file_size_bytes = models.BigIntegerField(default=0)
    sha256_hash = models.CharField(max_length=64, db_index=True, blank=True, default="")
    phash = models.CharField(max_length=64, db_index=True, blank=True, default="")
    storage_key = models.CharField(max_length=512)
    status = models.CharField(max_length=24, choices=Status.choices, default=Status.PENDING, db_index=True)
    progress_percent = models.PositiveSmallIntegerField(default=0)
    triage_alerts = models.JSONField(default=list, blank=True)
    is_duplicate = models.BooleanField(default=False)
    ui_wrap_detected = models.BooleanField(default=False)
    audit_meta = models.JSONField(default=dict, blank=True)
    semantic_phase8_payload = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]


class SplitPage(models.Model):
    class Status(models.TextChoices):
        PENDING = "pending", "در صف"
        RUNNING = "running", "در حال تحلیل"
        COMPLETED = "completed", "تکمیل‌شده"
        FAILED = "failed", "خطا"

    class Decision(models.TextChoices):
        PENDING = "pending", "در حال بررسی"
        LOW_RISK = "low_risk", "سالم / ریسک پایین"
        WARNING = "warning", "هشدار نرم"
        HIGH_RISK = "high_risk", "ریسک بالا (مشکوک به دستکاری)"
        REVIEW_LOW_CONF = "review_low_confidence", "نیاز به بازبینی انسانی"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    submission = models.ForeignKey(DocumentSubmission, on_delete=models.CASCADE, related_name="pages")
    page_index = models.PositiveIntegerField(default=1)
    doc_index = models.PositiveIntegerField(default=1)
    raw_object_key = models.CharField(max_length=512)
    dewarp_object_key = models.CharField(max_length=512, blank=True, default="")
    width = models.PositiveIntegerField(default=0)
    height = models.PositiveIntegerField(default=0)
    bbox_in_parent = models.JSONField(default=list, blank=True)
    med_roi_masks = models.JSONField(default=list, blank=True)
    # Layer 4.5 cached visual signatures for 20k/day cross-document matching (pgvector-ready)
    phash = models.CharField(max_length=64, db_index=True, blank=True, default="")
    visual_bow_vec = models.JSONField(default=list, blank=True)
    sift_cache_key = models.CharField(max_length=512, blank=True, default="")
    status = models.CharField(max_length=24, choices=Status.choices, default=Status.PENDING, db_index=True)
    risk_score = models.FloatField(null=True, blank=True)
    confidence_score = models.FloatField(null=True, blank=True)
    decision = models.CharField(max_length=32, choices=Decision.choices, default=Decision.PENDING, db_index=True)
    random_audit_selected = models.BooleanField(default=False)
    persian_summary = models.TextField(blank=True, default="")
    forensic_report_fa = models.JSONField(default=dict, blank=True)
    evidence_graph = models.JSONField(default=dict, blank=True)
    feature_vector = models.JSONField(default=dict, blank=True)
    layers_manifest = models.JSONField(default=dict, blank=True)
    layer_scores = models.JSONField(default=dict, blank=True)
    audit_meta = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["submission", "page_index", "doc_index"]


class EvidenceItem(models.Model):
    class Severity(models.TextChoices):
        INFO = "info", "اطلاعاتی"
        LOW = "low", "کم"
        MEDIUM = "medium", "متوسط"
        HIGH = "high", "بالا"
        CRITICAL = "critical", "بحرانی"

    class GraphRole(models.TextChoices):
        STANDALONE = "standalone", "مستقل"
        SOURCE_BG = "source_bg", "منبع زمینه (A)"
        SOURCE_DIGIT = "source_digit", "منبع رقم (B)"
        TARGET = "target", "مقصد دستکاری (C)"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    page = models.ForeignKey(SplitPage, on_delete=models.CASCADE, related_name="evidences")
    rule_code = models.CharField(max_length=64, db_index=True)
    layer_name = models.CharField(max_length=40, default="combined")
    severity = models.CharField(max_length=16, choices=Severity.choices, default=Severity.MEDIUM)
    confidence = models.FloatField(default=0.0)
    bbox = models.JSONField(default=list, blank=True)
    linked_group_id = models.CharField(max_length=64, blank=True, default="")
    role_in_graph = models.CharField(max_length=20, choices=GraphRole.choices, default=GraphRole.STANDALONE)
    title_fa = models.CharField(max_length=255)
    description_fa = models.TextField(blank=True, default="")
    metadata = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ["-confidence", "rule_code"]


class EvidenceLink(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    page = models.ForeignKey(SplitPage, on_delete=models.CASCADE, related_name="evidence_links")
    source_evidence = models.ForeignKey(EvidenceItem, on_delete=models.CASCADE, related_name="outgoing_links")
    target_evidence = models.ForeignKey(EvidenceItem, on_delete=models.CASCADE, related_name="incoming_links")
    relation_label = models.CharField(max_length=120, default="ارتباط شواهد")
    confidence = models.FloatField(default=0.0)


class AnalystFeedback(models.Model):
    class Verdict(models.TextChoices):
        CONFIRMED_FORGERY = "confirmed_forgery", "تایید دستکاری / جعل"
        BENIGN_LEGITIMATE = "benign_legitimate", "سالم واقعی"
        FALSE_POSITIVE = "false_positive", "خطای کاذب سامانه"
        NEEDS_ESCALATION = "needs_escalation", "ارجاع به بررسی تخصصی‌تر"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    page = models.ForeignKey(SplitPage, on_delete=models.CASCADE, related_name="feedbacks")
    analyst = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, related_name="feedbacks")
    verdict = models.CharField(max_length=32, choices=Verdict.choices)
    notes = models.TextField(blank=True, default="")
    model_version_snapshot = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]


class StampSignatureRegistry(models.Model):
    class Kind(models.TextChoices):
        STAMP = "stamp", "مهر"
        SIGNATURE = "signature", "امضا"

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    entity_label = models.CharField(max_length=255, db_index=True)
    kind = models.CharField(max_length=16, choices=Kind.choices)
    source_page = models.ForeignKey(SplitPage, on_delete=models.SET_NULL, null=True, blank=True)
    phash = models.CharField(max_length=64, db_index=True, blank=True, default="")
    embedding_json = models.JSONField(default=list, blank=True)
    crop_object_key = models.CharField(max_length=512, blank=True, default="")
    created_at = models.DateTimeField(auto_now_add=True)


class AuditLog(models.Model):
    """Phase 6.2 — Immutable operational audit trail for uploads, exports, HITL verdicts & policy actions."""
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    actor = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.SET_NULL, null=True, blank=True)
    action = models.CharField(max_length=64, db_index=True)
    target_type = models.CharField(max_length=40, blank=True, default="")
    target_id = models.CharField(max_length=64, blank=True, default="", db_index=True)
    ip_address = models.GenericIPAddressField(null=True, blank=True)
    details = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
