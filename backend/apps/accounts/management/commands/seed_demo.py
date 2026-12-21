import io
from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand
from PIL import Image, ImageDraw
from apps.accounts.models import UserProfile
from apps.documents.models import Case, DocumentSubmission, EvidenceItem, EvidenceLink, SplitPage
from apps.documents.storage import get_storage_backend


def _make_demo_image() -> bytes:
    w, h = 920, 1220
    img = Image.new("RGB", (w, h), (247, 248, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle([28, 28, w - 28, h - 28], outline=(205, 212, 222), width=3)
    draw.rectangle([50, 52, w - 50, 170], fill=(235, 240, 248), outline=(180, 192, 210), width=2)
    for i, y in enumerate([230, 285, 340, 395]):
        draw.rectangle([w - 220, y, w - 75, y + 18], fill=(80, 92, 110))
        for x in range(85, w - 245, 14):
            if i == 1 and 260 <= x <= 410:
                continue
            draw.ellipse([x, y + 12, x + 3, y + 15], fill=(130, 138, 150))
    draw.rectangle([255, 272, 430, 314], fill=(255, 255, 255))
    draw.rectangle([90, 1020, 270, 1075], fill=(244, 245, 248), outline=(228, 232, 238), width=1)
    draw.rectangle([580, 995, 815, 1140], fill=(252, 253, 255), outline=(230, 235, 245), width=2)
    draw.text((92, 60), "SYNTHETIC DEMO DOC - NO REAL PII", fill=(100, 116, 139))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


class Command(BaseCommand):
    help = "Create demo accounts (analyst, admin) and one synthetic demo case."

    def handle(self, *args, **options):
        User = get_user_model()
        for username, password, role, is_super in [
            ("admin", "Admin@12345", UserProfile.Role.ADMIN, True),
            ("analyst", "Analyst@12345", UserProfile.Role.OPERATOR, False),
        ]:
            user, created = User.objects.get_or_create(
                username=username,
                defaults={"email": f"{username}@example.local", "is_superuser": is_super, "is_staff": is_super},
            )
            if created:
                user.set_password(password)
                user.save()
            profile, _ = UserProfile.objects.get_or_create(user=user)
            profile.role = role
            profile.save()

        if DocumentSubmission.objects.exists():
            return

        storage = get_storage_backend()
        raw_bytes = _make_demo_image()
        key = "demo/synthetic_invoice_001.jpg"
        storage.save_bytes(key, raw_bytes, content_type="image/jpeg")

        owner = User.objects.get(username="analyst")
        case = Case.objects.create(title="پرونده نمایشی مصنوعی (پنل واحد)", reference_code="DEMO-1405-001", owner=owner)
        sub = DocumentSubmission.objects.create(
            case=case,
            owner=owner,
            original_filename="synthetic_demo_invoice.jpg",
            mime_type="image/jpeg",
            file_size_bytes=len(raw_bytes),
            sha256_hash="0" * 64,
            storage_key=key,
            status=DocumentSubmission.Status.COMPLETED,
            progress_percent=100,
            triage_alerts=[{"code": "DEMO-FIXTURE", "severity": "info", "message_fa": "نمونه مصنوعی فاز ۰ برای تست آپلود، Canvas ۸ لایه و گراف A→B→C."}],
            audit_meta={"pipeline_version": "0.1.0-single-panel", "inference_backend": "local_stub"},
        )
        page = SplitPage.objects.create(
            submission=sub,
            page_index=1,
            doc_index=1,
            raw_object_key=key,
            width=920,
            height=1220,
            bbox_in_parent=[0, 0, 920, 1220],
            status=SplitPage.Status.COMPLETED,
            risk_score=84.5,
            confidence_score=78.0,
            decision=SplitPage.Decision.HIGH_RISK,
            persian_summary="نمونه نمایشی مصنوعی: ارتباط کپی زمینه (A) و رقم (B) به مقصد (C) و هاله امضا در پنل واحد نمایش داده می‌شود.",
            layers_manifest={k: {"available": True} for k in ["original", "noise_residual", "noise_variance", "ela", "jpeg_grid", "copy_move", "edge_sharpness", "combined"]},
        )
        ev_a = EvidenceItem.objects.create(page=page, rule_code="BG-COPY-01", layer_name="copy_move", severity="medium", confidence=82, bbox=[90, 1020, 270, 1075], role_in_graph="source_bg", title_fa="منبع زمینه (A)", description_fa="بافت پس‌زمینه")
        ev_b = EvidenceItem.objects.create(page=page, rule_code="DIG-COPY-01", layer_name="copy_move", severity="high", confidence=86, bbox=[105, 686, 225, 706], role_in_graph="source_digit", title_fa="منبع رقم (B)", description_fa="شکل رقم مرجع")
        ev_c = EvidenceItem.objects.create(page=page, rule_code="DOTLINE-01", layer_name="combined", severity="critical", confidence=91, bbox=[255, 272, 430, 314], role_in_graph="target", title_fa="مقصد مشکوک (C)", description_fa="گسستگی خط‌چین و وصله")
        EvidenceLink.objects.create(page=page, source_evidence=ev_a, target_evidence=ev_c, relation_label="A→C", confidence=82)
        EvidenceLink.objects.create(page=page, source_evidence=ev_b, target_evidence=ev_c, relation_label="B→C", confidence=86)
