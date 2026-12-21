import io
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from PIL import Image
from rest_framework.test import APIClient
from apps.documents.models import AnalystFeedback, DocumentSubmission, SplitPage


def _make_jpeg_bytes(size=(300, 400)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (245, 245, 245)).save(buf, format="JPEG")
    return buf.getvalue()


@override_settings(CELERY_TASK_ALWAYS_EAGER=True, STORAGE_BACKEND="local")
class SinglePanelPhase0Tests(TestCase):
    def setUp(self):
        User = get_user_model()
        self.user = User.objects.create_user(username="op1", password="Password123!")

    def test_upload_and_single_panel_report(self):
        client = APIClient()
        client.force_authenticate(user=self.user)
        uploaded = SimpleUploadedFile("sample.jpg", _make_jpeg_bytes(), content_type="image/jpeg")
        resp = client.post("/api/v1/submissions/", {"files": [uploaded], "case_title": "تست پنل واحد"}, format="multipart")
        self.assertEqual(resp.status_code, 202, resp.content)
        sub_id = resp.json()["submissions"][0]["submission_id"]
        sub = DocumentSubmission.objects.get(id=sub_id)
        self.assertEqual(sub.status, DocumentSubmission.Status.COMPLETED)
        page = SplitPage.objects.get(submission=sub)

        fb_resp = client.post(
            f"/api/v1/pages/{page.id}/feedback/",
            {"verdict": AnalystFeedback.Verdict.BENIGN_LEGITIMATE, "notes": "تایید در پنل واحد"},
            format="json",
        )
        self.assertEqual(fb_resp.status_code, 201)
