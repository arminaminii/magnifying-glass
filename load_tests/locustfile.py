"""Locust Load Test for DocForensics (Target: 20,000 docs/day + 3x office-hour burst ~ 1.4 req/sec)."""
import io
import os
from locust import HttpUser, between, task
from PIL import Image, ImageDraw


def _make_synthetic_jpeg(quality: int = 88) -> bytes:
    img = Image.new("RGB", (800, 1000), (242, 243, 246))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 40, 760, 150], outline=(40, 40, 40), width=2)
    for y in range(200, 820, 60):
        draw.line([(60, y), (740, y)], fill=(90, 90, 90), width=2)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


PAYLOAD_BYTES = _make_synthetic_jpeg()


class DocForensicsUser(HttpUser):
    wait_time = between(1.5, 4.0)

    def on_start(self):
        username = os.getenv("LOCUST_USER", "analyst")
        password = os.getenv("LOCUST_PASS", "Analyst@12345")
        self.client.get("/login/")
        csrf = self.client.cookies.get("csrftoken", "")
        self.client.post(
            "/login/",
            data={"username": username, "password": password, "csrfmiddlewaretoken": csrf},
            headers={"Referer": f"{self.host}/login/"},
        )

    @task(6)
    def upload_and_check_submission(self):
        csrf = self.client.cookies.get("csrftoken", "")
        with self.client.post(
            "/api/v1/submissions/",
            data={"case_title": "load_test_case"},
            files={"files": ("synthetic_load.jpg", PAYLOAD_BYTES, "image/jpeg")},
            headers={"X-CSRFToken": csrf},
            catch_response=True,
        ) as resp:
            if resp.status_code == 202:
                resp.success()
            else:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:120]}")

    @task(3)
    def poll_submissions_list(self):
        self.client.get("/api/v1/submissions/")

    @task(1)
    def check_health_and_metrics(self):
        self.client.get("/api/v1/health/")
        self.client.get("/api/v1/metrics/")
