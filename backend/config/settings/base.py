import os
from pathlib import Path
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
REPO_ROOT = BACKEND_DIR.parent
load_dotenv(REPO_ROOT / ".env")

SECRET_KEY = os.getenv("DJANGO_SECRET_KEY", "dev-only-insecure-secret-key-change-me")
DEBUG = os.getenv("DJANGO_DEBUG", "false").lower() == "true"
ALLOWED_HOSTS = [h.strip() for h in os.getenv("DJANGO_ALLOWED_HOSTS", "localhost,127.0.0.1").split(",") if h.strip()]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "rest_framework",
    "apps.accounts",
    "apps.documents",
    "apps.api",
    "apps.dashboard",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "whitenoise.middleware.WhiteNoiseMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [REPO_ROOT / "frontend" / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "config.wsgi.application"
ASGI_APPLICATION = "config.asgi.application"

USE_SQLITE = os.getenv("USE_SQLITE", "true").lower() == "true"
if USE_SQLITE:
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": BACKEND_DIR / "db.sqlite3",
        }
    }
else:
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.postgresql",
            "NAME": os.getenv("POSTGRES_DB", "docforensics"),
            "USER": os.getenv("POSTGRES_USER", "docforensics"),
            "PASSWORD": os.getenv("POSTGRES_PASSWORD", "docforensics_dev_pass"),
            "HOST": os.getenv("POSTGRES_HOST", "localhost"),
            "PORT": os.getenv("POSTGRES_PORT", "5432"),
            "CONN_MAX_AGE": 60,
        }
    }

LANGUAGE_CODE = "fa"
TIME_ZONE = "Asia/Tehran"
USE_I18N = True
USE_TZ = True

STATIC_URL = "/static/"
STATICFILES_DIRS = [REPO_ROOT / "frontend" / "static"]
STATIC_ROOT = BACKEND_DIR / "staticfiles"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
LOGIN_URL = "/login/"
LOGIN_REDIRECT_URL = "/"
LOGOUT_REDIRECT_URL = "/login/"

REST_FRAMEWORK = {
    "DEFAULT_AUTHENTICATION_CLASSES": ["rest_framework.authentication.SessionAuthentication"],
    "DEFAULT_PERMISSION_CLASSES": ["rest_framework.permissions.IsAuthenticated"],
}

CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/1")
CELERY_ACCEPT_CONTENT = ["json"]
CELERY_TASK_SERIALIZER = "json"
CELERY_RESULT_SERIALIZER = "json"
CELERY_TIMEZONE = TIME_ZONE
CELERY_TASK_ALWAYS_EAGER = os.getenv("CELERY_TASK_ALWAYS_EAGER", "true").lower() == "true"
CELERY_TASK_EAGER_PROPAGATES = False
CELERY_RESULT_EXTENDED = True
CELERY_BROKER_CONNECTION_RETRY_ON_STARTUP = True

STORAGE_BACKEND = os.getenv("STORAGE_BACKEND", "local").lower()
LOCAL_STORAGE_ROOT = REPO_ROOT / "local_storage"
S3_ENDPOINT_URL = os.getenv("S3_ENDPOINT_URL", "http://localhost:9000")
S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY", "docforensics_admin")
S3_SECRET_KEY = os.getenv("S3_SECRET_KEY", "docforensics_secret_change_me")
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "docforensics")
S3_REGION = os.getenv("S3_REGION", "us-east-1")
S3_USE_SSL = os.getenv("S3_USE_SSL", "false").lower() == "true"

INFERENCE_BACKEND = os.getenv("INFERENCE_BACKEND", "local_stub")
TRITON_URL = os.getenv("TRITON_URL", "localhost:8001")
ENABLE_PHASE8_SEMANTIC_HOOK = os.getenv("ENABLE_PHASE8_SEMANTIC_HOOK", "false").lower() == "true"
RANDOM_AUDIT_SAMPLE_RATE = float(os.getenv("RANDOM_AUDIT_SAMPLE_RATE", "0.12"))
MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "25"))
DATA_UPLOAD_MAX_MEMORY_SIZE = MAX_UPLOAD_SIZE_MB * 1024 * 1024
FILE_UPLOAD_MAX_MEMORY_SIZE = MAX_UPLOAD_SIZE_MB * 1024 * 1024
ALLOWED_UPLOAD_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp", ".bmp", ".pdf"}

DOCSPLIT_BACKEND = os.getenv("DOCSPLIT_BACKEND", "opencv").lower()
DOCSPLIT_MODEL_WEIGHTS = os.getenv("DOCSPLIT_MODEL_WEIGHTS", "")
PDF_RENDER_DPI = int(os.getenv("PDF_RENDER_DPI", "200"))

# Phase 4A (Layer 3: Deep Learning Models & License Compliance)
WEIGHTS_DIR = Path(os.getenv("WEIGHTS_DIR", str(REPO_ROOT / "weights")))
ALLOW_NONCOMMERCIAL_WEIGHTS = os.getenv("ALLOW_NONCOMMERCIAL_WEIGHTS", "false").lower() == "true"
INTERNALLY_RETRAINED_MODELS = [
    m.strip().lower() for m in os.getenv("INTERNALLY_RETRAINED_MODELS", "").split(",") if m.strip()
]

# Phase 4B (Layer 4.5: Cross-Document Intelligence & Stamp/Signature Registry)
CROSSDOC_MAX_ARCHIVE_PEERS = int(os.getenv("CROSSDOC_MAX_ARCHIVE_PEERS", "12"))
REQUIRE_STAMP_OR_SIGNATURE = os.getenv("REQUIRE_STAMP_OR_SIGNATURE", "false").lower() == "true"

# Phase 5 (Layer 5: Evidence Graph, Calibrated Fusion Model, HITL & Rule Engine)
FUSION_POLICY_PROFILE = os.getenv("FUSION_POLICY_PROFILE", "balanced").lower()
FUSION_MODEL_PATH = Path(os.getenv("FUSION_MODEL_PATH", str(WEIGHTS_DIR / "fusion_model.joblib")))
