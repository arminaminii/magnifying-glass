"""Phase 6.2 — Hardened Production Django Settings (TLS, HSTS, Throttling, Structured Logging)."""
import os
from .base import *  # noqa: F401,F403

DEBUG = False

# Security Headers & Cookie Hardening (toggleable via env when behind HTTP-only internal load balancer)
ENABLE_HTTPS_HARDENING = os.getenv("ENABLE_HTTPS_HARDENING", "true").lower() == "true"
SECURE_SSL_REDIRECT = ENABLE_HTTPS_HARDENING
SESSION_COOKIE_SECURE = ENABLE_HTTPS_HARDENING
CSRF_COOKIE_SECURE = ENABLE_HTTPS_HARDENING
SECURE_HSTS_SECONDS = 31536000 if ENABLE_HTTPS_HARDENING else 0
SECURE_HSTS_INCLUDE_SUBDOMAINS = ENABLE_HTTPS_HARDENING
SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_REFERRER_POLICY = "same-origin"
X_FRAME_OPTIONS = "DENY"
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")

# API Rate Limiting (protects GPU/CPU queues from burst abuse)
REST_FRAMEWORK = {
    **REST_FRAMEWORK,
    "DEFAULT_THROTTLE_CLASSES": [
        "rest_framework.throttling.AnonRateThrottle",
        "rest_framework.throttling.UserRateThrottle",
    ],
    "DEFAULT_THROTTLE_RATES": {
        "anon": os.getenv("DRF_THROTTLE_ANON", "30/minute"),
        "user": os.getenv("DRF_THROTTLE_USER", "240/minute"),
    },
}

# Structured Production Logging
LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "structured": {
            "format": '{"time":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}'
        }
    },
    "handlers": {
        "console": {"class": "logging.StreamHandler", "formatter": "structured"}
    },
    "root": {"handlers": ["console"], "level": os.getenv("LOG_LEVEL", "INFO")},
}
