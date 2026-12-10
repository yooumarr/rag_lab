"""Django settings for the RAG Lab web project.

The Django layer is a thin UI on top of the framework-agnostic services in
``rag_lab`` (RAG strategies, knowledge base, note store). It intentionally has
no ORM models: the SQLite databases are owned by ``rag_lab`` and the session
store is cookie-based.
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DEBUG = os.environ.get("RAG_LAB_DJANGO_DEBUG", "1") == "1"
_configured_secret = os.environ.get("RAG_LAB_DJANGO_SECRET")
if DEBUG:
    # Rotate the signing key for each development-server process so a restart
    # ends existing signed-cookie sessions, even when a local key is configured.
    SECRET_KEY = (
        f"{_configured_secret or secrets.token_urlsafe(50)}:"
        f"{secrets.token_urlsafe(32)}"
    )
else:
    # Keep production sessions valid across worker restarts when configured.
    SECRET_KEY = _configured_secret or secrets.token_urlsafe(50)

ALLOWED_HOSTS = [
    "127.0.0.1",
    "localhost",
    "rag-lab-by-umar.duckdns.org",
]
CSRF_TRUSTED_ORIGINS = ["https://rag-lab-by-umar.duckdns.org"]

INSTALLED_APPS = [
    "django.contrib.staticfiles",
    "web",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "ragweb.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.template.context_processors.debug",
            ],
        },
    },
]

WSGI_APPLICATION = "ragweb.wsgi.application"

# Django itself stores nothing in the databases; rag_usage.db and notes.db
# belong to the rag_lab services. This file would only hold Django-internal
# tables if migrations were ever run.
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "ragweb.sqlite3",
    }
}

# Cookie-based sessions: we only store small keys (account id / guest id /
# flash messages), so no server-side session table is needed.
SESSION_ENGINE = "django.contrib.sessions.backends.signed_cookies"
SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = "Lax"
SESSION_COOKIE_AGE = 60 * 60 * 24 * 14

# Document upload cap (per file and per request body).
DATA_UPLOAD_MAX_MEMORY_SIZE = 50 * 1024 * 1024
FILE_UPLOAD_MAX_MEMORY_SIZE = 50 * 1024 * 1024

STATIC_URL = "static/"
STATICFILES_DIRS = [BASE_DIR / "web" / "static"]
STATIC_ROOT = BASE_DIR / "staticfiles"

LANGUAGE_CODE = "en"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"
