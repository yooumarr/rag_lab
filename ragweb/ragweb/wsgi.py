"""WSGI entry point for the RAG Lab Django project."""

import os

from django.core.wsgi import get_wsgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "ragweb.settings")

application = get_wsgi_application()
