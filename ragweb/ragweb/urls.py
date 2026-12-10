"""Root URL configuration for the RAG Lab Django project."""

from django.urls import include, path

urlpatterns = [
    path("", include("web.urls")),
]
