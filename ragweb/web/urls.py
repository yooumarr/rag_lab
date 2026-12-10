from django.urls import path

from web import views

urlpatterns = [
    path("", views.chat, name="chat"),
    path("access/", views.access, name="access"),
    path("login/", views.login_view, name="login"),
    path("register/", views.register_view, name="register"),
    path("guest/", views.guest_view, name="guest"),
    path("logout/", views.logout_view, name="logout"),
    path("upload/", views.upload, name="upload"),
    path("contribute/", views.contribute, name="contribute"),
    path("save-note/", views.save_note, name="save_note"),
    path("check-faithfulness/", views.check_faithfulness, name="check_faithfulness"),
]
