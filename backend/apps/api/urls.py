from django.urls import path
from . import views
from .metrics import prometheus_metrics_view

urlpatterns = [
    path("health/", views.HealthCheckView.as_view(), name="api-health"),
    path("metrics/", prometheus_metrics_view, name="api-metrics"),
    path("submissions/", views.SubmissionListCreateView.as_view(), name="api-submissions"),
    path("submissions/<uuid:submission_id>/", views.SubmissionDetailView.as_view(), name="api-submission-detail"),
    path("submissions/<uuid:submission_id>/stream/", views.submission_sse_stream, name="api-submission-stream"),
    path("pages/<uuid:page_id>/", views.PageDetailView.as_view(), name="api-page-detail"),
    path("pages/<uuid:page_id>/image/", views.page_image_view, name="api-page-image"),
    path("pages/<uuid:page_id>/layer/<str:layer_name>/", views.page_layer_image_view, name="api-page-layer-image"),
    path("pages/<uuid:page_id>/feedback/", views.PageFeedbackCreateView.as_view(), name="api-page-feedback"),
    path("pages/<uuid:page_id>/export/json/", views.page_export_json_view, name="api-page-export-json"),
    path("pages/<uuid:page_id>/export/html/", views.page_export_html_view, name="api-page-export-html"),
    path("audit-logs/", views.AuditLogListView.as_view(), name="api-audit-logs"),
    path("registry/", views.StampRegistryListView.as_view(), name="api-stamp-registry"),
    path("registry/<uuid:entry_id>/crop/", views.registry_crop_image_view, name="api-registry-crop"),
]
