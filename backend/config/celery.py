import os
from celery import Celery
from kombu import Queue

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings.local")

app = Celery("docforensics")
app.config_from_object("django.conf:settings", namespace="CELERY")

app.conf.task_queues = (
    Queue("queue_triage"),
    Queue("queue_cpu"),
    Queue("queue_gpu"),
    Queue("queue_fusion"),
)
app.conf.task_default_queue = "queue_triage"
app.conf.task_routes = {
    "pipeline.tasks.triage_submission_task": {"queue": "queue_triage"},
    "pipeline.tasks.docsplit_submission_task": {"queue": "queue_triage"},
    "pipeline.tasks.run_classical_layer_task": {"queue": "queue_cpu"},
    "pipeline.tasks.run_doc_specific_layer_task": {"queue": "queue_cpu"},
    "pipeline.tasks.run_deep_layer_task": {"queue": "queue_gpu"},
    "pipeline.tasks.fuse_page_results_task": {"queue": "queue_fusion"},
}
app.autodiscover_tasks(["pipeline"])
