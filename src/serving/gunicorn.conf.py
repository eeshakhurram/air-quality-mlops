"""Gunicorn = production WSGI server for Flask (the Flask dev server is not for production).
ONE worker process with threads: Prometheus metrics live in one process, so they are exact.
Scale out with more containers/replicas (Kubernetes, ECS) instead of more workers."""
import os

bind = f"0.0.0.0:{os.getenv('PORT', '8000')}"
workers = 1
threads = int(os.getenv("GUNICORN_THREADS", "4"))
timeout = 60
graceful_timeout = 20
accesslog = None            # the app writes its own safe JSON request log
errorlog = "-"
loglevel = os.getenv("GUNICORN_LOG_LEVEL", "info")
