"""Logging setup.

One consistent format everywhere: a timestamp, the module that logged it, and
-- most usefully -- a short trace ID shared by every log line belonging to the
same request, so `grep <trace_id>` on the server log reconstructs one query's
entire journey from question to response.
"""

from __future__ import annotations

import logging
import os
import sys

LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()

_FORMAT = "%(asctime)s %(levelname)-7s %(name)-28s %(message)s"
_DATEFMT = "%H:%M:%S"


def configure_logging() -> None:
    root = logging.getLogger()
    if root.handlers:
        return  # already configured (e.g. uvicorn --reload re-imports)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_FORMAT, datefmt=_DATEFMT))
    root.addHandler(handler)
    root.setLevel(LOG_LEVEL)
    # Quiet the noisiest third-party loggers unless LOG_LEVEL is DEBUG.
    if LOG_LEVEL != "DEBUG":
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
        logging.getLogger("urllib3").setLevel(logging.WARNING)


def new_trace_id() -> str:
    import uuid

    return uuid.uuid4().hex[:8]
