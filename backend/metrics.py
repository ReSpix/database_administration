import os
from pathlib import Path

from fastapi import FastAPI, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    GCCollector,
    PlatformCollector,
    ProcessCollector,
    generate_latest,
    multiprocess,
)


def _read_main_pid() -> int:
    try:
        return int(Path(os.environ["MAIN_PID_FILE"]).read_text(encoding="utf-8"))
    except (OSError, ValueError, KeyError):
        return os.getpid()


registry = CollectorRegistry()
multiprocess.MultiProcessCollector(registry)
ProcessCollector(pid=_read_main_pid, registry=registry)
GCCollector(registry=registry)
PlatformCollector(registry=registry)

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    return Response(
        content=generate_latest(registry),
        headers={"Content-Type": CONTENT_TYPE_LATEST},
    )
