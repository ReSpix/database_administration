import os
import tempfile
from pathlib import Path


prometheus_dir = Path(
    os.environ.setdefault(
        "PROMETHEUS_MULTIPROC_DIR",
        str(Path(tempfile.gettempdir()) / "prometheus_multiproc"),
    )
)
prometheus_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MAIN_PID_FILE", str(prometheus_dir / "main.pid"))
