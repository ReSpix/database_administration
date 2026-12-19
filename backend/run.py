import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from prometheus_client import multiprocess


def _clear_multiprocess_dir() -> Path:
    directory = Path(os.environ["PROMETHEUS_MULTIPROC_DIR"])
    if (
        directory.name != "prometheus_multiproc"
        or directory.parent != Path(tempfile.gettempdir())
    ):
        raise ValueError(
            "PROMETHEUS_MULTIPROC_DIR must be a prometheus_multiproc "
            "directory under the system temporary directory"
        )
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    return directory


def _terminate(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        process.terminate()


def _wait_for_exit(process: subprocess.Popen[bytes]) -> None:
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def run() -> int:
    _clear_multiprocess_dir()
    main_pid_file = Path(os.environ["MAIN_PID_FILE"])
    stop_requested = threading.Event()

    def request_stop(_: int, __: object) -> None:
        stop_requested.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    main_process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ]
    )
    main_pid_file.write_text(str(main_process.pid), encoding="utf-8")

    metrics_process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.metrics:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8001",
        ]
    )

    try:
        while not stop_requested.is_set():
            if main_process.poll() is not None or metrics_process.poll() is not None:
                break
            time.sleep(0.2)

        if stop_requested.is_set():
            return 0
        if main_process.poll() is not None:
            return main_process.returncode or 1
        return metrics_process.returncode or 1
    finally:
        _terminate(main_process)
        _terminate(metrics_process)
        _wait_for_exit(main_process)
        _wait_for_exit(metrics_process)
        multiprocess.mark_process_dead(main_process.pid)


if __name__ == "__main__":
    raise SystemExit(run())
