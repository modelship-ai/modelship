import contextlib
import os
import signal
import subprocess
import sys
import time

import psutil
import pytest

from tests import cluster_record
from tests.cluster_record import ClusterRecord, ProcessId, stop_leftover_cluster

# A head with a child that leads its own process group, as a Ray worker does; it prints the child's PID.
_HEAD = """
import subprocess, sys, time
worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], process_group=0)
print(worker.pid, flush=True)
time.sleep(60)
"""


@pytest.fixture(autouse=True)
def record_path(monkeypatch, tmp_path):
    path = tmp_path / "record.json"
    monkeypatch.setattr(cluster_record, "RECORD_PATH", path)
    return path


@pytest.fixture
def cluster():
    """A head's process and its worker's PID."""
    head = subprocess.Popen([sys.executable, "-c", _HEAD], stdout=subprocess.PIPE, text=True, start_new_session=True)
    assert head.stdout is not None
    worker = int(head.stdout.readline())
    yield head, worker
    for pid in (head.pid, worker):
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    head.communicate()


def _gone(pid: int) -> bool:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        with contextlib.suppress(psutil.NoSuchProcess):
            if psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
                time.sleep(0.05)
                continue
        return True
    return False


def _dead_run() -> ProcessId:
    run = subprocess.Popen([sys.executable, "-c", ""])
    run.wait()
    return ProcessId(run.pid, time.time())


def _record(monkeypatch, run: ProcessId, head: ProcessId) -> None:
    monkeypatch.setattr(ProcessId, "of", lambda pid: run if pid == os.getpid() else head)
    ClusterRecord.write(head.pid)


def test_a_dead_runs_cluster_is_stopped_with_its_workers(monkeypatch, cluster, record_path):
    head, worker = cluster
    _record(monkeypatch, _dead_run(), ProcessId.of(head.pid))
    stop_leftover_cluster()
    assert _gone(head.pid) and _gone(worker)
    assert not record_path.exists()


def test_the_workers_of_a_head_that_died_are_stopped(monkeypatch, cluster):
    head, worker = cluster
    _record(monkeypatch, _dead_run(), ProcessId.of(head.pid))
    head.kill()
    head.wait()
    stop_leftover_cluster()
    assert _gone(worker)


def test_a_live_runs_cluster_is_left_alone(cluster, record_path):
    head, worker = cluster
    ClusterRecord.write(head.pid)
    stop_leftover_cluster()
    assert head.poll() is None and psutil.pid_exists(worker)
    assert record_path.exists()


def test_a_process_given_the_heads_pid_is_left_alone(monkeypatch, cluster, record_path):
    head, worker = cluster
    _record(monkeypatch, _dead_run(), ProcessId(head.pid, psutil.Process(head.pid).create_time() - 3600))
    stop_leftover_cluster()
    assert head.poll() is None and psutil.pid_exists(worker)
    assert not record_path.exists()


def test_a_run_that_stops_keeps_the_record_of_the_run_after_it(cluster, record_path):
    head, _ = cluster
    first = ClusterRecord.write(head.pid)
    second = ClusterRecord.write(os.getpid())
    first.stop()
    assert _gone(head.pid)
    assert ClusterRecord.read() == second


@pytest.mark.parametrize("content", [None, "", "{}", '{"run": 1, "head": 2}'])
def test_no_readable_record_stops_nothing(record_path, content):
    if content is not None:
        record_path.write_text(content)
    assert ClusterRecord.read() is None
    stop_leftover_cluster()
