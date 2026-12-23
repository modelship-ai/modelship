"""The PID file of the integration suite's session cluster. It says whose cluster a Ray node found on this machine is,
so a run stops one that a dead run left behind and never touches a live run's or anyone else's."""

import contextlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import psutil

# One per user and machine: every checkout and every BOOTSTRAP_DIR starts its cluster on the same ports.
RECORD_PATH = Path(f"/tmp/mship-integration-{os.getuid()}.json")

# A process keeps its start time to within a clock adjustment; another one given its PID later differs by more.
_SAME_START_S = 60


@dataclass(frozen=True)
class ProcessId:
    """A process by PID and start time, since the system hands a dead one's PID out again."""

    pid: int
    started: float

    @classmethod
    def of(cls, pid: int) -> "ProcessId":
        return cls(pid, psutil.Process(pid).create_time())

    def running(self) -> bool:
        try:
            process = psutil.Process(self.pid)
            return (
                process.status() != psutil.STATUS_ZOMBIE and abs(process.create_time() - self.started) < _SAME_START_S
            )
        except psutil.NoSuchProcess:
            return False


@dataclass(frozen=True)
class ClusterRecord:
    """A test run and the head it started, which leads a process session of its own."""

    run: ProcessId
    head: ProcessId

    @classmethod
    def read(cls) -> "ClusterRecord | None":
        try:
            raw = json.loads(RECORD_PATH.read_text())
            return cls(ProcessId(**raw["run"]), ProcessId(**raw["head"]))
        except (OSError, ValueError, KeyError, TypeError):
            return None

    @classmethod
    def write(cls, head_pid: int) -> "ClusterRecord":
        """Records this process's cluster, whose head is *head_pid*."""
        record = cls(ProcessId.of(os.getpid()), ProcessId.of(head_pid))
        RECORD_PATH.write_text(json.dumps(asdict(record)))
        return record

    def stop(self) -> None:
        """Kills what is left of the head's session and deletes its record. Ray's workers lead process groups of their
        own, but stay in the session."""
        # The head's PID isn't handed out again while its session has a process, so only another process that has it
        # now means the session is gone.
        if self.head.running() or not psutil.pid_exists(self.head.pid):
            _kill(_session_processes(self.head.pid))
        # Another run may start, and record its own cluster, as soon as this one's Ray node is gone.
        if ClusterRecord.read() == self:
            RECORD_PATH.unlink()


def stop_leftover_cluster() -> None:
    """Stops the cluster of a run that died without stopping it; a live run's stays."""
    record = ClusterRecord.read()
    if record is not None and not record.run.running():
        record.stop()


def _session_processes(session: int) -> list[psutil.Process]:
    processes = []
    for process in psutil.process_iter():
        with contextlib.suppress(OSError):
            if os.getsid(process.pid) == session:
                processes.append(process)
    return processes


def _kill(processes: list[psutil.Process]) -> None:
    for process in processes:
        with contextlib.suppress(psutil.Error):
            process.kill()
    psutil.wait_procs(processes, timeout=10)
