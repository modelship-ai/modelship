"""What a replica tells the deploy coordinator about itself (`replica_reports.py`), and when the model's and the
pipeline's replicas tell it."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from modelship.deploy import replica_reports
from modelship.infer.pipeline_deployment import PipelineDeployment
from modelship.utils.config_schema import AssistantPipelineConfig


@pytest.fixture
def coordinator(monkeypatch):
    coordinator = MagicMock()
    coordinator.replica_initialised.remote = AsyncMock()
    coordinator.report_load_failure.remote = AsyncMock()
    context = SimpleNamespace(app_name="g.a-1", replica_id=SimpleNamespace(unique_id="r1"))
    monkeypatch.setattr(replica_reports.serve, "get_replica_context", lambda: context)
    with patch("modelship.deploy.deploy_coordinator.find_coordinator", return_value=coordinator):
        yield coordinator


@pytest.mark.asyncio
class TestReports:
    async def test_a_finished_load_names_the_replica(self, coordinator):
        await replica_reports.report_initialised("a")
        coordinator.replica_initialised.remote.assert_awaited_once_with("g.a-1", "r1")

    async def test_a_load_failure_names_the_replica_and_whether_it_was_refused(self, coordinator):
        await replica_reports.report_load_failure("a", "llama_server", "too big", fatal=True, refused=True)
        coordinator.report_load_failure.remote.assert_awaited_once_with(
            "g.a-1", "llama_server", "too big", True, "r1", True
        )

    async def test_a_failed_report_is_logged_not_raised(self, coordinator, caplog):
        coordinator.replica_initialised.remote.side_effect = RuntimeError("coordinator restarting")
        await replica_reports.report_initialised("a")
        assert "Failed to report the load of 'a' to the deploy coordinator" in caplog.messages


class TestStoppingReport:
    def test_sent_without_waiting(self, coordinator, monkeypatch):
        monkeypatch.setattr(replica_reports.ray, "is_initialized", lambda: True)
        replica_reports.report_stopping("a")
        coordinator.replica_stopping.remote.assert_called_once_with("g.a-1", "r1")

    def test_nothing_is_sent_outside_ray(self, coordinator, monkeypatch):
        monkeypatch.setattr(replica_reports.ray, "is_initialized", lambda: False)
        replica_reports.report_stopping("a")
        coordinator.replica_stopping.remote.assert_not_called()


# Bypass the @serve.deployment wrapper; its cloudpickled __init__ carries its own globals.
_Pipeline = PipelineDeployment.func_or_class
_CHAT = AssistantPipelineConfig(name="chat", type="assistant", assistant_config={"llm": "qwen"})


def _pipeline_globals(pipeline, reports: list, **overrides):
    async def initialised(name):
        reports.append(("initialised", name))

    async def failed(name, loader, reason, fatal, refused=False):
        reports.append(("failed", name, loader, reason, fatal))

    context = SimpleNamespace(app_name="g.chat-p" + "0" * 10, replica_id=SimpleNamespace(unique_id="r1"))
    serve = SimpleNamespace(get_replica_context=lambda: context)
    return patch.dict(
        _Pipeline.__init__.__globals__,
        {
            "configure_logging": MagicMock(),
            "stamp_gateway": MagicMock(),
            "serve": serve,
            "ModelRoutes": MagicMock(),
            "load_pipeline": lambda config, routes: pipeline,
            "report_initialised": initialised,
            "report_load_failure": failed,
            **overrides,
        },
    )


@pytest.mark.asyncio
class TestPipelineReplica:
    async def test_reports_once_its_pipeline_started(self):
        reports: list = []
        pipeline = MagicMock(start=AsyncMock())
        with _pipeline_globals(pipeline, reports):
            await _Pipeline.__init__(_Pipeline.__new__(_Pipeline), _CHAT)
        assert reports == [("initialised", "chat")]

    async def test_a_pipeline_that_fails_to_start_reports_it_and_raises(self):
        reports: list = []
        pipeline = MagicMock(start=AsyncMock(side_effect=ValueError("no llm")))
        with _pipeline_globals(pipeline, reports), pytest.raises(ValueError, match="no llm"):
            await _Pipeline.__init__(_Pipeline.__new__(_Pipeline), _CHAT)
        assert reports == [("failed", "chat", "pipeline", "ValueError: no llm", False)]
