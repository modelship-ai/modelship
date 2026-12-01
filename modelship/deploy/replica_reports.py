"""What a model's or a pipeline's replica tells the deploy coordinator about itself: that it finished loading, that
its load failed, or that Serve is stopping it. The deploy coordinator judges a dead replica by these
(`replica_deaths.py`), and a replica that finished loading frees its node's deploy lease. Used by `ModelDeployment`
and `PipelineDeployment`; a report that fails is logged and the replica carries on."""

import ray
from ray import serve

from modelship.logging import get_logger

logger = get_logger("replica_reports")


def _coordinator(name: str, what: str):
    from modelship.deploy import deploy_coordinator

    coordinator = deploy_coordinator.find_coordinator()
    if coordinator is None:
        logger.error("No deploy coordinator to report %s of '%s' to", what, name)
    return coordinator


def _replica() -> tuple[str, str]:
    """This replica's app and Serve replica id."""
    context = serve.get_replica_context()
    return context.app_name, context.replica_id.unique_id


async def report_initialised(name: str) -> None:
    """Tells the deploy coordinator this replica finished loading; awaited, so it lands before the replica runs."""
    try:
        if (coordinator := _coordinator(name, "the load")) is not None:
            await coordinator.replica_initialised.remote(*_replica())
    except Exception:
        logger.exception("Failed to report the load of '%s' to the deploy coordinator", name)


async def report_load_failure(name: str, loader: str, reason: str, fatal: bool, refused: bool = False) -> None:
    """Tells the deploy coordinator this replica's load failed; awaited before the constructor raises, so a sizing
    refusal (*refused*) is recorded before Serve lists the replica dead."""
    try:
        if (coordinator := _coordinator(name, "the load failure")) is not None:
            app, replica = _replica()
            await coordinator.report_load_failure.remote(app, loader, reason, fatal, replica, refused)
    except Exception:
        logger.exception("Failed to report the load failure of '%s' to the deploy coordinator", name)


def report_stopping(name: str) -> None:
    """Tells the deploy coordinator Serve is stopping this replica. Called from `__del__`, which Serve calls on every
    replica it stops, so it is sent without waiting for an answer. Python also calls `__del__` on objects outside a
    replica, where Ray isn't initialised; nothing is sent there."""
    if not ray.is_initialized():
        return
    try:
        if (coordinator := _coordinator(name, "the stop")) is not None:
            coordinator.replica_stopping.remote(*_replica())
    except Exception:
        logger.exception("Failed to report the stop of '%s' to the deploy coordinator", name)
