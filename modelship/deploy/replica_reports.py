"""What a model's or a pipeline's replica tells the deploy coordinator about itself: that it finished loading, or that
its load failed. The deploy coordinator counts dead replicas with these (`replica_deaths.py`), and a replica that
finished loading frees its node's deploy lease. Used by `ModelDeployment`, `PipelineDeployment` and
`ResponsesDeployment`; a report that fails is logged and the replica carries on."""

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
    refusal (*refused*) is recorded before Serve counts the failed start."""
    try:
        if (coordinator := _coordinator(name, "the load failure")) is not None:
            app, _ = _replica()
            await coordinator.report_load_failure.remote(app, loader, reason, fatal, refused)
    except Exception:
        logger.exception("Failed to report the load failure of '%s' to the deploy coordinator", name)
