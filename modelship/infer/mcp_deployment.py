"""The MCP app: one Serve deployment per gateway, `<gateway>.mcp`, which runs the gateway's MCP clients. Every gateway
has it; it autoscales from zero by default, so it holds no replica until an MCP call comes. Experimental: the gateway
doesn't call it yet.

Its replicas report to the deploy coordinator as a model's do (`replica_reports.py`), so one that keeps dying while
loading is stopped.
"""

from ray import serve

from modelship.deploy.replica_reports import report_initialised, report_stopping
from modelship.logging import configure_logging, get_logger
from modelship.metrics import stamp_gateway
from modelship.utils.config_schema import McpConfig, parse_mcp_app_name

logger = get_logger("mcp")


@serve.deployment
class McpDeployment:
    async def __init__(self, config: McpConfig):
        configure_logging()
        self.config = config
        stamp_gateway(parse_mcp_app_name(serve.get_replica_context().app_name) or "")
        logger.info("MCP app: ready")
        await report_initialised(config.name)

    async def __del__(self):
        # Serve calls this on every replica it stops, a starting one included.
        if config := getattr(self, "config", None):
            report_stopping(config.name)
