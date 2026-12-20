"""A configured server's bearer: fetched once by secret name, fetched again when the server refuses it, and the
request repeated once only when the value changed (`Credentials`, `LocalExecutor`)."""

from unittest import mock

import pytest

from modelship.openai.mcp.credentials import Credentials
from modelship.openai.mcp.executor import LocalExecutor
from modelship.openai.mcp.outcomes import CallOutcome, ListOutcome
from modelship.openai.mcp.servers import ClientTarget, Configured, McpServer

pytestmark = pytest.mark.asyncio

SERVER = McpServer("home", ClientTarget("http://ha.lan/mcp"), configured=Configured("fp", secret="ha_token"))


class _File:
    """The deploy coordinator's answers, in order; an exception is raised."""

    def __init__(self, *answers):
        self.answers, self.asked = list(answers), 0

    async def __call__(self, name: str):
        assert name == "ha_token"
        self.asked += 1
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer


def _bearer(target: ClientTarget) -> str | None:
    return target.headers.get("Authorization")


class TestCredentials:
    async def test_a_value_is_fetched_once(self):
        fetch = _File("one")
        credentials = Credentials(fetch)
        assert await credentials.get("ha_token") == "one"
        assert await credentials.get("ha_token") == "one"
        assert fetch.asked == 1

    async def test_a_failed_refresh_keeps_the_value_held(self):
        credentials = Credentials(_File("one", RuntimeError("no deploy coordinator")))
        assert await credentials.get("ha_token") == "one"
        assert await credentials.refresh("ha_token") == "one"


class TestRefetchOnRefusal:
    async def test_a_refused_listing_is_repeated_with_the_rotated_value(self):
        seen = []

        async def list_tools(label, target):
            seen.append(_bearer(target))
            return ListOutcome(error="refused", unauthorized=True) if len(seen) == 1 else ListOutcome()

        executor = LocalExecutor(Credentials(_File("old", "new")))
        with mock.patch("modelship.openai.mcp.client.list_tools", list_tools):
            outcome = await executor.list_tools(SERVER)
        assert outcome.error is None
        assert seen == ["Bearer old", "Bearer new"]

    async def test_a_refusal_with_an_unchanged_value_stands(self):
        seen = []

        async def call_tool(label, target, name, arguments, handshake=None):
            seen.append(_bearer(target))
            return CallOutcome(error="tool 'x' on server 'home' refused: HTTP 401.", unauthorized=True)

        executor = LocalExecutor(Credentials(_File("same")))
        with mock.patch("modelship.openai.mcp.client.call_tool", call_tool):
            outcome = await executor.call_tool(SERVER, "x", "{}")
        assert outcome.unauthorized
        assert seen == ["Bearer same"]

    async def test_a_client_server_never_asks_for_a_secret(self):
        fetch = _File("unused")
        client_server = McpServer("mine", ClientTarget("https://mine/mcp", {"Authorization": "Bearer client"}))
        seen = []

        async def list_tools(label, target):
            seen.append(_bearer(target))
            return ListOutcome(error="refused", unauthorized=True)

        with mock.patch("modelship.openai.mcp.client.list_tools", list_tools):
            await LocalExecutor(Credentials(fetch)).list_tools(client_server)
        assert (seen, fetch.asked) == (["Bearer client"], 0)

    async def test_a_server_without_authorization_sends_none(self):
        server = McpServer("docs", ClientTarget("http://docs/mcp"), configured=Configured("fp"))
        seen = []

        async def list_tools(label, target):
            seen.append(_bearer(target))
            return ListOutcome()

        with mock.patch("modelship.openai.mcp.client.list_tools", list_tools):
            await LocalExecutor(Credentials(_File("unused"))).list_tools(server)
        assert seen == [None]
