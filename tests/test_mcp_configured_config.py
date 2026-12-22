"""The configured MCP servers' config (`McpServerConfig`, `mcp_servers`, `McpAppConfig`)."""

import pytest
from pydantic import ValidationError

from modelship.utils.config_schema import McpConfig, McpServerConfig, ModelshipConfig, ModelshipModelConfig

HOME = {"name": "home", "url": "http://ha.lan:8123/api/mcp"}


def _model(**overrides) -> dict:
    return {"name": "a", "model": "org/a", "usecase": "generate", "loader": "llama_server", **overrides}


class TestMcpServerConfig:
    def test_a_plain_http_server_with_a_secret_reference(self):
        server = McpServerConfig.model_validate({**HOME, "authorization": {"secret": "ha_token"}})
        assert server.authorization is not None and server.authorization.secret == "ha_token"

    def test_a_plain_string_authorization_is_refused(self):
        with pytest.raises(ValidationError, match="authorization"):
            McpServerConfig.model_validate({**HOME, "authorization": "eyJhbGciOi"})

    @pytest.mark.parametrize("name", ["has space", "dot.ted", "", "slash/"])
    def test_a_name_outside_the_label_alphabet_is_refused(self, name):
        with pytest.raises(ValidationError, match="letters, digits"):
            McpServerConfig.model_validate({**HOME, "name": name})

    @pytest.mark.parametrize(
        ("url", "match"),
        [
            ("ftp://ha.lan/mcp", "http or https"),
            ("http:///mcp", "http or https"),
            ("http://user:pw@ha.lan/mcp", "user or password"),
            ("http://169.254.169.254/mcp", "metadata"),
            ("http://[::ffff:169.254.169.254]/mcp", "metadata"),
            ("http://metadata.google.internal./mcp", "metadata"),
            ("http://metadata.google.internal/mcp", "metadata"),
        ],
    )
    def test_a_url_it_must_not_reach_is_refused(self, url, match):
        with pytest.raises(ValidationError, match=match):
            McpServerConfig.model_validate({**HOME, "url": url})

    @pytest.mark.parametrize(
        ("extra", "where"),
        [
            ({"allowed_tools": ["x"]}, "allowed_tools"),
            ({"allowed_tools": {"tool_names": ["x"]}}, "allowed_tools"),
            ({"require_approval": {"never": {"tool_names": ["x"]}}}, "require_approval.never"),
            ({"require_approval": {"always": {"tool_names": ["x"]}}}, "require_approval.always"),
        ],
    )
    def test_a_declined_tool_named_anywhere_else_is_refused(self, extra, where):
        with pytest.raises(ValidationError, match=f"declined tool 'x' is also in {where}"):
            McpServerConfig.model_validate({**HOME, "declined_tools": ["x"], **extra})

    def test_the_fingerprint_follows_what_the_listing_depends_on(self):
        base = McpServerConfig.model_validate(HOME)
        assert base.fingerprint() == McpServerConfig.model_validate({**HOME, "require_approval": "never"}).fingerprint()
        for change in ({"url": "http://other/mcp"}, {"declined_tools": ["x"]}, {"authorization": {"secret": "t"}}):
            assert base.fingerprint() != McpServerConfig.model_validate({**HOME, **change}).fingerprint()

    def test_a_description_is_outside_the_fingerprint_and_reaches_the_app(self):
        base = McpServerConfig.model_validate(HOME)
        described = McpServerConfig.model_validate({**HOME, "description": "Use for the home."})
        assert base.fingerprint() == described.fingerprint()
        user_config = McpConfig(servers=[described]).user_config()
        assert user_config["servers"][0]["description"] == "Use for the home."

    def test_two_servers_of_one_name_are_refused(self):
        with pytest.raises(ValidationError, match="'home' is used twice"):
            McpConfig.model_validate({"servers": [HOME, HOME]})


class TestModelSelection:
    def test_only_a_generate_model_selects_servers(self):
        with pytest.raises(ValidationError, match="needs usecase 'generate'"):
            ModelshipModelConfig.model_validate(_model(usecase="embed", mcp_servers=["home"]))

    def test_a_server_selected_twice_is_refused(self):
        with pytest.raises(ValidationError, match="'home' is listed twice"):
            ModelshipModelConfig.model_validate(_model(mcp_servers=["home", "home"]))

    def test_the_selection_is_outside_the_models_fingerprint(self):
        plain = ModelshipModelConfig.model_validate(_model())
        selecting = ModelshipModelConfig.model_validate(_model(mcp_servers=["home"]))
        assert plain.deployment_name("gw") == selecting.deployment_name("gw")

    def test_the_responses_app_carries_each_models_selection_and_the_servers_without_a_value(self):
        config = ModelshipConfig.model_validate(
            {
                "models": [_model(mcp_servers=["home"]), _model(name="b")],
                "mcp": {"servers": [{**HOME, "authorization": {"secret": "ha_token"}}]},
            }
        )
        user_config = config.mcp_app().user_config()
        assert user_config["selections"] == {"a": ["home"]}
        assert user_config["servers"] == [{**HOME, "authorization": {"secret": "ha_token"}, "declined_tools": []}]

    def test_unknown_selections_are_listed_not_refused(self):
        config = ModelshipConfig.model_validate({"models": [_model(mcp_servers=["home"])]})
        assert config.unknown_mcp_servers() == [("a", "home")]
