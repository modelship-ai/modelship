import ast
import json
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
ALERTS = ROOT / "docs" / "prometheus-alerts.yml"
DASHBOARD = ROOT / "docs" / "grafana-dashboard.json"
MONITORING = ROOT / "docs" / "monitoring.md"
GATEWAY_PREFIX = "/modelship"


def defined_metrics() -> set[str]:
    tree = ast.parse((ROOT / "modelship" / "metrics.py").read_text())
    return {
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in {"Counter", "Gauge", "Histogram"}
        and node.args
        and isinstance(node.args[0], ast.Constant)
    }


def alert_rules() -> list[dict]:
    groups = yaml.safe_load(ALERTS.read_text())["groups"]
    return [rule for group in groups for rule in group["rules"]]


def proxy_route_label(path: str, method: str = "GET") -> str:
    from ray.serve._private.proxy_router import ProxyRouter
    from ray.serve._private.thirdparty.get_asgi_route_name import extract_route_patterns

    from modelship.openai.app import app

    router = ProxyRouter(lambda *_: None)
    router.route_patterns[GATEWAY_PREFIX] = extract_route_patterns(app)
    scope = {"type": "http", "method": method, "path": GATEWAY_PREFIX + path, "root_path": GATEWAY_PREFIX}
    return router.match_route_pattern(GATEWAY_PREFIX, scope)


def excluded_routes_regex() -> str:
    expr = next(rule["expr"] for rule in alert_rules() if rule["alert"] == "ModelshipHTTP5xxRatio")
    regexes = set(re.findall(r'route!~"([^"]+)"', expr))
    assert len(regexes) == 1
    return regexes.pop()


def test_alerts_and_dashboard_reference_only_defined_metrics():
    text = ALERTS.read_text() + DASHBOARD.read_text()
    names = re.findall(r"ray_(modelship_[a-z0-9_]+)", text)
    referenced = {re.sub(r"_(bucket|sum|count)$", "", name) for name in names}

    assert referenced - defined_metrics() == set()


def test_every_defined_metric_is_documented():
    docs = MONITORING.read_text()

    assert [name for name in sorted(defined_metrics()) if f"ray_{name}" not in docs] == []


def test_alert_rules_have_the_prometheus_shape():
    rules = alert_rules()

    assert rules
    for rule in rules:
        assert rule["alert"]
        assert rule["expr"]
        assert rule["labels"]["severity"] in {"critical", "warning"}
        assert rule["annotations"]["summary"]
    names = [rule["alert"] for rule in rules]
    assert len(names) == len(set(names))


def test_every_alert_is_documented():
    docs = MONITORING.read_text()

    assert [rule["alert"] for rule in alert_rules() if f"`{rule['alert']}`" not in docs] == []


def test_disconnect_and_latency_alerts_leave_background_runs_out():
    exprs = {rule["alert"]: rule["expr"] for rule in alert_rules()}

    for alert in ("ModelshipHighP99Latency", "ModelshipClientDisconnects"):
        assert 'operation!="background_response"' in exprs[alert]


def test_disconnect_panels_leave_background_runs_out():
    panels = [p for p in json.loads(DASHBOARD.read_text())["panels"] if p["title"] == "Client Disconnects"]

    assert len(panels) == 2
    for panel in panels:
        assert all('operation!="background_response"' in target["expr"] for target in panel["targets"])


def test_dashboard_panel_ids_are_unique():
    ids = [panel["id"] for panel in json.loads(DASHBOARD.read_text())["panels"]]

    assert len(ids) == len(set(ids))


@pytest.mark.parametrize("path", ["/health", "/readyz"])
def test_http_5xx_alert_excludes_the_probe_routes_as_ray_labels_them(path):
    label = proxy_route_label(path)

    assert label == GATEWAY_PREFIX + path
    assert re.fullmatch(excluded_routes_regex(), label)


def test_http_5xx_alert_keeps_every_other_gateway_route():
    from fastapi.routing import iter_route_contexts

    from modelship.openai import api  # noqa: F401 - adds the gateway's routes to the app
    from modelship.openai.app import app

    regex = excluded_routes_regex()
    wrong = []
    for route in iter_route_contexts(app.routes):
        if route.path in {"/health", "/readyz"}:
            continue
        for method in getattr(route, "methods", None) or []:
            label = proxy_route_label(re.sub(r"\{[^}]+\}", "x", route.path), method)
            if re.fullmatch(regex, label):
                wrong.append((method, route.path, label))

    assert wrong == []
