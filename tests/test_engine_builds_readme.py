"""The engine-builds README row each build workflow writes after it publishes a release."""

import importlib.util
from pathlib import Path

import pytest
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = _REPO_ROOT / ".github" / "scripts" / "engine_builds_readme.py"
_spec = importlib.util.spec_from_file_location("engine_builds_readme", _SCRIPT)
assert _spec and _spec.loader
readme = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(readme)

_TABLE = """# engine-builds

| Build | Upstream | Latest release | Built by |
|---|---|---|---|
| `sd-server` | old | old | old | <!-- row:sdcpp -->
| `libespeak-ng` | old | old | old | <!-- row:espeakng -->

Notes.
"""


class TestSetRow:
    def test_replaces_the_keys_row_only(self):
        out = readme.set_row(_TABLE, "sdcpp", "| `sd-server` | new | new | new |")
        assert "| `sd-server` | new | new | new | <!-- row:sdcpp -->" in out
        assert "| `libespeak-ng` | old | old | old | <!-- row:espeakng -->" in out
        assert "| `sd-server` | old" not in out

    def test_a_new_key_goes_after_the_last_row(self):
        out = readme.set_row(_TABLE, "llamacpp", "| `llama-server` | a | b | c |").splitlines()
        espeak = next(i for i, line in enumerate(out) if line.endswith("<!-- row:espeakng -->"))
        assert out[espeak + 1] == "| `llama-server` | a | b | c | <!-- row:llamacpp -->"
        assert out[espeak + 2] == ""

    def test_setting_the_same_row_twice_changes_nothing(self):
        once = readme.set_row(_TABLE, "sdcpp", "| x |")
        assert readme.set_row(once, "sdcpp", "| x |") == once

    def test_a_readme_without_rows_is_refused(self):
        with pytest.raises(ValueError, match="no build rows"):
            readme.set_row("# engine-builds\n", "sdcpp", "| x |")


@pytest.mark.parametrize(
    ("workflow", "key"),
    [
        ("sd-cpp-build.yml", "sdcpp"),
        ("espeak-ng-build.yml", "espeakng"),
        ("llama-cpp-build.yml", "llamacpp"),
    ],
)
class TestBuildWorkflows:
    def _jobs(self, workflow: str) -> dict:
        return yaml.safe_load((_REPO_ROOT / ".github" / "workflows" / workflow).read_text())["jobs"]

    def test_publishes_to_engine_builds(self, workflow, key):
        doc = yaml.safe_load((_REPO_ROOT / ".github" / "workflows" / workflow).read_text())
        assert doc["env"]["ENGINE_BUILDS_REPO"] == "modelship-ai/engine-builds"

    def test_a_readme_job_writes_its_row_after_the_release(self, workflow, key):
        job = self._jobs(workflow)["readme"]
        assert "publish" in job["needs"]
        step = next(s for s in job["steps"] if "publish-engine-builds-row.sh" in s.get("run", ""))
        assert step["run"].startswith(f".github/scripts/publish-engine-builds-row.sh {key} ")
        assert step["env"]["GH_TOKEN"] == "${{ secrets.ENGINE_BUILDS_TOKEN }}"
        assert step["run"].endswith(f" {workflow}")

    def test_the_pin_job_never_waits_for_the_readme(self, workflow, key):
        assert "readme" not in self._jobs(workflow)["pin"]["needs"]
