"""The bootstrapper's pinned espeak-ng build must not drift from what espeak-ng-build.yml builds."""

import re
from pathlib import Path

import yaml

from mship_bootstrap import espeak_ng

_REPO_ROOT = Path(__file__).resolve().parents[2]
_BUILD_WORKFLOW = _REPO_ROOT / ".github" / "workflows" / "espeak-ng-build.yml"


def _build_workflow() -> dict:
    return yaml.safe_load(_BUILD_WORKFLOW.read_text())


def _pin_steps() -> str:
    return " ".join(step.get("run", "") for step in _build_workflow()["jobs"]["pin"]["steps"])


def test_commit_is_a_full_sha():
    assert re.fullmatch(r"[0-9a-f]{40}", espeak_ng._ESPEAK_NG_COMMIT)


def test_release_is_a_build_of_the_pinned_commit():
    assert re.fullmatch(rf"espeakng-{espeak_ng._ESPEAK_NG_COMMIT[:10]}(-r\d+)?", espeak_ng._ESPEAK_NG_RELEASE)


def test_urls_point_at_the_pinned_release():
    for build in espeak_ng._BUILDS.values():
        url = espeak_ng._url(build)
        assert url.startswith(f"https://github.com/{espeak_ng._ENGINE_BUILDS_REPO}/releases/download/")
        assert (
            f"/{espeak_ng._ESPEAK_NG_RELEASE}/espeak-ng-{espeak_ng._ESPEAK_NG_COMMIT[:10]}-{build.name}.tar.gz" in url
        )


def test_builds_are_what_the_workflow_packages():
    built = {m["name"] for m in _build_workflow()["jobs"]["build"]["strategy"]["matrix"]["include"]}
    assert {b.name for b in espeak_ng._BUILDS.values()} == built


def test_every_build_has_the_hash_constant_the_pin_job_derives():
    """The pin job names each constant `_SHA256_` + the build name upper-cased, `-` → `_`."""
    source = Path(espeak_ng.__file__).read_text()
    for build in espeak_ng._BUILDS.values():
        name = "_SHA256_" + build.name.upper().replace("-", "_")
        match = re.search(rf'^{name} = "([0-9a-f]{{64}})"$', source, re.MULTILINE)
        assert match, name
        assert match.group(1) == build.sha256


def test_no_hash_is_a_placeholder():
    for build in espeak_ng._BUILDS.values():
        assert build.sha256 != "0" * 64, build.name


def test_pin_job_rewrites_the_pinned_file():
    assert "publish" in _build_workflow()["jobs"]["pin"]["needs"]
    steps = _pin_steps()
    assert "PIN=bootstrap/mship_bootstrap/espeak_ng.py" in steps
    assert "s|^_ESPEAK_NG_COMMIT = .*|" in steps
    assert "s|^_ESPEAK_NG_RELEASE = .*|" in steps
    assert "s|^${VAR} = .*|" in steps


def test_pin_job_branches_from_the_tip_of_the_runs_branch():
    steps = _build_workflow()["jobs"]["pin"]["steps"]
    checkout = next(s for s in steps if s.get("name") == "Checkout modelship")
    assert checkout["with"]["ref"] == "${{ github.ref_name }}"
    pr = next(s for s in steps if s.get("name") == "Open pin-bump PR")
    assert '--base "${{ github.ref_name }}"' in pr["run"]


def test_publishes_to_the_repo_the_bootstrapper_fetches_from():
    assert _build_workflow()["env"]["ENGINE_BUILDS_REPO"] == espeak_ng._ENGINE_BUILDS_REPO


def test_makefile_triggers_the_build_workflow():
    makefile = (_REPO_ROOT / "Makefile").read_text()
    assert f'gh workflow run {_BUILD_WORKFLOW.name} --ref "$$BRANCH"' in makefile
