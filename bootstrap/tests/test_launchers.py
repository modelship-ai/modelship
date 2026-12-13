import os
import subprocess
import sys

from mship_bootstrap import launchers, paths


class TestWrite:
    def test_starts_the_interpreter_in_the_named_env(self, tmp_path):
        python = tmp_path / "my env" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text('#!/bin/sh\necho "$MSHIP_ENV|$PATH|$1 $2"\n')
        python.chmod(0o755)

        path = launchers.write(str(tmp_path / "launchers"), "vllm", str(python))

        out = subprocess.run(
            [path, "worker.py", "--flag"], env={"PATH": "/usr/bin"}, capture_output=True, text=True, check=True
        ).stdout.strip()
        assert out == f"vllm|{python.parent}:/usr/bin|worker.py --flag"
        assert os.path.basename(path) == "mship-python-vllm"

    def test_the_script_leaves_launchers_for_installed_loaders_only(self, tmp_path):
        (tmp_path / "vllm").mkdir()
        (tmp_path / "vllm" / "__init__.py").write_text("")
        subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(tmp_path / "venv")], check=True)
        python = tmp_path / "venv" / "bin" / "python"
        # left by an earlier sync that had diffusers
        launchers.write(str(python.parent), "diffusers", str(python))

        subprocess.run([str(python), launchers.__file__], env={"PYTHONPATH": str(tmp_path)}, check=True)

        written = sorted(name for name in os.listdir(tmp_path / "venv" / "bin") if name.startswith("mship-"))
        assert written == ["mship-python-base", "mship-python-vllm"]


class TestLayout:
    def test_every_env_dir_with_a_bin_is_on_the_launcher_path(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_HOME", str(tmp_path))
        for env in ("vllm", "base"):
            os.makedirs(paths.launcher_dir("cuda", env))
        os.makedirs(os.path.join(paths.venv_dir("cuda"), "bin"))

        assert paths.launcher_dirs("cuda") == [paths.launcher_dir("cuda", "base"), paths.launcher_dir("cuda", "vllm")]
