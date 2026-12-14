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

    def test_puts_the_library_dirs_before_the_callers(self, tmp_path):
        python = tmp_path / "python"
        python.write_text('#!/bin/sh\necho "$LD_LIBRARY_PATH"\n')
        python.chmod(0o755)
        path = launchers.write(str(tmp_path / "bin"), "vllm", str(python), ("/base/nvidia/cu13/lib",))

        def run(env):
            return subprocess.run([path], env=env, capture_output=True, text=True, check=True).stdout.strip()

        assert run({"PATH": "/usr/bin"}) == "/base/nvidia/cu13/lib"
        assert run({"PATH": "/usr/bin", "LD_LIBRARY_PATH": "/opt/x"}) == "/base/nvidia/cu13/lib:/opt/x"

    def test_leaves_an_identical_script_alone(self, tmp_path):
        path = launchers.write_script(str(tmp_path / "bin" / "s"), "#!/bin/sh\n")
        os.chmod(tmp_path / "bin", 0o555)
        try:
            assert launchers.write_script(path, "#!/bin/sh\n") == path
        finally:
            os.chmod(tmp_path / "bin", 0o755)

    def test_replaces_a_changed_script(self, tmp_path):
        path = launchers.write_script(str(tmp_path / "s"), "#!/bin/sh\n")
        launchers.write_script(path, "#!/bin/sh\nexit 3\n")
        assert open(path).read() == "#!/bin/sh\nexit 3\n"
        assert os.access(path, os.X_OK)


class TestLayout:
    def test_every_env_dir_with_a_bin_is_on_the_launcher_path(self, tmp_path, monkeypatch):
        monkeypatch.setenv("MSHIP_HOME", str(tmp_path))
        for env in ("vllm", "base"):
            os.makedirs(paths.launcher_dir("cuda", env))
        os.makedirs(os.path.join(paths.venv_dir("cuda"), "bin"))

        assert paths.launcher_dirs("cuda") == [paths.launcher_dir("cuda", "base"), paths.launcher_dir("cuda", "vllm")]
