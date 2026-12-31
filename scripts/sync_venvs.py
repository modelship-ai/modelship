"""Creates a source checkout's venvs, one per environment `mship bootstrap` installs for a variant: `.venv` for the
base and `.venv-<loader>` for each loader (beside UV_PROJECT_ENVIRONMENT when it is set). `make sync` and the
Dockerfile's dev target run it."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bootstrap"))

from mship_bootstrap import launchers  # noqa: E402
from mship_bootstrap.variants import VARIANTS, Env  # noqa: E402


def venv_path(env: str) -> str:
    base = os.path.abspath(os.environ.get("UV_PROJECT_ENVIRONMENT") or ROOT / ".venv")
    return base if env == launchers.BASE_ENV else launchers.loader_venv(base, env)


def sync(env: Env, uv_args: list[str]) -> None:
    extras = [arg for extra in ("dev", *env.extras) for arg in ("--extra", extra)]
    print(f"==> {venv_path(env.name)}", flush=True)
    subprocess.run(
        ["uv", "sync", *extras, *uv_args],
        cwd=ROOT,
        env={**os.environ, "UV_PROJECT_ENVIRONMENT": venv_path(env.name)},
        check=True,
    )


def remove_other_loaders(offered: tuple[Env, ...]) -> None:
    """Deletes the venvs an earlier sync made for loaders this variant doesn't offer. A folder of that name that isn't
    a venv is left alone."""
    for loader in sorted(set(launchers.OPTIONAL_LOADERS) - {env.name for env in offered}):
        venv = venv_path(loader)
        if os.path.isfile(os.path.join(venv, "pyvenv.cfg")):
            print(f"==> removing {venv}: this variant has no {loader}", flush=True)
            shutil.rmtree(venv)


def write_launchers() -> None:
    subprocess.run([os.path.join(venv_path(launchers.BASE_ENV), "bin", "python"), launchers.__file__], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=sorted(VARIANTS))
    parser.add_argument("--only", metavar="ENV", help="sync this environment alone: base, vllm or diffusers")
    args, uv_args = parser.parse_known_args()

    envs = VARIANTS[args.variant].envs()
    if args.only:
        wanted = [env for env in envs if env.name == args.only]
        if not wanted:
            parser.error(f"{args.variant} has no {args.only} environment, only {', '.join(env.name for env in envs)}")
        sync(wanted[0], uv_args)
        return
    for env in envs:
        sync(env, uv_args)
    remove_other_loaders(envs)
    write_launchers()


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(e.returncode)
