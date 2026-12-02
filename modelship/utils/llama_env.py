"""The environment llama.cpp's binaries run in. Used by the `llama_server` loader's launch and by preflight's
`llama fit-params`."""

from __future__ import annotations

import os

# llama.cpp reads every `LLAMA_ARG_*` variable as the flag it names, plus these two outside the prefix.
LLAMA_CPP_SETTINGS = ("LLAMA_API_KEY", "MTMD_BACKEND_DEVICE")


def llama_cpp_env() -> dict[str, str]:
    """The process's environment without the variables llama.cpp reads as settings, so a llama.cpp binary runs
    with exactly the flags modelship passes."""
    return {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("LLAMA_ARG_") and name not in LLAMA_CPP_SETTINGS
    }
