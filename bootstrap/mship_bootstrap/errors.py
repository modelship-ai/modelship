"""The errors `mship` exits with."""

from __future__ import annotations


class BootstrapError(Exception):
    """A refusal or failure `mship` exits with; its message is all the user sees, so it says what to do."""


class ProvisionError(BootstrapError):
    """A component `mship bootstrap` provisions beside the environments couldn't be installed."""
