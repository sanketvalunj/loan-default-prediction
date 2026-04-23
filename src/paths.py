"""Resolve project root for data and model paths."""

from __future__ import annotations

import os
from pathlib import Path

_ENV_KEY = "LOAN_DEFAULT_PROJECT_ROOT"


def get_project_root() -> Path:
    """
    Project root is the parent of ``src/``.

    Override with env ``LOAN_DEFAULT_PROJECT_ROOT`` (absolute path) when needed.
    """
    env = os.environ.get(_ENV_KEY)
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parent.parent
