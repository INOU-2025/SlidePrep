"""Ensures the SlidePrep repo root is importable, regardless of CWD.

Stage scripts need ``import src...`` / ``from main import run_pipeline`` to
work no matter where they're invoked from. Call ``ensure_repo_root_on_path()``
before any such import.
"""

from __future__ import annotations

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
# common/ -> reticle_registration_pilot/ -> experiments/ -> repo root
REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", "..", ".."))


def ensure_repo_root_on_path() -> str:
    """Puts the repo root on sys.path so ``import src...`` / ``from main import ...`` work.

    Safe to call at module import time — does not touch CWD (call
    ``chdir_to_repo_root()`` separately, and only after resolving any CLI
    path arguments to absolute paths against the original CWD).
    """
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    return REPO_ROOT


def chdir_to_repo_root() -> str:
    """Makes the repo root the CWD.

    Config files throughout SlidePrep (classifier.model_path,
    general.input_path/output_path, etc.) use paths relative to repo root —
    that's how main.py/AppConfigManager are always invoked in production, and
    stage scripts here follow the same convention. Call this only *after*
    parsing CLI arguments and converting any path arguments to absolute
    paths — otherwise relative CLI paths would resolve against the wrong
    directory.
    """
    os.chdir(REPO_ROOT)
    return REPO_ROOT
