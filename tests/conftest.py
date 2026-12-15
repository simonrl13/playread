"""Shared pytest setup.

CV test modules skip themselves when OpenCV / supervision are not installed (the core CI job
installs no `cv` extra). The `cv-cpu` CI job sets PLAYREAD_REQUIRE_CV=1, so a broken install
fails the run instead of quietly skipping every CV test.
"""

import importlib.util
import os

import pytest


def pytest_configure(config):
    if os.environ.get("PLAYREAD_REQUIRE_CV") == "1":
        missing = [m for m in ("cv2", "supervision") if importlib.util.find_spec(m) is None]
        if missing:
            raise pytest.UsageError(f"PLAYREAD_REQUIRE_CV=1 but not installed: {missing}")
