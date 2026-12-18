"""Tests marked "live" call Ollama, Qdrant, Redis or Postgres. They are skipped unless RUN_LIVE_TESTS=1."""
import os

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "live: needs running services (set RUN_LIVE_TESTS=1)")


def pytest_collection_modifyitems(items):
    if os.getenv("RUN_LIVE_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="needs running services (RUN_LIVE_TESTS=1)")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)
