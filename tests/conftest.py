"""Pytest configuration for DraftVision (local asset marker & --require-local gate)."""

from __future__ import annotations

import os

from tests._local import set_require_local


def pytest_addoption(parser) -> None:
    parser.addoption(
        "--require-local",
        action="store_true",
        default=False,
        help="Fail instead of skipping when any @pytest.mark.local test asset is missing.",
    )


def pytest_configure(config) -> None:
    require = bool(config.getoption("--require-local")) or os.environ.get("DRAFTVISION_REQUIRE_LOCAL") == "1"
    set_require_local(require)
