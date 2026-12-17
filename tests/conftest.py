"""Pytest configuration for DraftVision (local/vision markers, --require-local, and --ci-linux)."""

from __future__ import annotations

import importlib.abc
import os
import sys

import pytest

from tests._local import set_require_local


class _BlockOcrmacFinder(importlib.abc.MetaPathFinder):
    """Simulate Linux CI where macOS-only `ocrmac` is not installed (T-0256)."""

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname == "ocrmac" or fullname.startswith("ocrmac."):
            raise ModuleNotFoundError("No module named 'ocrmac' (blocked by --ci-linux)")
        return None


def _install_ocrmac_blocker() -> None:
    os.environ["DRAFTVISION_CI_LINUX"] = "1"
    for name in list(sys.modules):
        if name == "ocrmac" or name.startswith("ocrmac."):
            mod = sys.modules.get(name)
            # Keep synthetic fake modules monkeypatched directly into sys.modules by unit tests.
            if mod is not None and getattr(mod, "__file__", None) is not None:
                sys.modules.pop(name, None)
    if not any(isinstance(f, _BlockOcrmacFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _BlockOcrmacFinder())


def pytest_addoption(parser) -> None:
    parser.addoption(
        "--require-local",
        action="store_true",
        default=False,
        help="Fail instead of skipping when any @pytest.mark.local test asset is missing.",
    )
    parser.addoption(
        "--ci-linux",
        action="store_true",
        default=False,
        help="Simulate Linux CI: block real `ocrmac` imports and skip @pytest.mark.vision tests.",
    )


def pytest_configure(config) -> None:
    require = bool(config.getoption("--require-local")) or os.environ.get("DRAFTVISION_REQUIRE_LOCAL") == "1"
    set_require_local(require)
    ci_linux = bool(config.getoption("--ci-linux")) or os.environ.get("DRAFTVISION_CI_LINUX") == "1"
    if ci_linux:
        _install_ocrmac_blocker()


def pytest_runtest_setup(item: pytest.Item) -> None:
    ci_linux = bool(item.config.getoption("--ci-linux")) or os.environ.get("DRAFTVISION_CI_LINUX") == "1"
    if item.get_closest_marker("vision") is not None and (ci_linux or sys.platform != "darwin"):
        pytest.skip("Apple Vision (ocrmac) is unavailable on Linux / --ci-linux")
