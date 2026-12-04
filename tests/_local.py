"""Shared helper for @pytest.mark.local tests that depend on gitignored local assets."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

_REQUIRE_LOCAL: bool = False


def set_require_local(enabled: bool) -> None:
    global _REQUIRE_LOCAL
    _REQUIRE_LOCAL = bool(enabled)


def is_require_local() -> bool:
    if _REQUIRE_LOCAL:
        return True
    return os.environ.get("DRAFTVISION_REQUIRE_LOCAL") == "1"


def require_local_paths(*paths: Path | str, hint: str = "") -> None:
    """Ensure every local asset path exists; skip on fresh clone or fail under --require-local."""
    missing = [Path(p) for p in paths if not Path(p).exists()]
    if not missing:
        return
    names = ", ".join(str(p) for p in missing)
    suffix = f" {hint}" if hint else ""
    if is_require_local():
        pytest.fail(f"Missing required local test asset(s): {names}.{suffix}")
    pytest.skip(
        f"Local test asset(s) not present (marked `local`; pass --require-local to fail): {names}.{suffix}"
    )
