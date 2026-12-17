#!/usr/bin/env python3
"""Run the exact Linux CI verification suite locally in a shadow checkout without data/ or outputs/ (T-0256).

Copies only the repo source, tests, scripts, profiles, and pyproject.toml into a fresh temporary directory
(so gitignored `data/` and `outputs/` do not exist on disk), sets `DRAFTVISION_CI_LINUX=1` to block real
`ocrmac` imports, and runs:
1. ruff check src tests scripts
2. mypy src/draftvision
3. python scripts/lint_rules.py
4. pytest -q -m "not local and not vision" --ci-linux
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence

_COPY_DIRS = ("src", "tests", "scripts", "profiles")
_COPY_FILES = ("pyproject.toml",)
_IGNORE_NAMES = {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".DS_Store"}


def _ignore_junk(_src: str, names: List[str]) -> List[str]:
    return [n for n in names if n in _IGNORE_NAMES or n.endswith(".pyc")]


def build_shadow_repo(repo_root: Path, dst_root: Path) -> Path:
    """Copy tracked/working code into a clean shadow directory with no `data/` or `outputs/`."""
    for d in _COPY_DIRS:
        src_d = repo_root / d
        if src_d.exists():
            shutil.copytree(src_d, dst_root / d, ignore=_ignore_junk)
    for f in _COPY_FILES:
        src_f = repo_root / f
        if src_f.exists():
            shutil.copy2(src_f, dst_root / f)
    return dst_root


def run_ci_local(
    repo_root: Path,
    *,
    pytest_args: Sequence[str] = (),
    skip_static: bool = False,
) -> int:
    repo_root = repo_root.resolve()
    py = sys.executable
    with tempfile.TemporaryDirectory(prefix="dv_ci_local_") as tmp:
        shadow = build_shadow_repo(repo_root, Path(tmp))
        env = dict(os.environ)
        env["DRAFTVISION_CI_LINUX"] = "1"
        env["PYTHONPATH"] = f"{shadow / 'src'}{os.pathsep}{shadow}"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env.pop("DRAFTVISION_REQUIRE_LOCAL", None)

        steps: List[TupleStep] = []
        if not skip_static:
            steps.extend(
                [
                    ("ruff", [py, "-m", "ruff", "check", "src", "tests", "scripts"]),
                    ("mypy", [py, "-m", "mypy", "src/draftvision"]),
                    ("lint_rules", [py, str(shadow / "scripts" / "lint_rules.py"), str(shadow)]),
                ]
            )
        pt_cmd = [py, "-m", "pytest", "-q", "-m", "not local and not vision", "--ci-linux", *pytest_args]
        steps.append(("pytest", pt_cmd))

        for label, cmd in steps:
            proc = subprocess.run(cmd, cwd=shadow, env=env)
            if proc.returncode != 0:
                print(f"[run_ci_local] FAILED at step '{label}' (exit {proc.returncode})", file=sys.stderr)
                return proc.returncode
    return 0


TupleStep = tuple[str, List[str]]


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(argv) if argv is not None else sys.argv[1:]
    skip_static = False
    repo_root = Path(__file__).resolve().parents[1]
    pytest_args: List[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--skip-static":
            skip_static = True
        elif a == "--repo" and i + 1 < len(args):
            repo_root = Path(args[i + 1]).resolve()
            i += 1
        else:
            pytest_args.append(a)
        i += 1
    return run_ci_local(repo_root, pytest_args=pytest_args, skip_static=skip_static)


if __name__ == "__main__":
    raise SystemExit(main())
