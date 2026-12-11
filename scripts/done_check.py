#!/usr/bin/env python3
"""Automated verification wrapper for DraftVision Done notes (T-0137).

Runs Ruff, Mypy, project lint rules, non-local pytest, and any optional extra check
commands, printing real machine-generated proof lines so agents never hand-type results.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple


def _run_step(name: str, cmd: Sequence[str], cwd: Path) -> Tuple[bool, str]:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, check=False)
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    tail_lines = [ln for ln in combined.splitlines() if ln.strip()][-3:]
    summary = " | ".join(tail_lines) if tail_lines else f"exit={proc.returncode}"
    return (proc.returncode == 0, f"{name}: {'PASS' if proc.returncode == 0 else 'FAIL'} ({summary})")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run DraftVision verification checks and print proof summary.")
    parser.add_argument(
        "--with-local",
        action="store_true",
        help="Run full pytest --require-local instead of -m 'not local'",
    )
    parser.add_argument(
        "--extra-cmd",
        action="append",
        default=[],
        help="Additional shell command to run and include in proof output (repeatable)",
    )
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]
    py_prefix = ["uv", "run"]

    steps: List[Tuple[str, List[str]]] = [
        ("ruff", [*py_prefix, "ruff", "check", "src", "tests", "scripts"]),
        ("mypy", [*py_prefix, "mypy", "src/draftvision"]),
        ("lint_rules", [*py_prefix, "python", "scripts/lint_rules.py"]),
        (
            "pytest",
            [*py_prefix, "pytest", "-q", "--require-local"]
            if args.with_local
            else [*py_prefix, "pytest", "-q", "-m", "not local"],
        ),
    ]
    for idx, extra in enumerate(args.extra_cmd, start=1):
        steps.append((f"extra_{idx}", shlex.split(extra)))

    head_sha = (
        subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        or "unknown"
    )

    all_ok = True
    lines: List[str] = [f"done_check HEAD={head_sha}"]
    for name, cmd in steps:
        ok, line = _run_step(name, cmd, repo_root)
        lines.append(line)
        if not ok:
            all_ok = False

    print("\n".join(lines))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
