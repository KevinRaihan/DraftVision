"""T-0273: reading the code version never writes to the repository."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from draftvision.schema import get_code_provenance


def _git(repo: Path, *args: str) -> None:
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)


def test_reading_the_version_leaves_the_index_alone(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    tracked = tmp_path / "a.txt"
    tracked.write_text("one")
    _git(tmp_path, "add", "a.txt")
    _git(tmp_path, "commit", "-q", "-m", "first")
    os.utime(tracked, (1_000_000_000, 1_000_000_000))  # same content, new time: a plain `git status` refreshes the index
    before = (tmp_path / ".git" / "index").read_bytes()

    commit, dirty = get_code_provenance(tmp_path)

    assert commit and dirty == 0
    assert (tmp_path / ".git" / "index").read_bytes() == before
