"""T-0256: guard tests ensuring local Linux CI simulation catches ocrmac and local-data leaks."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_CI_LOCAL = REPO_ROOT / "scripts" / "run_ci_local.py"


def _write_mini_repo(root: Path, test_code: str) -> None:
    """Create a minimal repo layout mirroring DraftVision for isolated CI-guard subprocess tests."""
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "__init__.py").write_text("", encoding="utf-8")
    (root / "tests" / "_local.py").write_text(
        (REPO_ROOT / "tests" / "_local.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (root / "tests" / "conftest.py").write_text(
        (REPO_ROOT / "tests" / "conftest.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (root / "pyproject.toml").write_text(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (root / "tests" / "test_probe.py").write_text(test_code, encoding="utf-8")


def test_t0256_unmarked_ocrmac_import_fails_under_ci_linux(tmp_path: Path) -> None:
    """An unmarked test that imports `ocrmac` (or calls real AppleVisionEngine) must fail under --ci-linux."""
    _write_mini_repo(
        tmp_path,
        "import numpy as np\n"
        "from draftvision.ocr.engines import AppleVisionEngine\n\n"
        "def test_direct_ocrmac_import():\n"
        "    import ocrmac  # noqa: F401\n"
        "    assert ocrmac is not None\n\n"
        "def test_real_apple_vision_call():\n"
        "    eng = AppleVisionEngine()\n"
        "    eng.read_boxes(np.zeros((20, 40, 3), dtype=np.uint8))\n",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}{os.pathsep}{tmp_path}"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-m", "not local and not vision", "--ci-linux"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "ModuleNotFoundError" in proc.stdout
    assert "2 failed" in proc.stdout


def test_t0256_vision_marked_test_is_excluded_or_skipped_on_ci_linux(tmp_path: Path) -> None:
    """A test marked @pytest.mark.vision is excluded by CI's marker expression and skipped under --ci-linux."""
    _write_mini_repo(
        tmp_path,
        "import pytest\n\n"
        "@pytest.mark.vision\n"
        "def test_needs_vision():\n"
        "    import ocrmac  # noqa: F401\n\n"
        "def test_pure_unit():\n"
        "    assert 1 + 1 == 2\n",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT / 'src'}{os.pathsep}{tmp_path}"
    proc_expr = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-m", "not local and not vision", "--ci-linux"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_expr.returncode == 0
    assert "1 passed" in proc_expr.stdout and "1 deselected" in proc_expr.stdout

    proc_skip = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--ci-linux"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc_skip.returncode == 0
    assert "1 passed" in proc_skip.stdout and "1 skipped" in proc_skip.stdout


def test_t0256_run_ci_local_strips_data_and_outputs_dirs(tmp_path: Path) -> None:
    """scripts/run_ci_local.py runs in a shadow repo without data/ or outputs/ so local-data leaks fail."""
    _write_mini_repo(
        tmp_path,
        "from pathlib import Path\n\n"
        "def test_assumes_local_data():\n"
        "    root = Path(__file__).resolve().parents[1]\n"
        "    assert (root / 'data' / 'catalog' / 'catalog.json').exists()\n",
    )
    # Plant local data/ and outputs/ in the source repo; run_ci_local must NOT copy them into the shadow checkout.
    (tmp_path / "data" / "catalog").mkdir(parents=True)
    (tmp_path / "data" / "catalog" / "catalog.json").write_text("{}", encoding="utf-8")
    (tmp_path / "outputs").mkdir()
    (tmp_path / "outputs" / "sample.mp4").write_bytes(b"fake")
    (tmp_path / "src").mkdir()

    proc_fail = subprocess.run(
        [sys.executable, str(RUN_CI_LOCAL), "--repo", str(tmp_path), "--skip-static"],
        capture_output=True,
        text=True,
    )
    assert proc_fail.returncode == 1
    assert "1 failed" in proc_fail.stdout

    # Once the unmarked test no longer assumes data/ or outputs/, the shadow CI run passes.
    (tmp_path / "tests" / "test_probe.py").write_text(
        "from pathlib import Path\n\n"
        "def test_no_local_data_needed():\n"
        "    root = Path(__file__).resolve().parents[1]\n"
        "    assert not (root / 'data').exists()\n"
        "    assert not (root / 'outputs').exists()\n",
        encoding="utf-8",
    )
    proc_ok = subprocess.run(
        [sys.executable, str(RUN_CI_LOCAL), "--repo", str(tmp_path), "--skip-static"],
        capture_output=True,
        text=True,
    )
    assert proc_ok.returncode == 0
    assert "1 passed" in proc_ok.stdout
