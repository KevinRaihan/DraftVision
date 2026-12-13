"""Tests proving each DraftVision project lint rule catches a bad example and passes a clean one (T-0137)."""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LINT_SCRIPT = REPO_ROOT / "scripts" / "lint_rules.py"


def _load_lint_module():
    spec = importlib.util.spec_from_file_location("dv_lint_rules", LINT_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dv_lint_rules"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_rule1_no_measured_numeric_default(tmp_path: Path) -> None:
    lr = _load_lint_module()
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / "mod.py").write_text(
        "def record_stat(kills: int = 0, confidence: float = 0.9) -> int:\n"
        "    return kills\n"
        "def record_kw(*, kills: int = 0, confidence: float = 0.8) -> int:\n"
        "    return kills\n",
        encoding="utf-8",
    )
    bad_hits = lr.check_no_measured_numeric_default(bad_dir)
    assert len(bad_hits) == 4
    assert all(v.rule == "no_measured_numeric_default" for v in bad_hits)

    good_dir = tmp_path / "good"
    good_dir.mkdir()
    (good_dir / "mod.py").write_text(
        "from typing import Optional\n"
        "def record_stat(kills: Optional[int] = None, confidence: Optional[float] = None, min_score: float = 0.7, *, deaths: Optional[int] = None) -> None:\n"
        "    return None\n",
        encoding="utf-8",
    )
    assert lr.check_no_measured_numeric_default(good_dir) == []


def test_rule2_no_confidence_floor(tmp_path: Path) -> None:
    lr = _load_lint_module()
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / "mod.py").write_text(
        "def score(ocr_conf: float) -> float:\n"
        "    a = max(0.5, ocr_conf)\n"
        "    b = ocr_conf or 0.75\n"
        "    emit(confidence=0.85)\n"
        "    return a + b\n",
        encoding="utf-8",
    )
    bad_hits = lr.check_no_confidence_floor(bad_dir)
    assert len(bad_hits) == 3
    assert all(v.rule == "no_confidence_floor" for v in bad_hits)

    good_dir = tmp_path / "good"
    good_dir.mkdir()
    (good_dir / "mod.py").write_text(
        "def score(ocr_conf: float, min_threshold: float = 0.6) -> float:\n"
        "    clipped = min(1.0, max(0.0, ocr_conf))\n"
        "    gate = max(min_threshold, 0.7)\n"
        "    emit(confidence=clipped)\n"
        "    return gate\n",
        encoding="utf-8",
    )
    assert lr.check_no_confidence_floor(good_dir) == []


def test_rule3_no_hardcoded_names_in_src(tmp_path: Path) -> None:
    lr = _load_lint_module()
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / "mod.py").write_text(
        "TEAM_TAGS = {'aa': ('solaris', 'lunari')}\n"
        "def helper(path: str) -> str:\n"
        "    if path == 'frame_305s':\n"
        "        return 'Starblade'\n"
        "    return 'ok'\n",
        encoding="utf-8",
    )
    bad_hits = lr.check_no_hardcoded_names_in_src(bad_dir, extra_banned_names=("Starblade",))
    assert len(bad_hits) == 3
    assert all(v.rule == "no_hardcoded_names_in_src" for v in bad_hits)

    good_dir = tmp_path / "good"
    good_dir.mkdir()
    (good_dir / "mod.py").write_text(
        "\"\"\"Docstring may discuss generic hero resolution.\"\"\"\n"
        "def helper(label: str) -> str:\n"
        "    return label.strip()\n",
        encoding="utf-8",
    )
    assert lr.check_no_hardcoded_names_in_src(good_dir, extra_banned_names=("Starblade",)) == []


def test_t0255_ci_pattern_list_entity_hashes_and_structural_team_tag_dict(tmp_path: Path) -> None:
    """T-0255: Rule 3 catches committed patterns (even with no data/ catalog), hashed entities in strings/comments,
    and arbitrary-named team-tag dicts in CI."""
    import hashlib
    import shutil
    import subprocess

    lr = _load_lint_module()
    assert lr.DEFAULT_PATTERNS_PATH.exists()
    assert lr.DEFAULT_HASHES_PATH.exists()
    assert "zephyruslintsentinel" in lr._load_line_list(lr.DEFAULT_PATTERNS_PATH)

    # 1. Planted made-up-but-listed sentinel name fails CI even when data/catalog/catalog.json does NOT exist.
    ci_repo = tmp_path / "ci_no_data"
    src_pkg = ci_repo / "src" / "draftvision"
    tests_dir = ci_repo / "tests"
    src_pkg.mkdir(parents=True)
    tests_dir.mkdir(parents=True)
    (src_pkg / "__init__.py").write_text("", encoding="utf-8")
    shutil.copytree(REPO_ROOT / "src" / "draftvision" / "catalog", src_pkg / "catalog")
    (src_pkg / "schema.py").write_text(
        (REPO_ROOT / "src" / "draftvision" / "schema.py").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (src_pkg / "planted.py").write_text(
        "def tag() -> str:\n    return 'ZephyrusLintSentinel'\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(LINT_SCRIPT), str(ci_repo)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 1
    assert "no_hardcoded_names_in_src" in proc.stderr
    assert "ZephyrusLintSentinel" in proc.stderr

    # 2. Structural team-tag lookup dict with arbitrary variable name fails without data/.
    dict_dir = tmp_path / "dict_bad"
    dict_dir.mkdir()
    (dict_dir / "mod.py").write_text(
        "ORG_LOOKUP = {'SOL': 'Solar Wolves', 'LUN': 'Lunar Foxes'}\n",
        encoding="utf-8",
    )
    dict_hits = lr.check_no_hardcoded_names_in_src(dict_dir, catalog_path=None)
    assert len(dict_hits) == 1
    assert dict_hits[0].rule == "no_hardcoded_names_in_src"

    # 3. Hashed entity list catches made-up listed names in BOTH string literals AND comments (no plaintext in hash file).
    custom_hashes = tmp_path / "custom_hashes.txt"
    h_player = hashlib.sha256(b"zelmar99").hexdigest()[:16]
    h_team = hashlib.sha256(b"solar wolves").hexdigest()[:16]
    custom_hashes.write_text(f"{h_player}\n{h_team}\n", encoding="utf-8")

    hash_dir = tmp_path / "hash_bad"
    hash_dir.mkdir()
    (hash_dir / "mod.py").write_text(
        "def check(ign: str) -> bool:\n"
        "    # workaround for Solar Wolves roster\n"
        "    return ign == 'Zelmar99'\n",
        encoding="utf-8",
    )
    hash_hits = lr.check_no_hardcoded_names_in_src(
        hash_dir,
        catalog_path=None,
        patterns_path=None,
        hashes_path=custom_hashes,
    )
    assert len(hash_hits) == 2
    assert all(v.rule == "no_hardcoded_names_in_src" for v in hash_hits)

    # Opposite case: clean code with normal code dicts and non-listed made-up names passes.
    clean_dir = tmp_path / "clean_ok"
    clean_dir.mkdir()
    (clean_dir / "mod.py").write_text(
        "EVENT_MAP = {'bought': 'ITEM_BOUGHT', 'sold': 'ITEM_SOLD'}\n"
        "def helper(name: str) -> str:\n"
        "    return name.strip()\n",
        encoding="utf-8",
    )
    assert lr.check_no_hardcoded_names_in_src(clean_dir, catalog_path=None, hashes_path=custom_hashes) == []


def test_rule4_no_insert_or_ignore_and_check_not_null(tmp_path: Path) -> None:
    lr = _load_lint_module()
    bad_dir = tmp_path / "bad"
    bad_dir.mkdir()
    (bad_dir / "writer.py").write_text(
        'SQL = "INSERT OR IGNORE INTO vod_events (match_id) VALUES (?)"\n',
        encoding="utf-8",
    )
    (bad_dir / "schema.py").write_text(
        'DDL = """\n'
        "CREATE TABLE vod_sample (\n"
        "    status TEXT CHECK (status IN ('ok', 'err'))\n"
        ");\n"
        '"""\n',
        encoding="utf-8",
    )
    bad_hits = lr.check_no_insert_or_ignore_and_check_not_null(bad_dir)
    assert len(bad_hits) == 2
    assert all(v.rule == "no_insert_or_ignore_and_check_not_null" for v in bad_hits)

    good_dir = tmp_path / "good"
    good_dir.mkdir()
    (good_dir / "writer.py").write_text(
        'SQL = "INSERT INTO vod_events (match_id) VALUES (?) ON CONFLICT(match_id) DO UPDATE SET match_id=excluded.match_id"\n',
        encoding="utf-8",
    )
    (good_dir / "schema.py").write_text(
        'DDL = """\n'
        "CREATE TABLE vod_sample (\n"
        "    status TEXT NOT NULL CHECK (status IN ('ok', 'err')),\n"
        "    opt_status TEXT CHECK (opt_status IN ('ok', 'err') OR opt_status IS NULL)\n"
        ");\n"
        '"""\n',
        encoding="utf-8",
    )
    assert lr.check_no_insert_or_ignore_and_check_not_null(good_dir) == []


def test_rule5_schema_value_confidence_and_checks() -> None:
    lr = _load_lint_module()
    bad_conn = sqlite3.connect(":memory:")
    bad_conn.executescript(
        """
        CREATE TABLE vod_players (
            match_id TEXT PRIMARY KEY,
            hero TEXT,
            hero_confidence REAL
        );
        """
    )
    bad_hits = lr.check_schema_value_confidence_and_checks(bad_conn, label="bad_schema.py")
    bad_conn.close()
    assert len(bad_hits) >= 4
    assert all(v.rule == "schema_value_confidence_and_checks" for v in bad_hits)

    from draftvision.schema import open_db

    good_conn = open_db(":memory:")
    try:
        assert lr.check_schema_value_confidence_and_checks(good_conn, label="schema.py") == []
    finally:
        good_conn.close()


def test_rule6_save_functions_have_idempotency_test(tmp_path: Path) -> None:
    lr = _load_lint_module()
    src_dir = tmp_path / "src"
    tests_dir = tmp_path / "tests"
    src_dir.mkdir()
    tests_dir.mkdir()
    (src_dir / "store.py").write_text(
        "def save_widget_to_db(conn, rows):\n    return len(rows)\n",
        encoding="utf-8",
    )
    (tests_dir / "test_store.py").write_text(
        "def test_once():\n    save_widget_to_db(None, [])\n",
        encoding="utf-8",
    )
    bad_hits = lr.check_save_functions_have_idempotency_test(src_dir, tests_dir)
    assert len(bad_hits) == 1
    assert bad_hits[0].rule == "save_functions_have_idempotency_test"

    (tests_dir / "test_store.py").write_text(
        "def test_twice():\n    save_widget_to_db(None, [])\n    save_widget_to_db(None, [])\n",
        encoding="utf-8",
    )
    assert lr.check_save_functions_have_idempotency_test(src_dir, tests_dir) == []


def test_rule7_local_media_tests_fail_not_skip(tmp_path: Path) -> None:
    lr = _load_lint_module()
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_bad_skip.py").write_text(
        "import pytest\n"
        "def test_clip():\n"
        "    pytest.skip('outputs/clip.mp4 missing')\n",
        encoding="utf-8",
    )
    bad_hits = lr.check_local_media_tests_fail_not_skip(tests_dir)
    assert len(bad_hits) == 1
    assert bad_hits[0].rule == "local_media_tests_fail_not_skip"

    (tests_dir / "test_bad_skip.py").write_text(
        "def test_clip():\n    assert True\n",
        encoding="utf-8",
    )
    assert lr.check_local_media_tests_fail_not_skip(tests_dir) == []


def test_rule8_only_bridge_writes_mlbb_db(tmp_path: Path) -> None:
    lr = _load_lint_module()
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    (src_dir / "rogue.py").write_text(
        "import sqlite3\n"
        "def oops(draftpicks_db: str):\n"
        "    return sqlite3.connect(draftpicks_db)\n"
        "PATH = 'backend/data/mlbb.db'\n",
        encoding="utf-8",
    )
    bad_hits = lr.check_only_bridge_writes_mlbb_db(src_dir)
    assert len(bad_hits) == 2
    assert all(v.rule == "only_bridge_writes_mlbb_db" for v in bad_hits)

    (src_dir / "rogue.py").write_text(
        "import sqlite3\n"
        "def safe_read(draftpicks_db: str):\n"
        "    return sqlite3.connect(f'file:{draftpicks_db}?mode=ro', uri=True)\n",
        encoding="utf-8",
    )
    assert lr.check_only_bridge_writes_mlbb_db(src_dir) == []

    # T-0254: Rule 8 also covers bridge.py itself (blocks read-write open of draftpicks_db or stray mlbb.db strings).
    (src_dir / "bridge.py").write_text(
        "import sqlite3\n"
        "def bad_bridge(dp_path: str):\n"
        "    return sqlite3.connect(str(dp_path))\n",
        encoding="utf-8",
    )
    bridge_hits = lr.check_only_bridge_writes_mlbb_db(src_dir)
    assert len(bridge_hits) == 1
    assert bridge_hits[0].rule == "only_bridge_writes_mlbb_db"

    (src_dir / "bridge.py").write_text(
        "import sqlite3\n"
        "def _is_protected_mlbb_target(p):\n"
        "    return p.name.lower() == 'mlbb.db'\n"
        "def good_bridge(dp_path: str):\n"
        "    return sqlite3.connect(f'file:{dp_path}?mode=ro', uri=True)\n",
        encoding="utf-8",
    )
    assert lr.check_only_bridge_writes_mlbb_db(src_dir) == []


def test_real_repo_passes_all_project_lint_rules() -> None:
    lr = _load_lint_module()
    assert lr.run_all_checks(REPO_ROOT) == []


def test_git_hooks_block_violations_in_temp_repo(tmp_path: Path) -> None:
    """Try to break each Part B git hook (pre-commit, commit-msg, pre-push) and verify it blocks."""
    import subprocess

    repo = tmp_path / "hook_repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test Agent"], cwd=repo, check=True)
    subprocess.run(
        ["git", "config", "user.email", "12345+testagent@users.noreply.github.com"],
        cwd=repo,
        check=True,
    )

    tests_dir = repo / "tests"
    tests_dir.mkdir()
    test_file = tests_dir / "test_demo.py"
    test_file.write_text(
        "def test_one():\n    assert 1 == 1\n\ndef test_two():\n    assert 2 == 2\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "T-0001: initial"], cwd=repo, check=True, capture_output=True)

    pre_commit = REPO_ROOT / "scripts" / "hooks" / "pre-commit"
    commit_msg = REPO_ROOT / "scripts" / "hooks" / "commit-msg"
    pre_push = REPO_ROOT / "scripts" / "hooks" / "pre-push"

    # 1. pre-commit blocks personal email.
    subprocess.run(["git", "config", "user.email", "personal@example.com"], cwd=repo, check=True)
    res_email = subprocess.run([str(pre_commit)], cwd=repo, capture_output=True, text=True)
    assert res_email.returncode != 0
    assert "noreply" in res_email.stderr.lower()
    subprocess.run(
        ["git", "config", "user.email", "12345+testagent@users.noreply.github.com"],
        cwd=repo,
        check=True,
    )

    # 2. pre-commit blocks staged media/DB files.
    (repo / "sample.png").write_bytes(b"fake")
    subprocess.run(["git", "add", "sample.png"], cwd=repo, check=True)
    res_media = subprocess.run([str(pre_commit)], cwd=repo, capture_output=True, text=True)
    assert res_media.returncode != 0
    assert "sample.png" in res_media.stderr
    subprocess.run(["git", "reset", "HEAD", "sample.png"], cwd=repo, check=True, capture_output=True)
    (repo / "sample.png").unlink()

    # 3. commit-msg blocks missing T-nnnn task ID.
    msg_file = tmp_path / "COMMIT_EDITMSG"
    msg_file.write_text("fix something without task id\n", encoding="utf-8")
    res_no_tid = subprocess.run([str(commit_msg), str(msg_file)], cwd=repo, capture_output=True, text=True)
    assert res_no_tid.returncode != 0
    assert "T-nnnn" in res_no_tid.stderr

    # 4. commit-msg blocks dropped test/assertion count unless Test-change: is present.
    test_file.write_text("def test_one():\n    assert 1 == 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "tests/test_demo.py"], cwd=repo, check=True)
    msg_file.write_text("T-0002: shrink tests without explanation\n", encoding="utf-8")
    res_drop = subprocess.run([str(commit_msg), str(msg_file)], cwd=repo, capture_output=True, text=True)
    assert res_drop.returncode != 0
    assert "Test-change:" in res_drop.stderr

    msg_file.write_text("T-0002: remove duplicate test\n\nTest-change: redundant duplicate removed\n", encoding="utf-8")
    res_ok = subprocess.run([str(commit_msg), str(msg_file)], cwd=repo, capture_output=True, text=True)
    assert res_ok.returncode == 0

    # 5. pre-push blocks deleting main and non-fast-forward history rewrites on main.
    head_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    subprocess.run(["git", "commit", "--allow-empty", "-m", "T-0003: second"], cwd=repo, check=True, capture_output=True)
    head2_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()

    res_del = subprocess.run(
        [str(pre_push), "origin", "url"],
        input=f"(delete) {'0' * 40} refs/heads/main {head2_sha}\n",
        cwd=repo,
        capture_output=True,
        text=True,
    )
    assert res_del.returncode != 0
    assert "deleting remote main" in res_del.stderr

    # Pushing older commit `head_sha` over newer remote `head2_sha` is a non-fast-forward rewrite -> blocked!
    res_ff = subprocess.run(
        [str(pre_push), "origin", "url"],
        input=f"refs/heads/main {head_sha} refs/heads/main {head2_sha}\n",
        cwd=repo,
        capture_output=True,
        text=True,
    )
    assert res_ff.returncode != 0
    assert "non-fast-forward" in res_ff.stderr

