#!/usr/bin/env python3
"""Project-specific static & schema lint rules for DraftVision (T-0137 / LINT-PLAN.md Part A).

Rules enforced:
1. no_measured_numeric_default: no numeric literal default on measured function arguments in src/.
2. no_confidence_floor: no artificial floor (e.g. max(0.5, conf), conf or 0.5) or hardcoded positive
   confidence literal passed to *_confidence / confidence kwargs in src/.
3. no_hardcoded_names_in_src: no clip/frame names, catalog hero names, or hardcoded team/player/hero
   lookup tables in src/ (outside catalog/ and profiles/).
4. no_insert_or_ignore_and_check_not_null: no INSERT OR IGNORE in src/; every CHECK (... IN (...))
   in schema.py enforces NOT NULL unless explicitly nullable (OR col IS NULL).
5. schema_value_confidence_and_checks: live SQLite schema check verifying value columns have
   confidence columns, [0, 1] bounds CHECKs, and value->confidence NOT NULL CHECKs.
6. save_functions_have_idempotency_test: every save_*_to_db / save_to_db function in src/ is
   exercised at least twice in the same test in tests/.
7. local_media_tests_fail_not_skip: tests needing outputs/ or data/ must fail (require_local_paths),
   never silently pytest.skip().
8. only_bridge_writes_mlbb_db: no module outside bridge.py may open mlbb.db (or draftpicks_db)
   for writing.
"""

from __future__ import annotations

import ast
import hashlib
import io
import json
import re
import sqlite3
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

DEFAULT_PATTERNS_PATH: Path = Path(__file__).resolve().parent / "lint_data" / "banned_patterns.txt"
DEFAULT_HASHES_PATH: Path = Path(__file__).resolve().parent / "lint_data" / "entity_hashes.txt"
_AMBIGUOUS_TOKEN_HEROES: frozenset[str] = frozenset({"alpha", "atlas"})

MEASURED_ARG_NAMES: frozenset[str] = frozenset(
    {
        "kills",
        "deaths",
        "assists",
        "gold",
        "gpm",
        "clock",
        "game_clock_s",
        "vod_time_s",
        "confidence",
        "hero_confidence",
        "ign_confidence",
        "clock_confidence",
        "kills_confidence",
        "gold_confidence",
        "turrets_confidence",
        "turtles_confidence",
        "lords_confidence",
        "hero_damage",
        "damage_taken",
        "turret_damage",
        "mvp_score",
        "blue_kills",
        "red_kills",
        "blue_gold",
        "red_gold",
        "blue_turrets",
        "red_turrets",
        "blue_turtles",
        "red_turtles",
        "blue_lords",
        "red_lords",
        "turrets",
        "lords",
        "turtles",
        "remaining_cd_s",
    }
)

_CLIP_OR_FRAME_RE = re.compile(
    r"\b(?:frame_\d+s|m6_dev|mpl_dev|gf_\d{3,5}|calibrate_m6|m6_g\d|mpl_s\d+_\w+\.mp4)\b",
    re.IGNORECASE,
)

_HARDCODED_NAME_TABLE_RE = re.compile(
    r"(?:TEAM_TAG|PLAYER_ALIAS|PLAYER_MAP|HERO_ALIAS|CLIP_OVERRIDE)",
    re.IGNORECASE,
)

_LOCAL_SKIP_HINT_RE = re.compile(
    r"(?:outputs/|data/|missing|not found|not present|exists|clip|video|\.mp4|\.png|catalog|assets)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str
    line: int
    message: str

    def format(self) -> str:
        return f"{self.path}:{self.line}: [{self.rule}] {self.message}"


def _docstring_node_ids(tree: ast.AST) -> Set[int]:
    """Return AST node ids of module, class, and function docstrings."""
    ids: Set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                ids.add(id(node.body[0].value))
    return ids


def _is_numeric_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return True
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        return True
    return False


def _positive_unit_literal(node: ast.AST) -> Optional[float]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        val = float(node.value)
        if 0.0 < val < 1.0:
            return val
    return None


def _positive_numeric_literal(node: ast.AST) -> Optional[float]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        val = float(node.value)
        if val > 0.0:
            return val
    return None


def _contains_conf_ident(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        name = ""
        if isinstance(sub, ast.Name):
            name = sub.id.lower()
        elif isinstance(sub, ast.Attribute):
            name = sub.attr.lower()
        if not name:
            continue
        if "min_" in name or "threshold" in name or "margin" in name:
            continue
        if name == "conf" or "conf" in name:
            return True
    return False


def _iter_py_files(root: Path) -> List[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def check_no_measured_numeric_default(src_root: Path) -> List[Violation]:
    """Rule 1: No numeric literal default for measured arguments in src/."""
    out: List[Violation] = []
    for path in _iter_py_files(src_root):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            args = node.args
            pos_pairs = (
                list(zip(args.args[-len(args.defaults) :], args.defaults, strict=True))
                if args.defaults
                else []
            )
            kw_pairs = [
                (arg, default)
                for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True)
                if default is not None
            ]
            for arg, default in pos_pairs + kw_pairs:
                if arg.arg in MEASURED_ARG_NAMES and _is_numeric_literal(default):
                    out.append(
                        Violation(
                            rule="no_measured_numeric_default",
                            path=str(path),
                            line=node.lineno,
                            message=(
                                f"function `{node.name}` gives measured argument `{arg.arg}` "
                                f"a numeric default `{ast.unparse(default)}` (use None or make required)"
                            ),
                        )
                    )
    return out


def check_no_confidence_floor(src_root: Path) -> List[Violation]:
    """Rule 2: No artificial floor on confidence (max(0.5, conf), conf or 0.5) or fixed positive confidence kwargs."""
    out: List[Violation] = []
    for path in _iter_py_files(src_root):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "max" and len(node.args) >= 2:
                    has_unit_lit = any(_positive_unit_literal(a) is not None for a in node.args)
                    has_conf = any(_contains_conf_ident(a) for a in node.args)
                    if has_unit_lit and has_conf:
                        out.append(
                            Violation(
                                rule="no_confidence_floor",
                                path=str(path),
                                line=node.lineno,
                                message=f"artificial confidence floor `{ast.unparse(node)}`",
                            )
                        )
                for kw in node.keywords:
                    if kw.arg and (kw.arg == "confidence" or kw.arg.endswith("_confidence")):
                        lit = _positive_numeric_literal(kw.value)
                        if lit is not None:
                            out.append(
                                Violation(
                                    rule="no_confidence_floor",
                                    path=str(path),
                                    line=node.lineno,
                                    message=f"hardcoded confidence literal `{kw.arg}={lit}`",
                                )
                            )
            elif isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
                has_pos_lit = any(_positive_numeric_literal(v) is not None for v in node.values)
                has_conf = any(_contains_conf_ident(v) for v in node.values)
                if has_pos_lit and has_conf:
                    out.append(
                        Violation(
                            rule="no_confidence_floor",
                            path=str(path),
                            line=node.lineno,
                            message=f"fallback confidence floor `{ast.unparse(node)}`",
                        )
                    )
    return out


def _entity_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _load_line_list(path: Optional[Path]) -> Set[str]:
    if path is None or not path.exists():
        return set()
    items: Set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip().lower()
        if line and not line.startswith("#"):
            items.add(line)
    return items


def _load_catalog_hero_names(catalog_path: Optional[Path]) -> Set[str]:
    if catalog_path is None or not catalog_path.exists():
        return set()
    try:
        data = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    names: Set[str] = set()
    for entry in data.get("heroes", []):
        name = str(entry.get("name", "")).strip().lower()
        if len(name) >= 4:
            names.add(name)
    return names


def _looks_like_entity_lookup_dict(node: ast.Dict) -> bool:
    """Detect hardcoded team-tag / player-alias / hero-alias lookup dicts regardless of variable name."""
    if len(node.keys) < 2:
        return False
    keys: List[str] = []
    for k in node.keys:
        if not (isinstance(k, ast.Constant) and isinstance(k.value, str)):
            return False
        ks = k.value.strip()
        if not (2 <= len(ks) <= 12) or "_" in ks or "/" in ks or "." in ks:
            return False
        keys.append(ks)

    has_seq_vals = True
    has_name_str_vals = True
    for v in node.values:
        if isinstance(v, (ast.Tuple, ast.List, ast.Set)) and v.elts:
            if not all(
                isinstance(e, ast.Constant)
                and isinstance(e.value, str)
                and len(e.value.strip()) >= 2
                and "_" not in e.value
                for e in v.elts
            ):
                has_seq_vals = False
            has_name_str_vals = False
        elif isinstance(v, ast.Constant) and isinstance(v.value, str):
            has_seq_vals = False
            vs = v.value.strip()
            if len(vs) < 3 or "_" in vs or "/" in vs:
                has_name_str_vals = False
            # Require either uppercase/capitalized name values or uppercase tag keys to avoid plain lowercase code maps.
            if not (any(ch.isupper() for ch in vs) or all(k.isupper() for k in keys)):
                has_name_str_vals = False
        else:
            has_seq_vals = False
            has_name_str_vals = False
    return has_seq_vals or has_name_str_vals


def _text_matches_banned(
    text: str,
    *,
    banned_names: Set[str],
    banned_hashes: Set[str],
    check_exact: bool,
) -> Optional[str]:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    if not norm:
        return None
    if check_exact:
        if norm in banned_names:
            return text.strip()
        if banned_hashes and _entity_hash(norm) in banned_hashes:
            return text.strip()
    words = re.findall(r"[a-z0-9_]+", norm)
    for w in words:
        if "_" in w:
            continue
        if len(w) >= 4:
            if w in banned_names and w not in _AMBIGUOUS_TOKEN_HEROES:
                return w
            if banned_hashes and _entity_hash(w) in banned_hashes:
                return w
    if banned_hashes and len(words) >= 2:
        for span in (2, 3):
            for i in range(len(words) - span + 1):
                chunk = words[i : i + span]
                if any("_" in w for w in chunk):
                    continue
                phrase = " ".join(chunk)
                if len(phrase) >= 6 and _entity_hash(phrase) in banned_hashes:
                    return phrase
    return None


def check_no_hardcoded_names_in_src(
    src_root: Path,
    *,
    catalog_path: Optional[Path] = None,
    patterns_path: Optional[Path] = DEFAULT_PATTERNS_PATH,
    hashes_path: Optional[Path] = DEFAULT_HASHES_PATH,
    extra_banned_names: Iterable[str] = (),
) -> List[Violation]:
    """Rule 3: No clip/frame names, hero/player/team names, or hardcoded entity lookup tables in src/ (also in CI without data/)."""
    banned_names = (
        _load_line_list(patterns_path)
        | _load_catalog_hero_names(catalog_path)
        | {n.strip().lower() for n in extra_banned_names if len(n.strip()) >= 3}
    )
    banned_hashes = _load_line_list(hashes_path)
    out: List[Violation] = []
    for path in _iter_py_files(src_root):
        if "catalog" in path.parts or "profiles" in path.parts:
            continue
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        doc_ids = _docstring_node_ids(tree)
        flagged_dict_ids: Set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    if isinstance(t, ast.Name) and _HARDCODED_NAME_TABLE_RE.search(t.id):
                        if node.value is not None:
                            flagged_dict_ids.add(id(node.value))
                        out.append(
                            Violation(
                                rule="no_hardcoded_names_in_src",
                                path=str(path),
                                line=node.lineno,
                                message=f"hardcoded team/player/hero/clip lookup table `{t.id}` in src/",
                            )
                        )
            elif isinstance(node, ast.Dict) and id(node) not in flagged_dict_ids:
                if _looks_like_entity_lookup_dict(node):
                    out.append(
                        Violation(
                            rule="no_hardcoded_names_in_src",
                            path=str(path),
                            line=node.lineno,
                            message="hardcoded team-tag/player/hero lookup dict literal in src/",
                        )
                    )
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
                val = node.value
                if _CLIP_OR_FRAME_RE.search(val):
                    out.append(
                        Violation(
                            rule="no_hardcoded_names_in_src",
                            path=str(path),
                            line=node.lineno,
                            message=f"clip/frame name literal {val!r} in src/",
                        )
                    )
                hit = _text_matches_banned(
                    val,
                    banned_names=banned_names,
                    banned_hashes=banned_hashes,
                    check_exact=True,
                )
                if hit is not None:
                    out.append(
                        Violation(
                            rule="no_hardcoded_names_in_src",
                            path=str(path),
                            line=node.lineno,
                            message=f"hardcoded hero/entity name literal {val!r} in src/",
                        )
                    )
        # Scan # comments for hardcoded hero/player/team/clip names as well.
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type != tokenize.COMMENT:
                continue
            comment_text = tok.string.lstrip("#").strip()
            if _CLIP_OR_FRAME_RE.search(comment_text):
                out.append(
                    Violation(
                        rule="no_hardcoded_names_in_src",
                        path=str(path),
                        line=tok.start[0],
                        message=f"clip/frame name in comment {tok.string!r} in src/",
                    )
                )
            hit = _text_matches_banned(
                comment_text,
                banned_names=banned_names,
                banned_hashes=banned_hashes,
                check_exact=False,
            )
            if hit is not None:
                out.append(
                    Violation(
                        rule="no_hardcoded_names_in_src",
                        path=str(path),
                        line=tok.start[0],
                        message=f"hardcoded hero/entity name in comment ({hit!r}) in src/",
                    )
                )
    return out


def _extract_check_expressions(sql: str) -> List[Tuple[int, str]]:
    """Return (approx_line_offset, inside_parens) for each CHECK (...) expression in SQL."""
    results: List[Tuple[int, str]] = []
    for m in re.finditer(r"\bCHECK\s*\(", sql, re.IGNORECASE):
        start = m.end()
        depth = 1
        i = start
        while i < len(sql) and depth > 0:
            ch = sql[i]
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            i += 1
        if depth == 0:
            line_no = sql[: m.start()].count("\n") + 1
            results.append((line_no, sql[start : i - 1]))
    return results


def check_no_insert_or_ignore_and_check_not_null(src_root: Path, schema_path: Optional[Path] = None) -> List[Violation]:
    """Rule 4: No INSERT OR IGNORE in src/; every CHECK (... IN (...)) enforces NOT NULL or explicitly allows NULL."""
    out: List[Violation] = []
    for path in _iter_py_files(src_root):
        text = path.read_text(encoding="utf-8")
        for m in re.finditer(r"\bINSERT\s+OR\s+IGNORE\b", text, re.IGNORECASE):
            line_no = text[: m.start()].count("\n") + 1
            out.append(
                Violation(
                    rule="no_insert_or_ignore_and_check_not_null",
                    path=str(path),
                    line=line_no,
                    message="forbidden `INSERT OR IGNORE` swallows constraint failures (use explicit ON CONFLICT)",
                )
            )

    target_schema = schema_path if schema_path is not None else (src_root / "schema.py")
    if target_schema.exists():
        sql_text = target_schema.read_text(encoding="utf-8")
        lines = sql_text.splitlines()
        for line_no, expr in _extract_check_expressions(sql_text):
            for in_match in re.finditer(r"\b([a-z_][a-z0-9_]*)\s+(?:NOT\s+)?IN\s*\(", expr, re.IGNORECASE):
                col = in_match.group(1)
                if col.upper() == "NOT":
                    continue
                # Check whether the CHECK itself guards NULL (`col IS NOT NULL` or `col IS NULL`).
                if re.search(rf"\b{re.escape(col)}\s+IS\s+(?:NOT\s+)?NULL\b", expr, re.IGNORECASE):
                    continue
                # Or whether the column definition on the same table DDL line declares NOT NULL.
                line_str = lines[line_no - 1] if 1 <= line_no <= len(lines) else ""
                if re.search(rf"\b{re.escape(col)}\b[^\n]*\bNOT\s+NULL\b", line_str, re.IGNORECASE):
                    continue
                # Or whether the table DDL declares `<col> <TYPE> NOT NULL` earlier in the same CREATE TABLE.
                prior_block = sql_text[: sum(len(ln) + 1 for ln in lines[:line_no])]
                last_create = prior_block.rfind("CREATE TABLE")
                table_block = prior_block[last_create:] if last_create >= 0 else prior_block
                if re.search(rf"^\s*{re.escape(col)}\s+\w+\s+NOT\s+NULL\b", table_block, re.IGNORECASE | re.MULTILINE):
                    continue
                out.append(
                    Violation(
                        rule="no_insert_or_ignore_and_check_not_null",
                        path=str(target_schema),
                        line=line_no,
                        message=(
                            f"CHECK ({col} IN (...)) does not guard NULL "
                            f"(add `{col} IS NOT NULL` or explicit `OR {col} IS NULL`)"
                        ),
                    )
                )
    return out


def check_schema_value_confidence_and_checks(conn: sqlite3.Connection, *, label: str = "schema.py") -> List[Violation]:
    """Rule 5: Verify live SQLite schema enforces confidence columns, [0,1] bounds, and value->confidence CHECKs."""
    out: List[Violation] = []
    tables: Dict[str, str] = {
        str(row[0]): str(row[1])
        for row in conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND name LIKE 'vod_%'"
        ).fetchall()
    }
    if not tables:
        out.append(
            Violation(
                rule="schema_value_confidence_and_checks",
                path=label,
                line=1,
                message="no `vod_*` tables found in schema",
            )
        )
        return out

    # Every confidence column across all tables must have a [0, 1] bounds CHECK.
    for tbl, ddl in sorted(tables.items()):
        cols = [str(r[1]) for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()]
        conf_cols = [c for c in cols if c == "confidence" or c.endswith("_confidence")]
        for c in conf_cols:
            if not re.search(rf"\b{re.escape(c)}\b[^,)]*BETWEEN\s+0(?:\.0)?\s+AND\s+1(?:\.0)?", ddl, re.IGNORECASE):
                out.append(
                    Violation(
                        rule="schema_value_confidence_and_checks",
                        path=label,
                        line=1,
                        message=f"table `{tbl}` confidence column `{c}` lacks BETWEEN 0.0 AND 1.0 CHECK",
                    )
                )

    # Required value -> confidence column pairings and table-level NOT NULL CHECKs.
    required_pairs: Dict[str, Sequence[Tuple[Sequence[str], str]]] = {
        "vod_players": (
            (("draft_hero",), "draft_hero_confidence"),
            (("hero",), "hero_confidence"),
            (("ign",), "ign_confidence"),
            (("battle_spell",), "spell_confidence"),
        ),
        "vod_hud_frames": (
            (("game_clock_s",), "clock_confidence"),
            (("blue_kills", "red_kills"), "kills_confidence"),
            (("blue_gold", "red_gold"), "gold_confidence"),
            (("blue_turrets", "red_turrets"), "turrets_confidence"),
            (("blue_turtles", "red_turtles"), "turtles_confidence"),
            (("blue_lords", "red_lords"), "lords_confidence"),
        ),
        "vod_spell_events": ((("t_cast_s",), "confidence"),),
        "vod_minimap_tracks": ((("x", "y"), "confidence"),),
    }

    for tbl, pairs in required_pairs.items():
        if tbl not in tables:
            out.append(
                Violation(
                    rule="schema_value_confidence_and_checks",
                    path=label,
                    line=1,
                    message=f"required table `{tbl}` missing from schema",
                )
            )
            continue
        ddl = tables[tbl]
        cols = {str(r[1]) for r in conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
        checks = [expr for _, expr in _extract_check_expressions(ddl)]
        for val_cols, conf_col in pairs:
            if conf_col not in cols:
                out.append(
                    Violation(
                        rule="schema_value_confidence_and_checks",
                        path=label,
                        line=1,
                        message=f"table `{tbl}` missing confidence column `{conf_col}` for {val_cols}",
                    )
                )
                continue
            has_guard = any(
                re.search(rf"\b{re.escape(conf_col)}\s+IS\s+NOT\s+NULL\b", expr, re.IGNORECASE)
                and all(re.search(rf"\b{re.escape(vc)}\b", expr, re.IGNORECASE) for vc in val_cols)
                for expr in checks
            )
            if not has_guard:
                out.append(
                    Violation(
                        rule="schema_value_confidence_and_checks",
                        path=label,
                        line=1,
                        message=(
                            f"table `{tbl}` lacks CHECK tying {val_cols} to `{conf_col} IS NOT NULL`"
                        ),
                    )
                )
    return out


def check_save_functions_have_idempotency_test(src_root: Path, tests_root: Path) -> List[Violation]:
    """Rule 6: Every save_*_to_db / save_to_db function in src/ must have a run-twice test in tests/."""
    save_defs: List[Tuple[str, Path, int]] = []
    for path in _iter_py_files(src_root):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and (
                (node.name.startswith("save_") and node.name.endswith("_to_db"))
                or node.name == "save_to_db"
            ):
                save_defs.append((node.name, path, node.lineno))

    covered: Set[str] = set()
    target_names = {name for name, _, _ in save_defs}
    for path in _iter_py_files(tests_root):
        if not path.name.startswith("test_"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef) or not node.name.startswith("test_"):
                continue
            call_counts: Dict[str, int] = {}
            loop_calls: Set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, (ast.For, ast.While)):
                    for inner in ast.walk(sub):
                        if isinstance(inner, ast.Call):
                            fn = _call_name(inner)
                            if fn in target_names:
                                loop_calls.add(fn)
                if isinstance(sub, ast.Call):
                    fn = _call_name(sub)
                    if fn in target_names:
                        call_counts[fn] = call_counts.get(fn, 0) + 1
            for fn in target_names:
                if call_counts.get(fn, 0) >= 2 or fn in loop_calls:
                    covered.add(fn)

    out: List[Violation] = []
    for fn_name, path, lineno in sorted(save_defs, key=lambda x: (str(x[1]), x[2])):
        if fn_name not in covered:
            out.append(
                Violation(
                    rule="save_functions_have_idempotency_test",
                    path=str(path),
                    line=lineno,
                    message=f"save function `{fn_name}` has no run-twice idempotency test in {tests_root}",
                )
            )
    return out


def _call_name(call: ast.Call) -> Optional[str]:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def check_local_media_tests_fail_not_skip(tests_root: Path) -> List[Violation]:
    """Rule 7: Tests needing outputs/ or data/ must fail (require_local_paths), never pytest.skip()."""
    out: List[Violation] = []
    for path in _iter_py_files(tests_root):
        if not path.name.startswith("test_"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                is_skip = (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "skip"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "pytest"
                )
                if is_skip:
                    src = ast.unparse(node)
                    if _LOCAL_SKIP_HINT_RE.search(src):
                        out.append(
                            Violation(
                                rule="local_media_tests_fail_not_skip",
                                path=str(path),
                                line=node.lineno,
                                message=(
                                    f"silent `{src}` for local media/data; "
                                    "use require_local_paths + @pytest.mark.local instead"
                                ),
                            )
                        )
    return out


def check_only_bridge_writes_mlbb_db(src_root: Path) -> List[Violation]:
    """Rule 8: No src/ module (including bridge.py) may open mlbb.db / draftpicks_db without mode=ro (T-0137, T-0254)."""
    out: List[Violation] = []
    for path in _iter_py_files(src_root):
        is_bridge = path.name == "bridge.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        doc_ids = _docstring_node_ids(tree)
        help_str_ids: Set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg in ("help", "description", "epilog") and isinstance(kw.value, ast.Constant):
                        help_str_ids.add(id(kw.value))
        # In bridge.py, allow the literal "mlbb.db" only inside _is_protected_mlbb_target (refusal check).
        bridge_refusal_ids: Set[int] = set()
        if is_bridge:
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name == "_is_protected_mlbb_target":
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            bridge_refusal_ids.add(id(sub))

        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and id(node) not in doc_ids
                and id(node) not in help_str_ids
                and id(node) not in bridge_refusal_ids
                and "mlbb.db" in node.value.lower()
            ):
                out.append(
                    Violation(
                        rule="only_bridge_writes_mlbb_db",
                        path=str(path),
                        line=node.lineno,
                        message=f"module references mlbb.db path/literal {node.value!r}",
                    )
                )
            if isinstance(node, ast.Call):
                fn = _call_name(node)
                call_src = ast.unparse(node)
                lower_src = call_src.lower()
                targets_dp = (
                    "draftpicks" in lower_src
                    or "mlbb" in lower_src
                    or (is_bridge and "dp_path" in lower_src)
                )
                if fn in ("connect", "open_db") and targets_dp:
                    if "mode=ro" not in call_src:
                        out.append(
                            Violation(
                                rule="only_bridge_writes_mlbb_db",
                                path=str(path),
                                line=node.lineno,
                                message=f"database open on DraftPicks/mlbb DB without `mode=ro`: `{call_src}`",
                            )
                        )
    return out


def run_all_checks(repo_root: Path) -> List[Violation]:
    src_root = repo_root / "src" / "draftvision"
    tests_root = repo_root / "tests"
    catalog_path = repo_root / "data" / "catalog" / "catalog.json"

    violations: List[Violation] = []
    violations.extend(check_no_measured_numeric_default(src_root))
    violations.extend(check_no_confidence_floor(src_root))
    violations.extend(check_no_hardcoded_names_in_src(src_root, catalog_path=catalog_path))
    violations.extend(check_no_insert_or_ignore_and_check_not_null(src_root))

    # Rule 5: live in-memory schema check.
    sys.path.insert(0, str(repo_root / "src"))
    from draftvision.schema import open_db

    conn = open_db(":memory:")
    try:
        violations.extend(check_schema_value_confidence_and_checks(conn, label=str(src_root / "schema.py")))
    finally:
        conn.close()

    violations.extend(check_save_functions_have_idempotency_test(src_root, tests_root))
    violations.extend(check_local_media_tests_fail_not_skip(tests_root))
    violations.extend(check_only_bridge_writes_mlbb_db(src_root))
    return violations


def main(argv: Optional[Sequence[str]] = None) -> int:
    repo_root = Path(argv[0]).resolve() if argv else Path(__file__).resolve().parents[1]
    violations = run_all_checks(repo_root)
    if violations:
        for v in violations:
            print(v.format(), file=sys.stderr)
        print(f"Found {len(violations)} project lint rule violation(s).", file=sys.stderr)
        return 1
    print("All 8 DraftVision project lint rules passed (0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
