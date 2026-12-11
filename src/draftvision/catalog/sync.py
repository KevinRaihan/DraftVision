"""Live Rone Arena API catalog sync for heroes, 152 items, 12 battle spells, and 26 emblems."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import requests

from draftvision.catalog.spells import SPELLS_BY_ID, SPELLS_BY_NAME

BASE_URL = "https://arena.rone.dev"
USER_AGENT = "draftvision/0.1 (mlbb catalog sync)"
DEFAULT_TIMEOUT_S = 30.0


@dataclass(frozen=True)
class HeroEntry:
    hero_id: int
    name: str
    safe_name: str
    head_url: Optional[str]
    squarehead_url: Optional[str] = None
    community_head_url: Optional[str] = None
    squareheadbig_url: Optional[str] = None


@dataclass(frozen=True)
class EquipmentEntry:
    equip_id: int
    name: str
    equip_type: str
    equip_type_name: str
    tier: int
    category: str
    builds_into: Tuple[int, ...]
    components: Tuple[int, ...]
    icon_url: str


@dataclass(frozen=True)
class SpellEntry:
    skill_id: int
    name: str
    base_cd_s: Optional[float]
    icon_url: str
    description: str


@dataclass(frozen=True)
class EmblemEntry:
    skill_id: int
    name: str
    gift_id: Optional[int]
    gift_tiers: Optional[int]
    icon_url: str
    description: str


def safe_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower().replace("'", "").replace(".", "")).strip("_")


def _parse_target_ids(raw: object) -> Tuple[int, ...]:
    if not raw:
        return ()
    out: List[int] = []
    for part in str(raw).split(";"):
        token = part.strip()
        if token.isdigit():
            out.append(int(token))
    return tuple(out)


def parse_heroes_payload(records: Sequence[Dict]) -> List[HeroEntry]:
    entries: List[HeroEntry] = []
    seen: set[int] = set()
    for rec in records:
        data = rec.get("data") or {}
        hero_data = (data.get("hero") or {}).get("data") or {}
        hero_id = data.get("hero_id")
        name = str(hero_data.get("name") or "").strip()
        if not name or hero_id is None:
            continue
        hid = int(hero_id)
        if hid in seen:
            continue
        seen.add(hid)
        head_url = hero_data.get("head") or None
        squarehead_url = hero_data.get("squarehead") or data.get("head") or None
        community_head_url = data.get("head") or None
        squareheadbig_url = hero_data.get("squareheadbig") or None
        entries.append(
            HeroEntry(hid, name, safe_slug(name), head_url, squarehead_url, community_head_url, squareheadbig_url)
        )
    entries.sort(key=lambda h: h.hero_id)
    return entries


def _norm_item_name(name: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", name.lower()).split())


def parse_equipment_payload(records: Sequence[Dict]) -> List[EquipmentEntry]:
    raw_items: Dict[int, Dict] = {}
    for rec in records:
        d = rec.get("data") or {}
        eid = d.get("equipid")
        name = str(d.get("equipname") or "").strip()
        if eid is None or not name:
            continue
        raw_items[int(eid)] = {
            "equip_id": int(eid),
            "name": name,
            "equip_type": str(d.get("equiptype") or ""),
            "equip_type_name": str(d.get("equiptypename") or ""),
            "builds_into": set(_parse_target_ids(d.get("targetequipid"))),
            "icon_url": str(d.get("equipicon") or ""),
        }

    # Filter edges to active items in catalog.
    for item in raw_items.values():
        item["builds_into"] = {t for t in item["builds_into"] if t in raw_items}

    # Synthesize plain T2 boot -> Roam/Jungle blessed boot edges by boot family AND
    # Tier-1 Boots (1301) -> Tier-1 Roam/Jungle blessed boots (1411..1413, 1511..1514) so
    # applying a blessing to Boots or completed boots diffs as an upgrade, not sell+buy.
    tier1_boots = [
        item for item in raw_items.values()
        if item["equip_type_name"] == "Movement" and _norm_item_name(item["name"]) == "boots"
    ]
    plain_boots = [
        item for item in raw_items.values()
        if item["equip_type_name"] == "Movement" and _norm_item_name(item["name"]) != "boots"
    ]
    blessed_boots = [
        item for item in raw_items.values()
        if item["equip_type_name"] in ("Roam", "Jungle")
    ]
    matched_t2_blessed: Set[int] = set()
    for base_boot in plain_boots:
        base_norm = _norm_item_name(base_boot["name"])
        for blessed in blessed_boots:
            if base_norm in _norm_item_name(blessed["name"]):
                base_boot["builds_into"].add(blessed["equip_id"])
                matched_t2_blessed.add(blessed["equip_id"])
    for t1_boot in tier1_boots:
        for blessed in blessed_boots:
            if blessed["equip_id"] not in matched_t2_blessed:
                t1_boot["builds_into"].add(blessed["equip_id"])

    # Invert builds_into edges to compute each item's direct components.
    components_map: Dict[int, Set[int]] = {eid: set() for eid in raw_items}
    for eid, item in raw_items.items():
        for target_id in item["builds_into"]:
            components_map[target_id].add(eid)

    # Compute item tier from longest-path DAG depth (1..3) with cycle guard.
    depth_memo: Dict[int, int] = {}

    def _dag_depth(eid: int, visiting: Set[int]) -> int:
        if eid in depth_memo:
            return depth_memo[eid]
        if eid in visiting:
            return 1
        comps = components_map[eid]
        if not comps:
            depth_memo[eid] = 1
            return 1
        visiting.add(eid)
        depth = 1 + max(_dag_depth(c, visiting) for c in comps)
        visiting.remove(eid)
        depth = min(3, depth)
        depth_memo[eid] = depth
        return depth

    entries: List[EquipmentEntry] = []
    for eid, item in sorted(raw_items.items()):
        builds_into = tuple(sorted(item["builds_into"]))
        comps = tuple(sorted(components_map[eid]))
        tier = _dag_depth(eid, set())
        type_name = item["equip_type_name"]

        if type_name == "Roam":
            category = "roam_boot"
        elif type_name == "Jungle":
            category = "jungle_boot"
        elif not builds_into:
            category = "core"
        else:
            category = "component"

        entries.append(
            EquipmentEntry(
                equip_id=eid,
                name=item["name"],
                equip_type=item["equip_type"],
                equip_type_name=type_name,
                tier=tier,
                category=category,
                builds_into=builds_into,
                components=comps,
                icon_url=item["icon_url"],
            )
        )
    return entries


def parse_spells_payload(records: Sequence[Dict]) -> List[SpellEntry]:
    entries: List[SpellEntry] = []
    seen: set[int] = set()
    for rec in records:
        top = rec.get("data") or {}
        inner = top.get("__data") or {}
        sid = inner.get("skillid") or top.get("battleskillid")
        name = str(inner.get("skillname") or top.get("skillname") or "").strip()
        if sid is None or not name:
            continue
        skill_id = int(sid)
        if skill_id in seen:
            continue
        seen.add(skill_id)
        spec = SPELLS_BY_ID.get(skill_id) or SPELLS_BY_NAME.get(name)
        entries.append(
            SpellEntry(
                skill_id=skill_id,
                name=name,
                base_cd_s=spec.base_cd_s if spec else None,
                icon_url=str(inner.get("skillicon") or top.get("skillicon") or ""),
                description=str(inner.get("skilldesc") or ""),
            )
        )
    entries.sort(key=lambda s: s.skill_id)
    return entries


def parse_emblems_payload(records: Sequence[Dict]) -> List[EmblemEntry]:
    entries: List[EmblemEntry] = []
    seen: set[int] = set()
    for rec in records:
        top = rec.get("data") or {}
        inner = top.get("emblemskill") or {}
        sid = inner.get("skillid")
        name = str(inner.get("skillname") or "").strip()
        if sid is None or not name:
            continue
        skill_id = int(sid)
        if skill_id in seen:
            continue
        seen.add(skill_id)
        gift_id = top.get("giftid")
        gift_tiers = top.get("gifttiers")
        entries.append(
            EmblemEntry(
                skill_id=skill_id,
                name=name,
                gift_id=int(gift_id) if gift_id is not None else None,
                gift_tiers=int(gift_tiers) if gift_tiers is not None else None,
                icon_url=str(inner.get("skillicon") or ""),
                description=str(inner.get("skilldesc") or ""),
            )
        )
    entries.sort(key=lambda e: e.skill_id)
    return entries


def _fetch_paginated(
    session: requests.Session,
    url: str,
    page_size: int = 200,
    max_pages: int = 10,
) -> List[Dict]:
    records: List[Dict] = []
    for index in range(1, max_pages + 1):
        resp = session.get(
            url,
            params={"size": page_size, "index": index},
            timeout=DEFAULT_TIMEOUT_S,
        )
        resp.raise_for_status()
        payload = resp.json()
        page = payload.get("data", {}).get("records") or []
        records.extend(page)
        if len(page) < page_size:
            break
    return records


def _download_one(
    session: requests.Session,
    url: str,
    dest: Path,
    skip_existing: bool,
) -> str:
    if skip_existing and dest.exists() and dest.stat().st_size > 0:
        return "skipped"
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = session.get(url, timeout=DEFAULT_TIMEOUT_S)
    resp.raise_for_status()
    content_type = (resp.headers.get("Content-Type") or "").lower()
    if not content_type.startswith("image/"):
        raise ValueError(f"Non-image Content-Type {content_type!r} for {url}")
    if not resp.content:
        raise ValueError(f"Empty response body for {url}")
    # Verify actual image bytes (reject HTML/JSON error pages falsely served as image/png).
    raw = resp.content
    valid_magic = (
        raw.startswith(b"\x89PNG\r\n\x1a\n")
        or raw.startswith(b"\xff\xd8\xff")
        or (raw.startswith(b"RIFF") and raw[8:12] == b"WEBP")
        or raw.startswith(b"GIF8")
    )
    if not valid_magic:
        raise ValueError(f"Response bytes are not a valid image format for {url}")
    tmp = dest.with_name(f".{dest.name}.{threading.get_ident()}.tmp")
    try:
        tmp.write_bytes(resp.content)
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return "downloaded"


def _retry_after_seconds(resp: object, fallback_s: float) -> float:
    headers = getattr(resp, "headers", None) or {}
    raw = headers.get("Retry-After") or headers.get("retry-after")
    if raw is not None:
        try:
            val = float(str(raw).strip())
            if val > 0:
                return min(60.0, val)
        except ValueError:
            pass
    return fallback_s


def _fetch_hero_portrait_urls(
    session: requests.Session,
    base_url: str,
    hero_id: int,
    *,
    max_attempts: int = 5,
    base_backoff_s: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Fetch hero squarehead, community_head, and squareheadbig URLs with retry & backoff (T-0152, T-0177)."""
    last_err: Optional[str] = None
    for attempt in range(max_attempts):
        try:
            resp = session.get(f"{base_url}/api/heroes/{hero_id}", timeout=DEFAULT_TIMEOUT_S)
            status = getattr(resp, "status_code", 200)
            if status in (429, 500, 502, 503, 504):
                last_err = f"HTTP {status}"
                if attempt + 1 < max_attempts:
                    delay = _retry_after_seconds(resp, base_backoff_s * (2**attempt))
                    sleep_fn(delay)
                    continue
                return (None, None, None, last_err)
            resp.raise_for_status()
            records = resp.json().get("data", {}).get("records") or []
            if not records:
                return (None, None, None, "empty_records")
            d = records[0].get("data") or {}
            hd = (d.get("hero") or {}).get("data") or {}
            sq_url = hd.get("squarehead") or d.get("head")
            chead_url = d.get("head") or None
            sqbig_url = hd.get("squareheadbig") or None
            if sq_url:
                return (
                    str(sq_url),
                    str(chead_url) if chead_url else None,
                    str(sqbig_url) if sqbig_url else None,
                    None,
                )
            return (
                None,
                str(chead_url) if chead_url else None,
                str(sqbig_url) if sqbig_url else None,
                "missing_squarehead_field",
            )
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < max_attempts:
                sleep_fn(base_backoff_s * (2**attempt))
                continue
            return (None, None, None, last_err)
    return (None, None, None, last_err or "unknown_error")


def _fetch_hero_squarehead_url(
    session: requests.Session,
    base_url: str,
    hero_id: int,
    *,
    max_attempts: int = 5,
    base_backoff_s: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Tuple[Optional[str], Optional[str]]:
    """Fetch a hero's square draft portrait URL (`squarehead`) with retry & backoff (T-0152)."""
    sq_url, _, _, err = _fetch_hero_portrait_urls(
        session,
        base_url,
        hero_id,
        max_attempts=max_attempts,
        base_backoff_s=base_backoff_s,
        sleep_fn=sleep_fn,
    )
    return (sq_url, err)


def sync_catalog(
    catalog_dir: Path | str,
    assets_dir: Path | str,
    *,
    base_url: str = BASE_URL,
    download_icons: bool = True,
    skip_existing: bool = True,
    max_workers: int = 8,
    session: Optional[requests.Session] = None,
    detail_delay_s: float = 0.45,
    detail_retries: int = 5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict:
    """Fetch canonical MLBB heroes, 152 items, 12 spells, and 26 emblems from Rone Arena."""
    own_session = session is None
    sess = session or requests.Session()
    sess.headers["User-Agent"] = USER_AGENT

    try:
        hero_records = _fetch_paginated(sess, f"{base_url}/api/heroes", page_size=200)
        equip_records = _fetch_paginated(
            sess, f"{base_url}/api/academy/equipment/expanded", page_size=200
        )
        spell_resp = sess.get(f"{base_url}/api/academy/spells", timeout=DEFAULT_TIMEOUT_S)
        spell_resp.raise_for_status()
        spell_records = spell_resp.json().get("data", {}).get("records") or []
        emblem_records = _fetch_paginated(
            sess, f"{base_url}/api/academy/emblems", page_size=100
        )

        heroes = parse_heroes_payload(hero_records)
        # Preserve cached portrait URLs from an existing catalog.json to avoid unnecessary detail calls.
        existing_sq: Dict[int, str] = {}
        existing_chead: Dict[int, str] = {}
        existing_sqbig: Dict[int, str] = {}
        existing_cat = Path(catalog_dir) / "catalog.json"
        if existing_cat.exists():
            try:
                prev_payload = json.loads(existing_cat.read_text(encoding="utf-8"))
                for ph in prev_payload.get("heroes") or ():
                    if ph.get("hero_id") is not None:
                        hid_p = int(ph["hero_id"])
                        if ph.get("squarehead_url"):
                            existing_sq[hid_p] = str(ph["squarehead_url"])
                        if ph.get("community_head_url"):
                            existing_chead[hid_p] = str(ph["community_head_url"])
                        if ph.get("squareheadbig_url"):
                            existing_sqbig[hid_p] = str(ph["squareheadbig_url"])
            except Exception:
                pass
        if existing_sq or existing_chead or existing_sqbig:
            heroes = [
                HeroEntry(
                    h.hero_id,
                    h.name,
                    h.safe_name,
                    h.head_url,
                    h.squarehead_url or existing_sq.get(h.hero_id),
                    h.community_head_url or existing_chead.get(h.hero_id),
                    h.squareheadbig_url or existing_sqbig.get(h.hero_id),
                )
                for h in heroes
            ]
        sq_errors: Dict[int, str] = {}
        if heroes and any(h.squarehead_url is None for h in heroes):
            enriched: List[HeroEntry] = []
            fetched_calls = 0
            for h in heroes:
                if h.squarehead_url is not None:
                    enriched.append(h)
                    continue
                if fetched_calls > 0 and detail_delay_s > 0:
                    sleep_fn(detail_delay_s)
                fetched_calls += 1
                sq_url, chead_url, sqbig_url, err = _fetch_hero_portrait_urls(
                    sess,
                    base_url,
                    h.hero_id,
                    max_attempts=detail_retries,
                    sleep_fn=sleep_fn,
                )
                if sq_url:
                    enriched.append(
                        HeroEntry(
                            h.hero_id,
                            h.name,
                            h.safe_name,
                            h.head_url,
                            sq_url,
                            h.community_head_url or chead_url,
                            h.squareheadbig_url or sqbig_url,
                        )
                    )
                else:
                    sq_errors[h.hero_id] = err or "unavailable"
                    enriched.append(
                        HeroEntry(
                            h.hero_id,
                            h.name,
                            h.safe_name,
                            h.head_url,
                            h.squarehead_url,
                            h.community_head_url or chead_url,
                            h.squareheadbig_url or sqbig_url,
                        )
                    )
            heroes = enriched
        equipment = parse_equipment_payload(equip_records)
        spells = parse_spells_payload(spell_records)
        emblems = parse_emblems_payload(emblem_records)

        if not heroes or not equipment:
            raise RuntimeError(
                f"Refusing to overwrite catalog.json with empty API reply "
                f"(heroes={len(heroes)}, equipment={len(equipment)})"
            )

        catalog_path = Path(catalog_dir)
        catalog_path.mkdir(parents=True, exist_ok=True)
        catalog_payload = {
            "synced_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source": base_url,
            "counts": {
                "heroes": len(heroes),
                "equipment": len(equipment),
                "spells": len(spells),
                "emblems": len(emblems),
            },
            "heroes": [asdict(h) for h in heroes],
            "equipment": [asdict(e) for e in equipment],
            "spells": [asdict(s) for s in spells],
            "emblems": [asdict(e) for e in emblems],
        }
        out_file = catalog_path / "catalog.json"
        tmp_cat = out_file.with_name(".catalog.json.tmp")
        tmp_cat.write_text(
            json.dumps(catalog_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp_cat, out_file)

        icon_stats: Dict[str, Any] = {"downloaded": 0, "skipped": 0, "failed": 0}
        failed_sq_slugs: Dict[str, str] = {}
        assets_root = Path(assets_dir)
        if download_icons:
            jobs: List[Tuple[str, Path]] = []
            for h in heroes:
                if h.head_url:
                    jobs.append((h.head_url, assets_root / "heroes" / f"{h.safe_name}.png"))
                if h.squarehead_url:
                    jobs.append((h.squarehead_url, assets_root / "heroes_square" / f"{h.safe_name}.png"))
                if h.community_head_url:
                    jobs.append((h.community_head_url, assets_root / "heroes_chead" / f"{h.safe_name}.png"))
                if h.squareheadbig_url:
                    jobs.append((h.squareheadbig_url, assets_root / "heroes_sqbig" / f"{h.safe_name}.png"))
            for item in equipment:
                if item.icon_url:
                    jobs.append((item.icon_url, assets_root / "items" / f"{item.equip_id}.png"))
            for sp in spells:
                if sp.icon_url:
                    jobs.append((sp.icon_url, assets_root / "spells" / f"{sp.skill_id}.png"))
            for em in emblems:
                if em.icon_url:
                    jobs.append((em.icon_url, assets_root / "emblems" / f"{em.skill_id}.png"))

            tls = threading.local()
            sample_errors: List[str] = []

            def _worker_session() -> requests.Session:
                if session is not None:
                    return session
                ws = getattr(tls, "session", None)
                if ws is None:
                    ws = requests.Session()
                    ws.headers["User-Agent"] = USER_AGENT
                    tls.session = ws
                return ws

            def _run(job: Tuple[str, Path]) -> Tuple[str, Optional[str], Path]:
                url, dest = job
                try:
                    return (_download_one(_worker_session(), url, dest, skip_existing=skip_existing), None, dest)
                except Exception as exc:
                    return ("failed", f"{dest.name}: {type(exc).__name__}: {exc}", dest)

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                for outcome, err, dest in pool.map(_run, jobs):
                    icon_stats[outcome] += 1
                    if err:
                        if dest.parent.name == "heroes_square":
                            failed_sq_slugs[dest.stem] = err
                        if len(sample_errors) < 5:
                            sample_errors.append(err)
            if sample_errors:
                icon_stats["sample_errors"] = sample_errors

        missing_sq_details: List[Dict[str, object]] = []
        present_sq = 0
        for h in heroes:
            if not h.squarehead_url:
                missing_sq_details.append(
                    {"hero_id": h.hero_id, "name": h.name, "reason": sq_errors.get(h.hero_id, "missing_url")}
                )
            elif download_icons:
                sq_path = assets_root / "heroes_square" / f"{h.safe_name}.png"
                if sq_path.exists() and sq_path.stat().st_size > 0:
                    present_sq += 1
                else:
                    missing_sq_details.append(
                        {
                            "hero_id": h.hero_id,
                            "name": h.name,
                            "reason": failed_sq_slugs.get(h.safe_name, "download_failed"),
                        }
                    )
            else:
                present_sq += 1

        missing_sq_names = [str(item["name"]) for item in missing_sq_details]
        partial = bool(missing_sq_details or icon_stats["failed"] > 0)

        return {
            "catalog_file": str(out_file),
            "counts": catalog_payload["counts"],
            "icons": icon_stats,
            "square_portraits": {
                "total": len(heroes),
                "with_url": sum(1 for h in heroes if h.squarehead_url),
                "available": present_sq,
                "missing_count": len(missing_sq_details),
                "missing": missing_sq_names,
                "missing_details": missing_sq_details,
            },
            "partial": partial,
        }
    finally:
        if own_session:
            sess.close()
