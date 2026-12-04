from pathlib import Path
import pytest

from draftvision.catalog.sync import (
    _download_one,
    parse_emblems_payload,
    parse_equipment_payload,
    parse_heroes_payload,
    parse_spells_payload,
)


def test_parse_equipment_builds_dag_boot_blessing_edges_and_tiers():
    records = [
        {"data": {"equipid": 1001, "equipname": "Leather Jerkin", "equiptype": "2", "equiptypename": "Defense", "targetequipid": "2206", "equipicon": "https://img/1001.png"}},
        {"data": {"equipid": 2206, "equipname": "Steel Legplates", "equiptype": "2", "equiptypename": "Defense", "targetequipid": "2207;3212", "equipicon": "https://img/2206.png"}},
        {"data": {"equipid": 2207, "equipname": "Dominance Ice", "equiptype": "2", "equiptypename": "Defense", "targetequipid": "", "equipicon": "https://img/2207.png"}},
        {"data": {"equipid": 3212, "equipname": "Blade Armor", "equiptype": "2", "equiptypename": "Defense", "targetequipid": "", "equipicon": "https://img/3212.png"}},
        {"data": {"equipid": 1301, "equipname": "Boots", "equiptype": "3", "equiptypename": "Movement", "targetequipid": "2301;2306", "equipicon": "https://img/1301.png"}},
        {"data": {"equipid": 2301, "equipname": "Warrior Boots", "equiptype": "3", "equiptypename": "Movement", "targetequipid": "", "equipicon": "https://img/2301.png"}},
        {"data": {"equipid": 2306, "equipname": "Rapid Boots", "equiptype": "3", "equiptypename": "Movement", "targetequipid": "", "equipicon": "https://img/2306.png"}},
        {"data": {"equipid": 1511, "equipname": "Roaming Boots - Conceal", "equiptype": "5", "equiptypename": "Roam", "targetequipid": "3511;3561", "equipicon": "https://img/1511.png"}},
        {"data": {"equipid": 3511, "equipname": "Warrior Boots - Conceal", "equiptype": "5", "equiptypename": "Roam", "targetequipid": "", "equipicon": "https://img/3511.png"}},
        {"data": {"equipid": 3411, "equipname": "Ice Hunter's Warrior Boots", "equiptype": "4", "equiptypename": "Jungle", "targetequipid": "", "equipicon": "https://img/3411.png"}},
        {"data": {"equipid": 3561, "equipname": "Rapid Boots- Conceal", "equiptype": "5", "equiptypename": "Roam", "targetequipid": "", "equipicon": "https://img/3561.png"}},
    ]
    items = {e.equip_id: e for e in parse_equipment_payload(records)}
    assert items[1001].tier == 1 and items[1001].builds_into == (2206,)
    assert items[2206].tier == 2 and items[2206].components == (1001,) and items[2206].builds_into == (2207, 3212)
    assert items[2207].tier == 3 and items[2207].category == "core" and items[2207].components == (2206,)

    # Tier-1 Boots (1301) builds into Roaming/Jungle T1 blessed boots (1511), which build into T2 blessed boots (3511).
    assert items[1301].tier == 1 and 1511 in items[1301].builds_into
    assert items[1511].category == "roam_boot" and 1301 in items[1511].components
    assert items[2301].tier == 2 and 3511 in items[2301].builds_into and 3411 in items[2301].builds_into
    assert items[3511].tier == 3 and 2301 in items[3511].components and 1511 in items[3511].components
    assert items[3411].tier == 3 and 2301 in items[3411].components
    # Handles Rone Arena's missing-space typo "Rapid Boots- Conceal"
    assert 3561 in items[2306].builds_into


def test_download_one_checks_content_type_and_writes_atomically(tmp_path: Path):
    class _Resp:
        def __init__(self, ctype: str, content: bytes):
            self.headers = {"Content-Type": ctype}
            self.content = content

        def raise_for_status(self):
            pass

    class _Sess:
        def __init__(self, resp):
            self._resp = resp

        def get(self, url, timeout=30):
            return self._resp

    dest = tmp_path / "icon.png"
    with pytest.raises(ValueError, match="Non-image"):
        _download_one(_Sess(_Resp("text/html", b"<html>403</html>")), "https://x/a.png", dest, skip_existing=True)
    # HTML error page falsely served as image/png must also be rejected.
    with pytest.raises(ValueError, match="not a valid image"):
        _download_one(_Sess(_Resp("image/png", b"<html>502</html>")), "https://x/a.png", dest, skip_existing=True)
    assert not dest.exists()

    outcome = _download_one(_Sess(_Resp("image/png", b"\x89PNG\r\n\x1a\n")), "https://x/a.png", dest, skip_existing=True)
    assert outcome == "downloaded" and dest.read_bytes() == b"\x89PNG\r\n\x1a\n"
    assert list(tmp_path.glob("*.tmp")) == []


def test_parse_heroes_spells_and_emblems_payloads():
    heroes = parse_heroes_payload([
        {"data": {"hero_id": 17, "hero": {"data": {"name": "Yi Sun-shin", "head": "https://img/yss.png"}}}},
    ])
    assert len(heroes) == 1
    assert heroes[0].safe_name == "yi_sun_shin"

    spells = parse_spells_payload([
        {"data": {"__data": {"skillid": 20100, "skillname": "Flicker", "skillicon": "https://img/flicker.png", "skilldesc": "Blink"}}},
    ])
    assert len(spells) == 1 and spells[0].base_cd_s == 120.0

    emblems = parse_emblems_payload([
        {"data": {"giftid": 2, "gifttiers": 2, "emblemskill": {"skillid": 61110, "skillname": "Pull Yourself Together", "skillicon": "https://img/pyt.png", "skilldesc": "CD reduction"}}},
    ])
    assert len(emblems) == 1 and emblems[0].skill_id == 61110 and emblems[0].gift_tiers == 2


def test_t0140_sync_catalog_fetches_and_downloads_hero_squarehead(tmp_path: Path):
    """sync_catalog fetches hero squarehead URLs from /api/heroes/{id} and saves to assets/heroes_square/ (T-0140)."""
    import json
    from draftvision.catalog.sync import sync_catalog

    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32

    class _Resp:
        def __init__(self, payload=None, content=None, ctype="application/json"):
            self._payload = payload
            self.content = content or b""
            self.headers = {"Content-Type": ctype}
            self.status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return self._payload

    class _Sess:
        headers = {}

        def get(self, url, params=None, timeout=30):
            if url.endswith("/api/heroes"):
                return _Resp({"data": {"records": [{"data": {"hero_id": 43, "hero": {"data": {"name": "Irithel", "head": "https://img/head_43.png"}}}}]}})
            if url.endswith("/api/heroes/43"):
                return _Resp({"data": {"records": [{"data": {"head": "https://img/sq_43.png", "hero": {"data": {"squarehead": "https://img/sq_43.png"}}}}]}})
            if url.endswith("/api/academy/equipment/expanded"):
                return _Resp({"data": {"records": [{"data": {"equipid": 1301, "equipname": "Boots", "equiptype": "3", "equiptypename": "Movement", "targetequipid": "", "equipicon": "https://img/1301.png"}}]}})
            if url.endswith("/api/academy/spells"):
                return _Resp({"data": {"records": []}})
            if url.endswith("/api/academy/emblems"):
                return _Resp({"data": {"records": []}})
            return _Resp(content=png_bytes, ctype="image/png")

    cat_dir = tmp_path / "catalog"
    assets_dir = tmp_path / "assets"
    summary = sync_catalog(cat_dir, assets_dir, session=_Sess(), max_workers=2)
    assert summary["counts"]["heroes"] == 1
    assert (assets_dir / "heroes" / "irithel.png").exists()
    assert (assets_dir / "heroes_square" / "irithel.png").exists()
    saved = json.loads((cat_dir / "catalog.json").read_text())
    assert saved["heroes"][0]["squarehead_url"] == "https://img/sq_43.png"
