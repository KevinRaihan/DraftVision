from draftvision.catalog.sync import (
    parse_emblems_payload,
    parse_equipment_payload,
    parse_heroes_payload,
    parse_spells_payload,
)


def test_parse_equipment_builds_dag_and_classifies_tiers_and_boots():
    records = [
        {"data": {"equipid": 1001, "equipname": "Leather Jerkin", "equiptype": "2", "equiptypename": "Defense", "targetequipid": "2206", "equipicon": "https://img/1001.png"}},
        {"data": {"equipid": 2206, "equipname": "Steel Legplates", "equiptype": "2", "equiptypename": "Defense", "targetequipid": "2207;3212", "equipicon": "https://img/2206.png"}},
        {"data": {"equipid": 2207, "equipname": "Dominance Ice", "equiptype": "2", "equiptypename": "Defense", "targetequipid": "", "equipicon": "https://img/2207.png"}},
        {"data": {"equipid": 3212, "equipname": "Blade Armor", "equiptype": "2", "equiptypename": "Defense", "targetequipid": "", "equipicon": "https://img/3212.png"}},
        {"data": {"equipid": 3573, "equipname": "Demon Boots - Favor", "equiptype": "5", "equiptypename": "Roam", "targetequipid": "", "equipicon": "https://img/3573.png"}},
        {"data": {"equipid": 3601, "equipname": "Tough Boots - Ice", "equiptype": "4", "equiptypename": "Jungle", "targetequipid": "", "equipicon": "https://img/3601.png"}},
    ]
    items = {e.equip_id: e for e in parse_equipment_payload(records)}
    assert items[1001].tier == 1 and items[1001].builds_into == (2206,)
    assert items[2206].tier == 2 and items[2206].components == (1001,) and items[2206].builds_into == (2207, 3212)
    assert items[2207].tier == 3 and items[2207].category == "core" and items[2207].components == (2206,)
    assert items[3573].category == "roam_boot" and items[3573].tier == 3
    assert items[3601].category == "jungle_boot" and items[3601].tier == 3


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
