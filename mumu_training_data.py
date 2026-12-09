"""Export and load anonymized match observations for offline self-play."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from random import Random

from mumu_auction_sim import CLUE_STAGES, ClueLot, ClueOffer, MatchSample, read_samples
from mumu_bid_windows import MarketOffer
from mumu_box_value import GRADES
from mumu_catalog_box import Layout, Slot, layouts_from_audit, read_layouts
from mumu_clue_sim import CATEGORIES, METRICS, REVEALS, SELECTORS, ClueRule


SCALARS = (
    "value", "rounds", "opening", "winner_cost", "winner_net", "my_delta", "rush_fee",
    "ordinary_price", "rush_seat", "free_offers", "free_picks", "own_final_bid", "recorded_entry_fee",
)
RULE_TERMS = frozenset((*CATEGORIES, *GRADES, *REVEALS, *METRICS.values(), *SELECTORS,
                       "组合", "全箱", "全部", "占格数"))
ROOMS = {"大众场": "public", "新贵场": "elite", "富豪场": "royal"}
ROLE_TERMS = ("通用角色", "佩洛伊斯", "挽昼", "雷米", "艾莲", "赛维里安", "菲欧妮",
              "叶瞬光", "南宫羽", "妮可", "丽娜", "布林格", "格莉丝")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def as_tuple(value):
    return tuple(map(as_tuple, value)) if isinstance(value, list) else value


def allowed_terms(value):
    if isinstance(value, dict):
        return all(allowed_terms(element) for element in value.values())
    if isinstance(value, (tuple, list)):
        return all(allowed_terms(element) for element in value)
    return value is None or type(value) in (bool, int, float) or value in RULE_TERMS


def safe_rule(rule: ClueRule | None) -> dict | None:
    if rule is None:
        return None
    data = asdict(rule)
    return data if allowed_terms(data) else None


def load_rule(data: dict | None) -> ClueRule | None:
    if data is None:
        return None
    if not allowed_terms(data):
        raise ValueError("Unrecognized fields in anonymized clue rule")
    return ClueRule(**{key: as_tuple(value) for key, value in data.items()})


def export_rows(room, samples, layouts, roles):
    combined = [sample for sample in samples if sample.id in layouts and layouts[sample.id].value == sample.value]
    Random(41).shuffle(combined)
    for n, sample in enumerate(combined, 1):
        identifier = f"{ROOMS[room]}-{n:04d}"
        role = roles.get(sample.id)
        layout = layouts[sample.id]
        yield {
            "id": identifier,
            "role": role if role in ROLE_TERMS else None,
            "sample": {
                **{key: getattr(sample, key) for key in SCALARS},
                "rival_bids": sample.rival_bids,
                "phase_trace": [(turn, phase) for turn, phase in sample.phase_trace if phase in CLUE_STAGES],
                "clue_offers": [{"round": card.round, "slot": card.slot, "tier": card.tier,
                                 "rule": safe_rule(card.rule)} for card in sample.clue_offers],
                "public_clues": [(turn, data) for turn, rule in sample.public_clues
                                 if (data := safe_rule(rule)) is not None],
                "clue_lots": [{
                    "round": lot.round, "slot": lot.slot, "opening": lot.opening,
                    "observed_bids": lot.observed_bids, "rule": safe_rule(lot.rule),
                    "rival_bids_by_seat": lot.rival_bids_by_seat, "panel_rule": safe_rule(lot.panel_rule),
                    "rival_bid_timing": lot.rival_bid_timing, "opening_visibility": lot.opening_visibility,
                } for lot in sample.clue_lots],
                "market_offers": None if sample.market_offers is None else [
                    {"seconds": round(offer.seconds, 2), "seat": offer.seat, "price": offer.price,
                     "seconds_left": offer.seconds_left} for offer in sample.market_offers],
            },
            "slots": [{
                "top": slot.top, "left": slot.left, "width": slot.width, "height": slot.height,
                "rarity": slot.rarity if slot.rarity in GRADES else None,
                "category": slot.category if slot.category in CATEGORIES else None,
            } for slot in layout.slots],
        }


def load_training_data(path: Path, room: str) -> tuple[list[MatchSample], list[Layout], dict[str, str]]:
    dataset = read_json(path)
    if dataset.get("schema") != 1 or dataset.get("room") != room:
        raise ValueError("Dataset schema or room does not match the simulation rules")
    samples, layouts, roles = [], [], {}
    used = set()
    for row in dataset["matches"]:
        name, data = row["id"], row["sample"]
        if name in used:
            raise ValueError("Duplicate anonymous match ID")
        used.add(name)
        samples.append(MatchSample(
            id=name,
            **{key: data[key] for key in SCALARS},
            rival_bids=tuple(data["rival_bids"]),
            phase_trace=as_tuple(data["phase_trace"]),
            clue_offers=tuple(ClueOffer(**{**card, "rule": load_rule(card["rule"])}) for card in data["clue_offers"]),
            public_clues=tuple((turn, load_rule(rule)) for turn, rule in data["public_clues"]),
            clue_lots=tuple(ClueLot(**{
                **{key: as_tuple(value) for key, value in lot.items()},
                "rule": load_rule(lot["rule"]), "panel_rule": load_rule(lot["panel_rule"]),
            }) for lot in data["clue_lots"]),
            market_offers=None if data["market_offers"] is None else
            tuple(MarketOffer(**offer) for offer in data["market_offers"]),
        ))
        layouts.append(Layout(name, data["value"], tuple(Slot(**slot) for slot in row["slots"])))
        if row.get("role") in ROLE_TERMS:
            roles[name] = row["role"]
    return samples, layouts, roles


def export(folders: list[Path], audits: list[Path], terms: Path, output: Path) -> int:
    info = read_json(terms)
    room = info["room"]
    layouts = {}
    for audit in audits:
        for layout in read_layouts(audit):
            layouts[layout.recording] = layout
    for folder in folders:
        cache_path = folder / ".settlement-audit-cache.json"
        if cache_path.is_file():
            cached = read_json(cache_path)
            entries = [entry["value"] for entry in cached["entries"].values() if entry.get("value")]
            for layout in layouts_from_audit({"data_folder": folder.name, "matches": entries}):
                layouts[layout.recording] = layout
    samples = read_samples(folders, room=room, bid_step=info["bid_step"], default_opening=info["final_opening"],
                           max_clue_increment=None, final_attempts=info.get("bid_attempts", 5))
    sources = {folder.name: folder for folder in folders}
    roles = {}
    for sample in samples:
        if sample.id in layouts:
            directory, match = sample.id.split("/", 1)
            roles[sample.id] = read_json(sources[directory] / match / "summary.json").get("lobby_role")
    matches = list(export_rows(room, samples, layouts, roles))
    if len(matches) < 4:
        raise ValueError("至少四局需要同时有结构化观测和可核对的结算盘面")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"schema": 1, "room": room, "matches": matches},
                                 ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
                      encoding="utf-8")
    return len(matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", action="append", type=Path, required=True, help="本地私有对局目录")
    parser.add_argument("--audit", action="append", type=Path, default=[], help="本地结算盘面审计报告")
    parser.add_argument("--room-prices", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print("导出匿名结构化对局", export(args.data, args.audit, args.room_prices, args.output))


if __name__ == "__main__":
    main()
