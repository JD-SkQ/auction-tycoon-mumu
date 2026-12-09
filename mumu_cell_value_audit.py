"""Replay pre-bid value clues against the catalog's price increments."""

from __future__ import annotations

import argparse
from math import gcd
from pathlib import Path

from mumu_box_value import CATALOG_PATH, GRADES, cell_average_price_candidates, read_catalog
from mumu_clue_sim import RecordedClues
from mumu_elite_match_review import save
from mumu_elite_rollout import verified_room_rounds
from mumu_live_batch import read_journal


def before_bidding(events: list[dict], unit: int) -> dict | None:
    clues = RecordedClues()
    first = None
    visible = set()
    for event in events:
        if "tab" in event or event.get("model_clue"):
            continue
        if event.get("phase") == "最终拍卖":
            break
        clues.observe(event)
        cells = {(v["row"], v["column"]) for v in event.get("cells", ())
                 if v.get("outline") or v.get("rarity") in GRADES or v.get("category_icon")}
        if len(cells) > len(visible):
            visible = cells
        if first is None and (word := clues.confirmed_cell_value_text()):
            first = {"读数":word, "确认时间":event["seconds"], "截图":event.get("image"),
                     "仅用均价和图鉴的候选":cell_average_price_candidates(word, unit)}
    if first is None:
        return None
    reading = clues.confirmed_cell_value_text()
    if reading != first["读数"]:
        return {**first, "终拍前仍确认":False}
    first["终拍前仍确认"] = True
    first["终拍前最多同帧可见格数"] = len(visible)
    first["按可见格数再筛选的候选"] = cell_average_price_candidates(reading, unit, minimum_cells=max(1, len(visible)))
    return first


def replay(folders: tuple[Path, ...]) -> dict:
    catalog = read_catalog(CATALOG_PATH)
    unit = gcd(*(item.price for items in catalog.values() for item in items))
    paths = {folder.name: folder for folder in folders}
    recorded_rooms = {f"{folder.name}/{row['folder']}":row.get("room") for folder in folders
                      for row in read_journal(folder/"batch.jsonl") if row.get("event") == "完成一局"}
    cases = []
    counts = {}
    for room in ("大众场", "新贵场", "富豪场"):
        past_values = []
        for match in verified_room_rounds(folders, room):
            if (match.summary.get("room") or recorded_rooms.get(match.key)) != room:
                continue
            truth = (match.summary.get("settlement") or {}).get("box_value")
            if type(truth) is not int or truth <= 0:
                continue
            earlier = tuple(past_values)
            past_values.append(truth)
            if match.summary.get("recording_continuation"):
                continue
            folder, key = match.key.split("/", 1)
            evidence = before_bidding(read_journal(paths[folder]/key/"events.jsonl"), unit)
            if evidence is None:
                continue
            amounts = [price for _, price in evidence["仅用均价和图鉴的候选"]]
            cases.append({"场次":room,"对局":match.key, **evidence, "此前已核实箱价":len(earlier),
                          "此前箱价不满足图鉴价格单位":[value for value in earlier if value%unit],
                          "结算总价":truth,"盲算是否包含真值":truth in amounts})
        counts[room] = len(past_values)
    return {"图鉴价格最小公用单位":unit,"盘口已核实整箱总价局数":counts,
            "口径":"每格均价来自终拍前已确认线索。只用读数舍入、盘面120格与图鉴价格单位枚举；"
                   "可见格数筛选单列，结算只用来验算。", "样本":cases}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    answer = replay(tuple(folder.resolve() for folder in args.data))
    save(args.output, answer)
    print(f"每格均价可回放场数 {len(answer['样本'])}")
