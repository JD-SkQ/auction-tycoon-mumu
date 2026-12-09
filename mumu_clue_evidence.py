"""Audit numeric clues before bidding against independent frames and settlement evidence."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from math import ceil, floor, isfinite
from pathlib import Path
from statistics import fmean

from mumu_box_value import COMPOUND_SCOPE, GRADES, PER_CELL_VALUE
from mumu_catalog_box import Layout, Slot, compatible_items, feasible_group_prices
from mumu_clue_sim import ALL, RecordedClues


def quote_prefix(events):
    for index,event in enumerate(events):
        note = event.get("model_bid") or {}
        if (event.get("phase") == "最终拍卖" and note.get("status") == "模型出价建议"
                and type(note.get("estimate")) is int and note.get("attempts_before") == 5):
            return events[:index],event
    return None


def read_numbers(events):
    all_rows, distinct_frames = RecordedClues(), RecordedClues()
    frames = set()
    repeated = 0
    for event in events:
        if event.get("phase") == "最终拍卖" or "tab" in event:
            continue
        trial = event.get("experiment") or {}
        token = event.get("video_frame")
        identity = (("frame",token) if type(token) is int else ("time",event["seconds"]),
                    trial.get("slot") if trial else None)
        clean = {key:value for key,value in event.items() if key not in ("history", "totals_table")}
        all_rows.observe(clean)
        if identity in frames:
            repeated += 1
            continue
        frames.add(identity)
        distinct_frames.observe(clean)
    return set(all_rows.confirmed_numbers()),set(distinct_frames.confirmed_numbers()),repeated


def independent_items(layout, scope):
    items = layout.get("items", ())
    if not items or layout.get("assigned_cells") != layout.get("occupied_cells"):
        return None
    if scope == ALL:
        return items
    if scope and scope[0] == "占格数":
        return [piece for piece in items if piece["width"]*piece["height"] == scope[1]]
    if scope and scope[0] == "品质" and all(piece.get("rarity") in GRADES and not piece.get("rarity_source") for piece in items):
        return [piece for piece in items if piece["rarity"] == scope[1]]
    if scope and scope[0] == "品类" and all(piece.get("category") and piece.get("category_source") for piece in items):
        return [piece for piece in items if piece["category"] == scope[1]]
    if scope and scope[0] == COMPOUND_SCOPE and scope[1]:
        groups = [independent_items(layout, part) for part in scope[1]]
        if all(group is not None for group in groups):
            members = set.intersection(*({id(piece) for piece in group} for group in groups))
            return [piece for piece in items if id(piece) in members]
    return None


def check_value(scope, metric, number, box, layout):
    items = independent_items(layout,scope)
    exact = None
    if scope == ALL and metric == "总价值":
        exact = box
    elif items is not None:
        sizes = [piece["width"]*piece["height"] for piece in items]
        if metric == "总件数":
            exact = len(sizes)
        elif metric == "总占格数":
            exact = sum(sizes)
        elif metric == "平均单件占格数" and sizes:
            exact = fmean(sizes)
        elif metric == "平均单件价值" and scope == ALL and sizes:
            exact = box/len(sizes)
        elif metric == PER_CELL_VALUE and scope == ALL and sizes:
            exact = box/sum(sizes)
        elif metric == "最高品质" and items and all(piece.get("rarity") in GRADES and not piece.get("rarity_source") for piece in items):
            exact = max((piece["rarity"] for piece in items),key=GRADES.index)
        elif not items and metric == "总价值":
            exact = 0
    if exact is not None:
        return check_exact_number(metric, number, exact)
    if "价值" in metric and isinstance(number,(int,float)):
        return {"状态":"仅通过整箱总价上界" if 0 <= number <= box else "超出结算上界","上界":box}
    return {"状态":"待独立结算证据"}


def check_exact_number(metric, number, exact):
    tolerance = .5 if metric.startswith("平均") and type(number) is int else .011
    matches = (abs(number - exact) <= tolerance if isinstance(number, (int, float)) and isinstance(exact, (int, float))
               else number == exact)
    return {"状态": "独立结算吻合" if matches else "与独立结算不符", "独立结算值": exact}


def catalog_group(layout: dict, scope, box: int, catalog: dict):
    """Return possible subtotals from settlement geometry, never from the tested clue."""
    if (items := independent_items(layout, scope)) is None:
        return None
    selected = {id(piece) for piece in items}
    slots = []
    group = []
    for piece in layout["items"]:
        grade = piece.get("rarity")
        slot = Slot(piece["top"], piece["left"], piece["width"], piece["height"],
                    grade if grade in GRADES and not piece.get("rarity_source") else None)
        slots.append(slot)
        if id(piece) in selected:
            group.append(slot)
    if len({(slot.top, slot.left) for slot in slots}) != len(slots):
        return None
    return feasible_group_prices(Layout("结算盘面", box, tuple(slots)), catalog, frozenset(group)), group


def check_catalog_group(result, metric: str, number: int | float) -> dict:
    if result is None:
        return {"状态":"结算盘面不足以确定分组"}
    prices, group = result
    if prices is None:
        return {"状态":"图鉴价格与整箱结算无法配平"}
    divisor = 1
    tolerance = 0.
    if metric != "总价值":
        divisor = len(group) if metric == "平均单件价值" else sum(slot.width*slot.height for slot in group)
        tolerance = .5 if type(number) is int else .011
    if divisor == 0 or not isfinite(number):
        return {"状态":"没有可比较的分组平均价"}
    low = ceil((number-tolerance)*divisor-1e-8)
    high = floor((number+tolerance)*divisor+1e-8)
    minimum, maximum = prices.bounds
    return {"状态":"图鉴约束下可兼容" if prices.intersects(low, high) else "图鉴约束下不匹配",
            "分组项数":len(group), "分组总价最小值":minimum, "分组总价最大值":maximum,
            "线索对应分组总价区间":[low, high] if low <= high else None}


def partial_category_bounds(layout: dict, category: str, box: int, catalog: dict) -> dict | None:
    """Bound a category using known and unknown item labels without inferring their actual membership."""
    items = independent_items(layout, ALL)
    if items is None:
        return None
    choices, slots = [], []
    for piece in items:
        grade, seen_category = piece.get("rarity"), piece.get("category")
        slot = Slot(piece["top"], piece["left"], piece["width"], piece["height"],
                    grade if grade in GRADES and not piece.get("rarity_source") else None,
                    seen_category if piece.get("category_source") else None)
        options = compatible_items(slot, catalog.get((slot.width, slot.height), ()))
        if not options:
            return None
        slots.append(slot)
        choices.append(options)
    if len({(s.top, s.left) for s in slots}) != len(slots):
        return None
    if feasible_group_prices(Layout("部分品类可见", box, tuple(slots)), catalog, frozenset()) is None:
        return None

    subtotal_min = subtotal_max = other_min = other_max = 0
    count_min = count_max = cells_min = cells_max = 0
    per_item, per_cell = [], []
    for slot, options in zip(slots, choices, strict=True):
        inner = [item.price for item in options if item.category == category]
        outer = [item.price for item in options if item.category != category]
        area = slot.width * slot.height
        if inner:
            count_max += 1
            cells_max += area
            subtotal_max += max(inner)
            per_item.extend(inner)
            per_cell.extend(price/area for price in inner)
            if not outer:
                count_min += 1
                cells_min += area
                subtotal_min += min(inner)
        if outer:
            other_max += max(outer)
            if not inner:
                other_min += min(outer)

    low, high = max(subtotal_min, box-other_max), min(subtotal_max, box-other_min)
    values = {"总价值":(low, high)}
    for metric, places, smallest, largest in (("平均单件价值", per_item, count_min, count_max),
                                               (PER_CELL_VALUE, per_cell, cells_min, cells_max)):
        if places:
            values[metric] = (max(min(places), low/largest), min(max(places), high/max(1, smallest)))
    return {"分组项数范围":[count_min, count_max], "读数可行范围":values}


def check_partial_category(bounds: dict | None, metric: str, number: int | float) -> dict:
    if bounds is None:
        return {"状态":"图鉴或结算盘面不足以约束品类"}
    if (band := bounds["读数可行范围"].get(metric)) is None:
        return {"状态":"没有可比较的品类平均价"}
    tolerance = (.5 if type(number) is int else .011) if metric != "总价值" else 0.
    matched = band[0]-tolerance <= number <= band[1]+tolerance
    return {"状态":"部分品类可见时通过价格界限" if matched else "部分品类可见时超出价格界限",
            "分组项数范围":bounds["分组项数范围"], "数值下界":round(band[0], 4), "数值上界":round(band[1], 4)}


def main():
    from mumu_clue_observer import audit_settlements
    from mumu_live_batch import read_journal

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--from-round",type=int,default=144)
    parser.add_argument("--last",type=int,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if not 1 <= args.from_round <= args.last:
        parser.error("局号范围无效")
    layouts={row["match"]:row for row in audit_settlements(args.data)["matches"]}
    per_match=[]
    counts=Counter()
    for finished in read_journal(args.data/"batch.jsonl"):
        if finished["event"] != "完成一局" or not args.from_round <= finished["count"] <= args.last:
            continue
        name=finished["folder"]
        sample=quote_prefix(read_journal(args.data/name/"events.jsonl"))
        if sample is None:
            counts["无可核对首笔估价"]+=1
            continue
        events,quote=sample
        original,confirmed,repeated=read_numbers(events)
        checks=[]
        for scope,metric,number in sorted(confirmed,key=str):
            proof=check_value(scope,metric,number,finished["settlement"]["box_value"],layouts.get(name,{}))
            counts[proof["状态"]]+=1
            checks.append({"范围":scope,"指标":metric,"数值":number,**proof})
        per_match.append({"对局":name,"首笔时点":quote["seconds"],"录像帧":quote.get("video_frame"),
                          "同帧重复日志":repeated,"去重改变已确认线索":original!=confirmed,"核对":checks})
    report={"范围":[args.from_round,args.last],"可核对首笔估价局数":len(per_match),
            "同帧重复日志":sum(row["同帧重复日志"] for row in per_match),
            "去重改变已确认线索的局数":sum(row["去重改变已确认线索"] for row in per_match),
            "证据统计":dict(counts),"逐局":per_match}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="逐局"},ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
