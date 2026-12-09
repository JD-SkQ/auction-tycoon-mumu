"""Replay clue text and compare readable numbers with independently settled boards."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations
import json
from pathlib import Path

from mumu_box_value import CATALOG_PATH, complete_settlement, read_catalog
from mumu_clue_evidence import catalog_group, check_value, independent_items, partial_category_bounds
from mumu_clue_sim import ALL, ClueRule, RecordedClues, effect, public_clue_reads


def read_tapes(folders, room=None):
    for folder in folders:
        for path in sorted(folder.glob("第*局-第*次/summary.json")):
            events_path = path.with_name("events.jsonl")
            try:
                summary = json.loads(path.read_text(encoding="utf-8"))
                if (room is not None and summary.get("room") != room
                        or not complete_settlement(summary.get("settlement") or {})):
                    continue
                events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
            except (OSError, ValueError):
                continue
            yield f"{folder.name}/{path.parent.name}", summary, events


def before_final(events):
    memory = RecordedClues()
    for event in events:
        if event.get("phase") == "最终拍卖":
            break
        # The live script keeps the existing-clue panel closed during play.
        if "tab" not in event and not event.get("model_clue"):
            memory.observe(event)
    return memory


def frame_identity(event):
    for field in ("video_frame", "capture_ns", "seconds"):
        if type(event.get(field)) in (int, float):
            return field, event[field]
    return None


def clue_frame(event, identity):
    field, value = identity
    return {field: value, "截图": event.get("image")}


def confirmed_cards(events):
    """Take the first full offer backed by two independent sightings."""
    from mumu_auction_sim import AUCTION_CARD_LABELS
    from mumu_generic_selfplay import clue_rule_identity

    buttons = {"线索购买": {"免费", "购买"}, "线索拍卖": AUCTION_CARD_LABELS}
    snapshots = defaultdict(dict)
    for event in events:
        phase, turn = event.get("phase"), event.get("round")
        if phase == "最终拍卖":
            break
        if (phase not in buttons or type(turn) is not int or not 1 <= turn <= 4 or "tab" in event
                or event.get("action") or event.get("model_clue") or (frame := frame_identity(event)) is None):
            continue
        cards = {}
        for card in event.get("clues", ()):
            clue = card.get("clue") or {}
            if card.get("button") in buttons[phase] and (rule := ClueRule.read(clue)) is not None:
                cards[card.get("slot")] = (clue_rule_identity(rule), clue["text"])
        if set(cards) == {1, 2, 3}:
            snapshots[phase, turn].setdefault(frame, (event, [cards[slot] for slot in (1, 2, 3)]))

    def row(phase, turn, slot, clue, evidence):
        rule, text = clue
        return rule, {"阶段": phase, "回合": turn, "槽位": slot, "题面": text, "画面": evidence}

    panels = {}
    for (phase, turn), frames in snapshots.items():
        matching = defaultdict(list)
        for identity, (event, cards) in frames.items():
            key = tuple(rule for rule, _ in cards)
            matching[key].append(clue_frame(event, identity))
            if len(matching[key]) == 2:
                panels[phase, turn] = [row(phase, turn, slot, clue, matching[key])
                                       for slot, clue in enumerate(cards, 1)]
                break

    timeline = [event for event in events if not event.get("model_clue")]
    for read in public_clue_reads(timeline):
        frames = {identity: clue_frame(event, identity) for event, _ in read.samples
                  if (identity := frame_identity(event)) is not None}
        if len(frames) < 2 or (rule := ClueRule.read(read.samples[0][1])) is None:
            continue
        clue = clue_rule_identity(rule), read.samples[0][1]["text"]
        key = "公共线索", read.round_number
        panels[key] = [row(*key, 1, clue, list(frames.values())[:2])]
    return panels


def audit_repeats(tapes):
    match_count, panel_count = Counter(), defaultdict(Counter)
    repeat_cases = []
    comparisons, repeated = defaultdict(Counter), defaultdict(Counter)
    for match, summary, events in tapes:
        room = summary.get("room") or "早期未标注场次"
        match_count[room] += 1
        panels = confirmed_cards(events)
        cards = [card for panel in panels.values() for card in panel]
        for phase, _ in panels:
            panel_count[room][phase] += 1
        looked, hits = set(), set()
        for (first, left), (second, right) in combinations(cards, 2):
            phases = " × ".join(sorted([left["阶段"], right["阶段"]]))
            timing = "同回合" if left["回合"] == right["回合"] else "跨回合"
            key = f"{phases}｜{timing}"
            looked.add(key)
            if first == second:
                hits.add(key)
                repeat_cases.append({"对局": match, "场次": room, "随机题面": first.count is not None
                                     or first.random_categories is not None, "两次出现": [left, right]})
        comparisons[room].update(looked)
        repeated[room].update(hits)
    return {"口径": "同屏取两个独立画面均出现的完整三槽；公共线索剔除换场残影，再取两个独立画面。"
                    "相同题面按线索规则比较；随机题面可能给出不同结果。跨轮和跨阶段以可对照局为分母。",
            "按场次局数": match_count, "独立画面确认阶段数": panel_count, "可对照局数": comparisons,
            "读到同题面的局数": repeated, "候选证据": repeat_cases}


def audit_known_purchase_values(tapes):
    """Check whether a paid deterministic clue was already known before the tap."""
    metrics = {"总件数", "总占格数", "总价值", "最高品质"}
    counts = defaultdict(Counter)
    repeated = []
    for match, summary, events in tapes:
        room = summary.get("room") or "早期未标注场次"
        total = counts[room]
        total["录像"] += 1
        pending = defaultdict(list)
        for trial in summary.get("clue_trials", ()):
            if type(price := trial.get("price")) is not int or price <= 0:
                continue
            total["付费选购"] += 1
            rule = ClueRule.read(trial.get("clue") or {})
            if (rule is None or rule.scope is None or rule.metric not in metrics or rule.selector is not None
                    or rule.count is not None or rule.random_categories is not None):
                continue
            total["可核对的固定数值规则"] += 1
            if not trial.get("before_frame"):
                total["缺少购买提交画面"] += 1
                continue
            pending[trial["before_frame"]].append((trial, rule))
        if not pending:
            continue
        memory = RecordedClues()
        for event in events:
            if event.get("phase") == "最终拍卖":
                break
            order = event.get("model_clue") or {}
            for trial, rule in pending.pop(event.get("image"), ()):
                if (order.get("status") != "已提交付费购买"
                        or (order.get("turn"), order.get("slot"), order.get("price")) !=
                           (trial.get("round"), trial.get("slot"), trial["price"])):
                    total["购买提交画面未核实"] += 1
                    continue
                total["购买提交画面已核实"] += 1
                known = [value for scope, metric, value in memory.confirmed_numbers()
                         if (scope, metric) == (rule.scope, rule.metric)]
                if known:
                    repeated.append({"对局":match, "场次":room, "回合":trial["round"], "槽位":trial["slot"],
                                     "费用":trial["price"], "提交秒":event["seconds"], "提交帧":event["image"],
                                     "题面":trial["clue"]["text"], "提交前可见数值":known,
                                     "购买回执读数":(trial.get("visible_result") or {}).get("value")})
                    total["提交前相同答案已知"] += 1
            if event.get("phase") in ("线索购买", "线索拍卖", "公共线索") and "tab" not in event and not order:
                memory.observe(event)
            if not pending:
                break
        total["缺少购买提交画面"] += sum(map(len, pending.values()))
    return {"口径":"固定数值线索只统计已核实的付费购买提交帧。只使用该次提交前出现并确认的读数；"
                   "该次购买的后续回执和已有线索页不计入这笔购买前的记忆。",
            "按场统计":counts, "答案已知的购买":repeated}


def replay(tapes, prior_results=None):
    units, notes, vocabulary = {}, Counter(), {}
    observations = Counter()
    for match, summary, events in tapes:
        if prior_results is not None and match not in prior_results["档案范围"]:
            continue
        memory = before_final(events)
        box = summary["settlement"]["box_value"]
        layout = summary.get("settlement_layout") or {}
        checks = []
        for scope, metric, value in sorted(memory.confirmed_numbers(), key=str):
            outcome = check_value(scope, metric, value, box, layout)
            notes[outcome["状态"]] += 1
            checks.append({"范围":scope, "指标":metric, "读数":value, **outcome})
        units[match] = checks
        for row in summary.get("clues", ()):
            text = row.get("ocr_text") or row.get("text")
            if not text:
                continue
            observations[text] += 1
            if text not in vocabulary:
                parsed = effect(text)
                rule = ClueRule.read(parsed)
                vocabulary[text] = {"规则":asdict(rule) if rule else None, "读数":parsed["value"],
                                    "区间":parsed["bounds"], "阻断原因":parsed.get("unresolved_scope")}
    return {"档案范围":list(units), "线索记录次数":sum(observations.values()), "结算核对":dict(notes),
            "文本逐条":{text:{**parsed,"次数":observations[text]} for text,parsed in vocabulary.items()},
            "逐局数值":units}


def audit_item_averages(tapes, catalog, folders):
    from mumu_clue_observer import audit_settlements

    pools, cases, totals = {}, [], Counter()
    cohorts, match_names = defaultdict(Counter), defaultdict(set)
    readings = []
    for match, summary, events in tapes:
        if summary.get("recording_continuation"):
            continue
        totals["可复盘录像"] += 1
        memory = before_final(events)
        averages = memory.item_average_groups(catalog, pools)
        if not averages:
            continue
        whole = {metric: value for scope, metric, value in memory.confirmed_numbers() if scope == ALL}
        folder, name = match.split("/", 1)
        match_names[folder].add(name)
        quote = next((event for event in events if event.get("phase") == "最终拍卖"
                      and type((event.get("model_bid") or {}).get("if_won_total_cost")) is int), None)
        readings.append((match, summary, averages, whole, quote))

    layouts = {f"{folder.name}/{layout['match']}": layout for folder in folders if folder.name in match_names
               for layout in audit_settlements(folder, match_names=match_names[folder.name])["matches"]}
    totals["按当前识图重审的结算盘面"] = len(layouts)
    first_quotes = []
    for match, summary, averages, whole, quote in readings:
        maximum_count = whole.get("总件数", 120)
        maximum_cells = whole.get("总占格数", 120)
        layout = layouts.get(match, {})
        box = summary["settlement"]["box_value"]
        room = summary.get("room") or "早期未标注场次"
        minima, refined_minima = defaultdict(int), defaultdict(int)
        for group in averages:
            scope, candidates, refined = group.scope, group.initial, group.refined
            counts = sorted({count for count, _ in candidates})
            refined_counts = sorted({count for count, _ in refined})
            row = {"对局":match, "场次":room, "范围":scope, "平均单件价值":group.value, "画面数字":group.display,
                   "终拍前件数上限":maximum_count, "终拍前格数上限":maximum_cells,
                   "候选件数":counts, "候选分组总价":candidates,
                   "联合线索候选件数":refined_counts, "联合线索候选分组总价":refined}
            stats = cohorts[f"{room}·{scope[0]}"]
            stats["有读数"] += 1
            if candidates:
                floor = min(price for _, price in candidates)
                stats["有可行件数"] += 1
                stats["件数只剩一个"] += len(counts) == 1
                stats["箱价低于所有候选分组总价"] += floor > box
                # Groups in one partition cannot overlap. Different partitions can count the same item.
                partition = scope[0] if scope[0] in ("品质", "品类", "占格数") else scope
                minima[partition] += floor
                if refined:
                    lower = min(price for _, price in refined)
                    stats["联合线索减少候选"] += len(refined) < len(candidates)
                    stats["联合线索后唯一件数"] += len(refined_counts) == 1
                    stats["联合线索提高分组下界"] += lower > floor
                    stats["联合线索下界高于结算总价"] += lower > box
                    refined_minima[partition] += lower
                else:
                    stats["联合线索无解"] += 1
                    refined_minima[partition] += floor
            else:
                stats["图鉴与读数无法配合"] += 1
            if (pieces := independent_items(layout, scope)) is not None:
                count = len(pieces)
                row["结算盘面件数"] = count
                row["件数核对"] = count in counts
                row["联合线索件数核对"] = count in refined_counts
                stats["可核对准确件数"] += 1
                stats["准确件数落在候选内"] += count in counts
                stats["准确件数仍落在联合候选内"] += count in refined_counts
                if (result := catalog_group(layout, scope, box, catalog)) and result[0] is not None:
                    prices, _ = result
                    row["图鉴与结算验证分组总价"] = any(
                        predicted_count == count and prices.intersects(price, price)
                        for predicted_count, price in candidates)
                    row["图鉴与结算验证联合分组总价"] = any(
                        predicted_count == count and prices.intersects(price, price)
                        for predicted_count, price in refined)
                    stats["可核对分组价格"] += 1
                    stats["至少一个候选通过结算价格约束"] += row["图鉴与结算验证分组总价"]
                    stats["至少一个联合候选通过结算价格约束"] += row["图鉴与结算验证联合分组总价"]
            elif scope[0] == "品类" and (partial := partial_category_bounds(layout, scope[1], box, catalog)):
                lower, upper = partial["分组项数范围"]
                row["结算盘面件数范围"] = [lower, upper]
                row["件数范围核对"] = any(lower <= count <= upper for count in counts)
                row["联合线索件数范围核对"] = any(lower <= count <= upper for count in refined_counts)
                stats["可核对部分品类"] += 1
                stats["候选与部分品类范围相交"] += row["件数范围核对"]
                stats["联合候选与部分品类范围相交"] += row["联合线索件数范围核对"]
            cases.append(row)
        if quote and minima:
            floor = max(minima.values())
            refined_floor = max(refined_minima.values())
            cost = quote["model_bid"]["if_won_total_cost"]
            first_quotes.append({"对局": match, "场次": room, "候选分组下界": floor,
                                 "联合线索分组下界":refined_floor, "参考估值下限":(quote.get("estimate") or [0])[0],
                                 "首笔报价的总成本": cost, "候选下界覆盖总成本": floor >= cost,
                                 "联合线索下界覆盖总成本":refined_floor >= cost,
                                 "当时决策": quote["model_bid"]["status"], "结算总价": box})
    for stats in cohorts.values():
        totals.update(stats)
    return {"口径":"仅用终拍前确认的均价原文和图鉴价格枚举。联合版再使用当时已确认的件数、占格与总价，"
                    "同一分组内互不重叠的已知项从整箱预算扣除。结算用于事后核对。候选表示满足必要条件。",
            "合计":totals, "按场次和分组":cohorts, "逐条":cases, "首笔报价对照":first_quotes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--room", choices=("大众场", "新贵场", "富豪场"))
    parser.add_argument("--baseline", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--item-averages", action="store_true", help="核对分组均价能否反推件数和总价")
    modes.add_argument("--clue-repeats", action="store_true", help="统计独立画面中同时或先后出现的同题线索")
    modes.add_argument("--known-purchase-values", action="store_true", help="核对固定数值是否在付费购买提交前已知")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    earlier = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None
    if (args.item_averages or args.clue_repeats or args.known_purchase_values) and earlier is not None:
        parser.error("指定的统计模式不能叠加文本解析基线")
    tapes = read_tapes(args.data, args.room)
    if args.clue_repeats:
        report = audit_repeats(tapes)
    elif args.known_purchase_values:
        report = audit_known_purchase_values(tapes)
    elif args.item_averages:
        report = audit_item_averages(tapes, read_catalog(CATALOG_PATH), args.data)
    else:
        report = replay(tapes, earlier)
    if args.room:
        report["场次"] = args.room
    if earlier is not None:
        report = json.loads(json.dumps(report, ensure_ascii=False))
        if set(report["档案范围"]) != set(earlier["档案范围"]):
            parser.error("回放中缺少基线档案")
        changed = []
        for text, new in report["文本逐条"].items():
            old = earlier["文本逐条"].get(text)
            if new != old:
                changed.append({"文字":text, "之前":old, "现在":new})
        report["文本解析变化"] = changed
        report["之前的结算核对"] = earlier["结算核对"]
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    if args.clue_repeats:
        print(dict(report["按场次局数"]), len(report["候选证据"]), flush=True)
    elif args.known_purchase_values:
        print(json.dumps(report["按场统计"], ensure_ascii=False), flush=True)
    elif args.item_averages:
        print(dict(report["合计"]), flush=True)
    else:
        print(len(report["档案范围"]), report["线索记录次数"], report["结算核对"], flush=True)


if __name__ == "__main__":
    main()
