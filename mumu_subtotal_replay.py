"""Compare terminal forecasts when a price subtotal was confirmed before bidding."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from math import log2
from pathlib import Path
from random import Random
from statistics import fmean

import numpy as np

from mumu_box_value import CATALOG_PATH, read_catalog
from mumu_catalog_box import CatalogPrior, Layout, Slot, compatible_items
from mumu_clue_novelty_audit import before_final
from mumu_clue_sim import ALL
from mumu_elite_forecast_review import RISK_LIMIT, verified_quote_samples
from mumu_elite_match_review import save
from mumu_generic_selfplay import paired_interval
from mumu_live_batch import read_journal, saved_summary


PARTITIONS = ("品质", "品类", "占格数")
BASELINE = "实盘原始估值"
FLOOR = "加入已知总价下限"
OBSERVED_REMAINDER = "历史实录剩余价值各半"
CATALOG_REMAINDER = "历史图鉴重建剩余价值各半"


@dataclass(frozen=True)
class Board:
    number: int
    folder: str
    value: int
    observed: dict
    layout: Layout | None
    quote: dict | None
    forecast: tuple


def settled_layout(layout, folder, value, catalog):
    if not layout.get("items") or layout.get("assigned_cells") != layout.get("occupied_cells"):
        return None
    slots = []
    for part in layout["items"]:
        slot = Slot(part["top"], part["left"], part["width"], part["height"], part.get("rarity"), part.get("category"))
        if not compatible_items(slot, catalog.get((slot.width, slot.height), ())):
            return None
        slots.append(slot)
    return Layout(folder, value, tuple(slots))


def first_verified_quote(events, terms, memory):
    if memory.whole_cell_value_bounds() is not None or any(
            scope == ALL and metric == "总价值" for scope, metric, _ in memory.confirmed_numbers()):
        return None, ()
    for event in events:
        timer = event.get("timer")
        target = (event.get("model_bid") or {}).get("target")
        if (event.get("phase") != "最终拍卖" or type(timer) is not int or not 2 <= timer <= 10
                or type(target) is not int):
            continue
        values = verified_quote_samples(event, target, terms["bid_step"], terms["entry_fee"])
        if values:
            return event, values
    return None, ()


def recordings(active, terms, catalog, through):
    rooms = {room: [] for room in terms}
    for row in read_journal(active / "batch.jsonl"):
        room = row.get("room")
        number = (row.get("goal_net") or {}).get("confirmed_rounds")
        if (row["event"] != "完成一局" or room not in rooms or row.get("recovery_folder")
                or type(number) is not int or (through is not None and number > through)):
            continue
        value = row["settlement"].get("box_value")
        if type(value) is not int or value <= 0:
            continue
        folder = active / row["folder"]
        summary = saved_summary(folder)
        events = read_journal(folder / "events.jsonl")
        memory = before_final(events)
        observed = {scope: total for scope, metric, total in memory.confirmed_numbers()
                    if scope and scope != ALL and metric == "总价值" and type(total) is int and total > 0}
        quote, values = first_verified_quote(events, terms[room], memory) if observed else (None, ())
        layout = settled_layout(summary.get("settlement_layout") or {}, folder.name, value, catalog)
        rooms[room].append(Board(number, folder.name, value, observed, layout, quote, values))
    return {room: sorted(boards, key=lambda board: board.number) for room, boards in rooms.items()}


def reconstructed_subtotals(boards, catalog, rng):
    layouts = [board.layout for board in boards if board.layout is not None]
    if len(layouts) < 3:
        return []
    prior = CatalogPrior(layouts, {layout.recording for layout in layouts}, catalog, category_prior=True)
    samples = []
    for layout in layouts:
        alternatives = []
        for _ in range(8):
            items = prior.sample_at_settlement(layout.recording, rng)
            if items is None:
                break
            amounts = Counter()
            for item in items:
                amounts["品质", item.rarity] += item.price
                amounts["品类", item.category] += item.price
                amounts["占格数", item.width * item.height] += item.price
            alternatives.append(amounts)
        prior.value_plans.clear()
        if alternatives:
            samples.append((layout.value, alternatives))
    return samples


def residual_values(observed, history):
    subtotal = sum(observed.values())
    samples, weights_per_board = [], []
    for total, alternatives in history:
        board_weight = 0.
        for amounts in alternatives:
            distance = fmean(log2((amounts.get(scope, 0) + 1000) / (value + 1000))**2
                             for scope, value in observed.items())
            weight = 2.**(-distance) / len(alternatives)
            other_items = total - sum(amounts.get(scope, 0) for scope in observed)
            samples.append((subtotal + other_items, weight))
            board_weight += weight
        weights_per_board.append(board_weight)
    squared_weight = sum(weight**2 for weight in weights_per_board)
    effective = sum(weights_per_board)**2 / squared_weight if squared_weight else 0.
    return samples if effective >= 6 else [], effective


def forecast_scores(points, value, cost, *, floor, tail_limit):
    values, weights = np.asarray(sorted(points), dtype=float).T
    weights /= weights.sum()
    cumulative = np.cumsum(weights)
    levels = np.asarray((.1, .5, .9))
    indices = np.searchsorted(cumulative, levels)
    quantiles = values[indices].copy()
    gaps = (indices + 1 < len(values)) & np.isclose(cumulative[indices], levels, rtol=0, atol=1e-12)
    quantiles[gaps] = (quantiles[gaps] + values[indices[gaps] + 1]) / 2
    low, median, high = quantiles
    mean_spread = (weights * values * (2 * cumulative - weights - 1)).sum()
    crps = (weights * np.abs(values - value)).sum() - mean_spread
    risk = float(weights[values < cost].sum())
    tail_risk = tail_net = None
    allowed = risk <= RISK_LIMIT
    if tail_limit is not None:
        center = (weights * values).sum()
        wide = np.maximum(floor, center + 1.5 * (values - center))
        tail_weight = np.clip(.1 - (cumulative - weights), 0, weights)
        tail_risk = float(weights[wide < cost].sum())
        tail_net = float((tail_weight * (wide - cost)).sum() / .1)
        allowed = allowed and tail_risk <= RISK_LIMIT and tail_net >= -tail_limit
    return {"中位绝对误差": round(abs(median - value), 2), "CRPS": round(crps, 2),
            "亏损概率": round(risk, 6), "中标风险Brier": round((risk - (value < cost))**2, 6),
            "估值": [round(low), round(median), round(high)],
            "宽区间中标亏损概率": tail_risk, "宽区间最差一成平均净额": tail_net, "通过本场风险门槛": allowed}


def compare_quotes(boards, earlier, reconstruction, tail_limit):
    past = [(board.value, [board.observed]) for board in earlier if board.observed]
    comparisons = []
    for board in boards:
        if board.quote:
            partitions = [{scope: value for scope, value in board.observed.items() if scope[0] == kind}
                          for kind in PARTITIONS]
            chosen = max(partitions, key=lambda group: sum(group.values()))
            subtotal = max(max(board.observed.values()), *(sum(group.values()) for group in partitions))
            low, high = board.quote.get("estimate") or (0, float("inf"))
            floor = max(low, subtotal)
            if high < floor:
                high = float("inf")
            cost = board.quote["model_bid"]["if_won_total_cost"]
            current = [(value, 1.) for value in board.forecast]
            clipped = [(max(subtotal, value), 1.) for value in board.forecast]
            scores = {BASELINE: forecast_scores(current, board.value, cost, floor=low, tail_limit=tail_limit),
                      FLOOR: forecast_scores(clipped, board.value, cost, floor=floor, tail_limit=tail_limit)}
            history_sizes = {}
            if chosen and subtotal <= board.value:
                actual = [(value, alternatives) for value, alternatives in past if chosen.keys() <= alternatives[0].keys()]
                for label, source in ((OBSERVED_REMAINDER, actual), (CATALOG_REMAINDER, reconstruction)):
                    residual, effective = residual_values(chosen, source)
                    history_sizes[label] = {"较早独立盘面": len(source), "有效独立盘面": round(effective, 2)}
                    if not residual:
                        continue
                    total_weight = sum(weight for _, weight in residual)
                    mixed = [(value, .5 / len(clipped)) for value, _ in clipped]
                    for value, weight in residual:
                        bounded = value if value <= high else high + .5 * (value - high)
                        mixed.append((max(floor, bounded), .5 * weight / total_weight))
                    scores[label] = forecast_scores(mixed, board.value, cost, floor=floor, tail_limit=tail_limit)
            comparisons.append({"局号": board.number, "盘面": board.folder, "结算总价": board.value,
                                "报价全成本": cost, "若中标净额": board.value - cost, "分组小计": subtotal,
                                "残差选用分组": list(chosen.items()), "历史证据": history_sizes, "结果": scores})
        if board.observed:
            past.append((board.value, [board.observed]))
    return comparisons


def summarize(rows):
    result = {}
    for label in (FLOOR, OBSERVED_REMAINDER, CATALOG_REMAINDER):
        eligible = [row for row in rows if label in row["结果"]]
        result[label] = {"独立盘面": len(eligible)}
        if not eligible:
            continue
        metrics = ("CRPS", "中位绝对误差", "中标风险Brier")
        means = {name: {field: round(fmean(row["结果"][name][field] for row in eligible), 6)
                        for field in metrics} for name in (BASELINE, label)}
        differences = [row["结果"][label]["CRPS"] - row["结果"][BASELINE]["CRPS"] for row in eligible]
        gate = "通过本场风险门槛"
        changed = [(row["局号"], row["若中标净额"], row["结果"][label][gate]) for row in eligible
                   if row["结果"][label][gate] != row["结果"][BASELINE][gate]]
        result[label].update(本组对照=means, CRPS差95区间=paired_interval(differences),
                             新增放行=[(n, net) for n, net, allowed in changed if allowed],
                             新增拦截=[(n, net) for n, net, allowed in changed if not allowed])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--through", type=int, help="只使用该已核实实盘局次或更早的录像")
    parser.add_argument("--seed", type=int, default=7739216)
    args = parser.parse_args()
    terms = {}
    for room in ("新贵场", "富豪场"):
        config = json.loads((args.active / (room + "模型发布配置.json")).read_text(encoding="utf-8"))
        terms[room] = json.loads(Path(config["room_prices"]).read_text(encoding="utf-8"))
    catalog = read_catalog(CATALOG_PATH)
    rng = Random(args.seed)
    result = {"口径": "按房间和实盘时间留出盘面。每盘只取第一笔能核对原始估值的报价。用同一个不重叠的分组维度推断剩余价值。"
                      "较早已结算的真实分组可逐盘加入历史，图鉴样本只用固定早期盘面。富豪另检验1.5倍估值宽度和半档尾损保护。"
                      "报价通过表示风险门槛放行。后续对手动作与实盘净收益需要另行验证。", "种子": args.seed, "分场": {}}
    splits = {"新贵场": 150, "富豪场": 42}
    for room, boards in recordings(args.active, terms, catalog, args.through).items():
        split = splits[room]
        if len(boards) <= split:
            continue
        earlier, held = boards[:split], boards[split:]
        reconstructed = reconstructed_subtotals(earlier, catalog, rng)
        tail_limit = terms[room]["bid_step"] / 2 if room == "富豪场" else None
        checked = compare_quotes(held, earlier, reconstructed, tail_limit)
        latest = [row for row in checked if row["局号"] >= held[-min(30, len(held))].number]
        result["分场"][room] = {"早期训练盘面": len(earlier), "图鉴可还原的早期盘面": len(reconstructed),
                                "时间留出盘面": len(held), "有分组和原始报价的留出盘面": len(checked),
                                "结果": summarize(checked), "较后30盘结果": summarize(latest), "逐盘": checked}
    save(args.output, result)
    print(json.dumps({room: report["结果"] for room, report in result["分场"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
