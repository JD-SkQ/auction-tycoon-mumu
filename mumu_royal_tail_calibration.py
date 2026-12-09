"""Validate a lower-tail correction against logged Royal auction forecasts."""

from __future__ import annotations

import argparse
from math import ceil, isfinite
import json
from pathlib import Path
from statistics import fmean, quantiles

import numpy as np

from mumu_box_value import CATALOG_PATH, read_catalog
from mumu_elite_forecast_review import forecast_options, verified_quote_samples
from mumu_elite_rollout import EliteGuide
from mumu_generic_selfplay import paired_interval
from mumu_live_batch import read_journal
from mumu_live_policy import LIVE_PROFIT_AGGRESSION, forecast_quantiles
from mumu_market_behavior import wallet_records
from mumu_market_replay import ranked_amounts, recorded_final_controls
from mumu_royal_rollout import RoyalRollout
from mumu_value_calibration import distribution_scores


TAIL = .1
NEIGHBORS = 24
GLOBAL = "按整体历史误差修正低端"
CONDITIONAL = "按报价前相近信息修正低端"
RESIDUAL_POOL = "历史估值残差各半"
MARKET_RESIDUAL = "加入市场报价后的残差各半"


def first_logged_quote(events, guide, rules, *, following=None):
    entry, step, opening = (rules[key] for key in ("entry_fee", "bid_step", "final_opening"))
    for event in recorded_final_controls(events):
        if not event.get("model_clue") or event.get("auction_award"):
            guide.observe(event)
        if (event.get("phase") != "最终拍卖" or type(timer := event.get("timer")) is not int
                or not 3 <= timer <= 10):
            continue
        note = event.get("model_bid") or {}
        price = note.get("target")
        highest = (event.get("my_bid_panel") or {}).get("highest")
        if type(price) is not int or type(highest) is not int or price != (highest+step if highest else opening):
            continue
        ranks = ranked_amounts(event.get("leaderboard", ()))
        if not ranks or following is not None and (ranks["1P"] > 0) != following:
            continue
        if values := verified_quote_samples(event, price, step, entry):
            return event, ranks, values, price+event["this_round_spent"]+entry
    return None


def collected_rows(plan: RoyalRollout, through: int, *, following=None):
    room = json.loads(Path(plan.data["room_prices"]).read_bytes())
    catalog = read_catalog(CATALOG_PATH)
    folders = {path.name:path for path in plan.folders}
    ledger = wallet_records(plan.folders)
    rows = []
    for match in plan.rounds():
        receipt = ledger.get(match.key) or {}
        number = (receipt.get("goal_net") or {}).get("confirmed_rounds")
        target = (receipt.get("settlement") or {}).get("box_value")
        if (type(number) is not int or number > through or type(target) is not int or target <= 0
                or target != match.summary["settlement"].get("box_value") or match.summary.get("recording_continuation")):
            continue
        folder, name = match.key.split("/", 1)
        guide = EliteGuide(None, None, None, catalog, room["room_recommended_bankroll"], 0,
                           role=match.summary.get("lobby_role") or "通用角色", opening=room["final_opening"],
                           step=room["bid_step"], jump=room["large_raise"])
        sample = first_logged_quote(read_journal(folders[folder]/name/"events.jsonl"), guide, room,following=following)
        if sample is None:
            continue
        event, ranks, values, cost = sample
        seen = guide.clues.board_memory.items(guide.visible.latest_board, catalog)
        grades = sum(item.rarity is not None for item in seen)
        high_grades = sum(item.rarity in ("S", "Z") for item in seen)
        deciles = quantiles(values, n=10, method="inclusive")
        interval = max(room["bid_step"], deciles[8]-deciles[0])
        band = event.get("estimate")
        lower = band[0] if isinstance(band, (list, tuple)) and band and type(band[0]) in (int, float) else 0
        z_floor = event["model_bid"].get("confirmed_z_value_floor")
        floor = max(lower, z_floor if type(z_floor) in (int, float) and isfinite(z_floor) else 0,
                    sum(item.known_price or 0 for item in seen))
        opponents = sorted((price for seat,price in ranks.items() if seat != "1P"),reverse=True)
        bankroll = room["room_recommended_bankroll"]
        rows.append({"number":number, "match":match.key, "target":target, "forecast":values,
                     "quote_cost":cost, "floor":floor, "bid_step":room["bid_step"],
                     "features":(len(seen), grades/max(1, len(seen)), high_grades, interval/bankroll),
                     "scale":bankroll, "error":(target-fmean(values))/bankroll,
                     "market":(opponents[0]/bankroll, opponents[1]/bankroll, sum(price>0 for price in opponents)/3),
                     "rival_prices":opponents, "own_bid":ranks["1P"], "clock":event["timer"],
                     "observations":{"已见轮廓":len(seen), "品质已显示":grades, "S或Z级":high_grades,
                                     "已确认每格均价界限":guide.clues.whole_cell_value_bounds() is not None},
                     "frame":event.get("image"),
                     "score":(deciles[0]-target)/interval})
    return sorted(rows, key=lambda row:row["number"])


def tail_offset(scores):
    ordered = sorted(scores)
    rank = min(len(ordered), ceil((len(ordered)+1)*(1-TAIL)))
    return max(0., ordered[rank-1])


def adjust_lower_tail(values, offset, step, floor):
    if len(values) < 3 or offset <= 0:
        return values
    deciles = quantiles(values, n=10, method="inclusive")
    low, pivot, high = deciles[0], deciles[2], deciles[8]
    if pivot <= low:
        return values
    lower = max(floor, low - max(step, high-low) * offset)
    if lower >= low:
        return values
    multiplier = (pivot-lower)/(pivot-low)
    return tuple(min(value, max(floor, pivot + multiplier*(value-pivot))) if value < pivot else value
                 for value in values)


def candidate_predictions(rows, training):
    x = np.asarray([row["features"] for row in training])
    scales = np.maximum(x.std(axis=0), (2., .12, 1., .1))
    pooled_offset = tail_offset(row["score"] for row in training)
    for row in rows:
        distances = np.linalg.norm((x-np.asarray(row["features"]))/scales, axis=1)
        nearest = sorted(range(len(training)), key=lambda i:(distances[i], -i))[:NEIGHBORS]
        local_offset = tail_offset(training[i]["score"] for i in nearest)
        values = row["forecast"]
        pinned = row["observations"]["已确认每格均价界限"]
        yield {**row, GLOBAL:values if pinned else adjust_lower_tail(values,pooled_offset,row["bid_step"],row["floor"]),
               CONDITIONAL:values if pinned else adjust_lower_tail(values,(pooled_offset+local_offset)/2,row["bid_step"],row["floor"]),
               "neighbors":[training[i]["number"] for i in nearest]}


def score(rows, column):
    if not rows:
        return {}

    def pinball(row, values):
        low = quantiles(values, n=10, method="inclusive")[0]
        error = row["target"]-low
        return max(TAIL*error, (TAIL-1)*error)

    losses = [pinball(row, row[column]) for row in rows]
    deltas = [loss-pinball(row,row["forecast"]) for row,loss in zip(rows, losses, strict=True)]
    errors = distribution_scores([{**row,"forecast":row[column]} for row in rows], 1.)
    allowed = [row for row in rows if fmean(value < row["quote_cost"] for value in row[column])
               <= LIVE_PROFIT_AGGRESSION.level/200]
    return {**errors, "P10分位损失":round(fmean(losses)), "相对原估值P10损失差":round(fmean(deltas)),
            "P10损失差配对95%区间":paired_interval(deltas) if len(deltas) > 1 else None,
            "真实箱值低于全部样本":sum(row["target"] < min(row[column]) for row in rows),
            "通过原亏损概率门槛":len(allowed),
            "通过门槛若中标会亏":sum(row["target"] < row["quote_cost"] for row in allowed)}


def run(rows, fit_through, later_from):
    training = [row for row in rows if row["number"] <= fit_through]
    holdout = [row for row in rows if row["number"] > fit_through]
    if len(training) < NEIGHBORS or not holdout:
        raise ValueError("低端校准至少需要二十四局较早录像和一局独立留出")
    if len({row["number"] for row in rows}) != len(rows):
        raise ValueError("出现重复实盘局号，无法按时间切分")
    names = {"现行":"forecast", GLOBAL:GLOBAL, CONDITIONAL:CONDITIONAL}
    predicted = list(candidate_predictions(holdout, training))
    groups = {"全部留出":predicted, "时间较早":[r for r in predicted if r["number"] < later_from],
              "时间较晚":[r for r in predicted if r["number"] >= later_from]}
    return {"口径":"每局只用有原始估值、报价档位和结算可核实的第一幅终拍画面。"
                   "用早段可见信息及对应结算拟合。留出录像的结算只用于评分。"
                   "仅移动低于P30的样本，不改中位数和上端。中标亏损是同价成交条件下的计算，不是反事实对局收益。",
            "拟合截止实盘局":fit_through, "较晚留出起始局":later_from,
            "拟合局号":[r["number"] for r in training], "留出局号":[r["number"] for r in holdout],
            "拟合录像":[r["match"] for r in training], "留出录像":[r["match"] for r in holdout],
            "整体历史P10偏差倍率":tail_offset(r["score"] for r in training),
            "训练期漏箱数":sum(r["target"] < min(r["forecast"]) for r in training),
            "结果":{label:{name:score(group,column) for name,column in names.items()} for label,group in groups.items()},
            "逐局":[{"局次":r["number"], "盘面":r["match"], "画面":r["frame"], "结算箱值":r["target"],
                     "报价全成本":r["quote_cost"], "报价前可见线索":r["observations"], "价格下界":r["floor"],
                     "使用的较早相近局":r["neighbors"],
                     "估值":{name:forecast_quantiles(r[column]) for name,column in names.items()},
                     "亏损概率":{name:round(fmean(value < r["quote_cost"] for value in r[column]),5)
                                 for name,column in names.items()}} for r in predicted]}


def compare_market(rows, fit_through, later_from):
    training = [row for row in rows if row["number"] <= fit_through and not row["observations"]["已确认每格均价界限"]]
    holdout = [row for row in rows if row["number"] > fit_through]
    if len(training) < 16 or not holdout:
        raise ValueError("每种报价阶段至少需要十六局早期已核实录像和后续留出录像")
    if len({row["number"] for row in rows}) != len(rows):
        raise ValueError("出现重复实盘局号，无法按时间切分")
    predicted = []
    for row in holdout:
        if row["observations"]["已确认每格均价界限"]:
            options = dict.fromkeys((RESIDUAL_POOL, MARKET_RESIDUAL),row["forecast"])
        else:
            history = tuple(max(row["floor"], earlier["target"]) for earlier in training)
            options = forecast_options({**row,"prior":history},training)
        predicted.append({**row, RESIDUAL_POOL:options[RESIDUAL_POOL], MARKET_RESIDUAL:options[MARKET_RESIDUAL]})
    variants = {"现行":"forecast", RESIDUAL_POOL:RESIDUAL_POOL, MARKET_RESIDUAL:MARKET_RESIDUAL}
    groups = {"全部留出":predicted, "时间较早":[r for r in predicted if r["number"] < later_from],
              "时间较晚":[r for r in predicted if r["number"] >= later_from]}

    def lift(group):
        changes = []
        for row in group:
            cost = row["quote_cost"]
            observed = row["target"] < cost
            base, candidate = (fmean(value < cost for value in row[key]) for key in (RESIDUAL_POOL, MARKET_RESIDUAL))
            changes.append(1e6*((candidate-observed)**2-(base-observed)**2))
        return {"Brier差":round(fmean(changes)/1e6,5),
                "配对95%区间":[round(value/1e6,5) for value in paired_interval(changes)] if len(changes)>1 else None}

    return {"拟合局号":[r["number"] for r in training], "留出局号":[r["number"] for r in holdout],
            "结果":{label:{name:score(group,key) for name,key in variants.items()} for label,group in groups.items()},
            "加入报价相对只有历史误差":{label:lift(group) for label,group in groups.items() if group},
            "逐局":[{"局次":r["number"], "盘面":r["match"], "画面":r["frame"], "倒计时":r["clock"],
                     "对手当前报价":r["rival_prices"], "我方当前报价":r["own_bid"], "实际箱值":r["target"], "全成本":r["quote_cost"],
                     "亏损概率":{name:round(fmean(value < r["quote_cost"] for value in r[key]),5)
                                 for name,key in variants.items()}} for r in predicted]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", type=Path, required=True)
    parser.add_argument("--fit-through", type=int, required=True)
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--later-from", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--market", action="store_true", help="分开核对首笔与跟价中的可见对手报价信息")
    args = parser.parse_args()
    if not 0 < args.fit_through < args.later_from <= args.through:
        parser.error("拟合截止和两个留出时间范围须按局次递增")
    active = args.active.resolve()
    plan = RoyalRollout(active/"富豪场模型发布配置.json", active)
    if args.market:
        result = {"口径":"比较仅按较早结算修正估值，以及在同一修正中加入当时可见的对手最高价、次高价和已报价人数。"
                         "首笔与跟价分别拟合和留出，每局在同一报价阶段只用首幅可核实画面。"
                         "当前盘面最终对手价格没有参与估值。",
                  "拟合截止实盘局":args.fit_through, "留出截止实盘局":args.through,
                  "较晚留出起始局":args.later_from,
                  "结果":{label:compare_market(collected_rows(plan,args.through,following=following),
                                                args.fit_through,args.later_from)
                            for label,following in (("首笔",False),("跟价",True))}}
    else:
        result = run(collected_rows(plan,args.through),args.fit_through,args.later_from)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n", encoding="utf-8")
    display = ({label:row["加入报价相对只有历史误差"] for label,row in result["结果"].items()}
               if args.market else result["结果"])
    print(json.dumps(display,ensure_ascii=False))


if __name__ == "__main__":
    main()
