"""Compare minimum-price planners at recorded Elite decision points without game input."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from mumu_auction_planner import AuctionPlanner, AuctionState, RecordedOpponent
from mumu_box_value import CATALOG_PATH, read_catalog
from mumu_elite_match_review import save
from mumu_elite_rollout import EliteGuide, EliteRollout, elite_rounds
from mumu_generic_selfplay import recorded_room_context
from mumu_live_batch import read_journal
from mumu_live_policy import LIVE_PROFIT_AGGRESSION, forecast_quantiles
from mumu_market_replay import ranked_amounts


def align_forecast(values: tuple[float, ...], note: dict, step: int, cost: int) -> tuple[tuple[float, ...], str]:
    logged = note["box_price_distribution"]
    replayed = forecast_quantiles(values)
    if replayed == logged:
        return values, "实盘分位数一致"
    if replayed["samples"] != logged["samples"]:
        return (), ""
    shift = logged["p50"]-replayed["p50"]
    if any(abs(logged[key]-replayed[key]-shift) > step/10 for key in ("p10", "p90")):
        return (), ""
    restored = tuple(max(0., value+shift) for value in values)
    loss = round(sum(value < cost for value in restored)/len(restored), 4)
    if loss != note.get("if_won_loss_probability"):
        return (), ""
    return restored, "按实盘中位数平移，核对同一报价的亏损概率"


def decision_points(events: list[dict], guide: EliteGuide, opening: int, step: int):
    auction_started = None
    quotes: list[tuple[float, int, bool]] = []
    for row in events:
        if row.get("model_clue"):
            continue
        guide.observe(row)
        if row.get("phase") != "最终拍卖":
            continue
        stamp = row["seconds"]
        if auction_started is None:
            auction_started = stamp
        panel = row.get("my_bid_panel") or {}
        ranks = ranked_amounts(row.get("leaderboard", []))
        if ranks is None or panel.get("highest") != (highest := max(ranks.values())):
            continue
        previous = quotes[-1][1] if quotes else 0
        if highest < previous:
            continue
        if highest > previous:
            minimum = previous+step if previous else opening
            quotes.append((stamp, highest, highest > minimum))
        note = row.get("model_bid") or {}
        timer, attempts = row.get("timer"), panel.get("attempts_left")
        if (not note.get("box_price_distribution") or type(timer) is not int or not 2 <= timer <= 10
                or type(attempts) is not int or attempts <= 0 or ranks["1P"] == highest > 0):
            continue
        latest, _, jump = quotes[-1] if quotes else (auction_started, 0, False)
        recent = sum(0 < latest-quote[0] <= 5 for quote in quotes)
        state = AuctionState(highest, False, timer, stamp-latest, sum(price > 0 for price in ranks.values()),
                             min(3, recent), jump, attempts, ranks["1P"] > 0)
        yield row, note, state, guide.box_values(row)


def report(rollout: EliteRollout, fitted: dict, review: Path) -> dict:
    review_files = sorted(review.glob("第*.json"))
    selected = {json.loads(path.read_text(encoding="utf-8-sig"))["对局"] for path in review_files}
    prices_path = Path(rollout.data["room_prices"])
    rules = json.loads(prices_path.read_text(encoding="utf-8"))
    opening, step, entry = rules["final_opening"], rules["bid_step"], rules["entry_fee"]
    opponent = RecordedOpponent(fitted["对手模型"], opening, step)
    recording_ids = set(fitted["训练录像"])
    active_name = Path(json.loads((review/"开始.json").read_text(encoding="utf-8-sig"))["journal"]).parent.name
    held_out = {f"{active_name}/{match}" for match in selected} - recording_ids
    make, training, _, encoder, info = recorded_room_context(
        list(rollout.folders), prices_path, Path(rollout.data["layout_audit"]),
        training_ids=recording_ids, validation_ids=held_out)
    prior = next(box.prior for sample in training if (box := make(sample, 0, recorded=True)) is not None)
    catalog = read_catalog(CATALOG_PATH)
    folders = {folder.name: folder for folder in rollout.folders}
    known, checked, skipped = [], [], Counter()
    aggression = LIVE_PROFIT_AGGRESSION
    for match in elite_rounds(rollout.folders):
        total = match.summary.get("settlement", {}).get("box_value")
        if type(total) is not int or total <= 0:
            continue
        earlier = tuple(known)
        known.append(total)
        if match.key not in held_out or match.summary.get("recording_continuation"):
            continue
        folder, name = match.key.split("/", 1)
        guide = EliteGuide(encoder, None, prior, catalog, info["盲盒估值先验"], 0, totals=earlier,
                           role=match.summary.get("lobby_role") or "通用角色", step=step, jump=rules["large_raise"],
                           reference_upper_retention=rollout.reference_upper_retention, forecast_width=rollout.forecast_width)
        events = read_journal(folders[folder]/name/"events.jsonl")
        for row, note, state, values in decision_points(events, guide, opening, step):
            target = state.price+step if state.price else opening
            wallet, spent = row.get("wallet"), row.get("this_round_spent")
            if type(wallet) is not int or type(spent) is not int or target != note.get("target"):
                skipped["余额、费用或报价待核实"] += 1
                continue
            values, source = align_forecast(values, note, step, target+entry+spent)
            if not values:
                skipped["估值与实盘回执不一致"] += 1
                continue
            limit = note.get("win_loss_risk_limit", aggression.level/200)
            rec = {"对局":match.key, "计时":state.seconds, "画面":row.get("image"), "最低报价":target,
                   "若以该价中标净收益":total-target-entry-spent, "实盘决策":note["status"],
                   "实盘建议出价":note["status"] == "按平均净收益出价", "估值":note["box_price_distribution"],
                   "影子估值来源":source}
            decisions = {}
            for label, pooled in (("总体跟价规划", True), ("对手树规划", False)):
                planner = AuctionPlanner(values, lambda board: opponent(board, pooled=pooled), opening=opening,
                                         step=step, wallet=wallet, spent=spent, entry=entry, rebate=.25, unsold=0,
                                         aggression=aggression, exposure_limit=limit)
                plan = planner.plan(state)
                decisions[label] = {"建议出价":plan.submit,
                                    "出价相对等待的净收益估计":round(plan.bid.mean-plan.wait.mean) if plan.bid else None}
            checked.append({**rec, "候选":decisions})
    return {"比较范围":"用录制时已知的盘面、报价和此前结算重放。估值重算以实盘回执校验。"
                       "平移分组是近似重放，两端分位数误差须在2.5万内，并保持当时报价的亏损概率一致。"
                       "最终箱价仅用于核算若中标净额，不能还原改价的对手反应。",
            "已核实决策":len(checked), "独立对局":len({row["对局"] for row in checked}), "跳过":dict(skipped),
            "逐笔":checked}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--opponent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    active = args.active.resolve()
    rollout = EliteRollout(active/"新贵场模型发布配置.json", active)
    fitted = json.loads(args.opponent.read_text(encoding="utf-8-sig"))
    save(args.output, report(rollout, fitted, args.review))
