"""Compare replayed terminal-auction accounting with the same tables' actual outcomes."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean

from mumu_bid_risk_fit import recorded_frames
from mumu_bid_windows import read_market_trace
from mumu_elite_match_review import save
from mumu_elite_rollout import EliteRollout, elite_rounds
from mumu_generic_selfplay import paired_interval
from mumu_live_batch import read_journal
from mumu_live_policy import forecast_quantiles
from mumu_market_behavior import wallet_records
from mumu_market_replay import ranked_amounts
from mumu_opponent_replies import market_cases


def first_quote_metrics(cost, forecast, risk):
    return {"首个可核对报价总成本":cost, "首笔估值下10%":forecast["p10"], "首笔估值中位数":forecast["p50"],
            "首笔估值上10%":forecast["p90"], "首笔估值80%区间宽度":forecast["p90"] - forecast["p10"],
            "首笔亏损概率":risk, "首笔风险门槛以内":risk <= .225}


def observed_outcomes(plan, prices, holdout):
    ledger = wallet_records(plan.folders)
    folders = {folder.name:folder for folder in plan.folders}
    opening, step, entry, large = (prices[key] for key in ("final_opening", "bid_step", "entry_fee", "large_raise"))
    outcomes = {}
    for match in elite_rounds(plan.folders):
        if match.key not in holdout:
            continue
        record = ledger.get(match.key, {})
        if type(net := record.get("observed_wallet_delta")) is not int or type(number := (
                record.get("goal_net") or {}).get("confirmed_rounds")) is not int:
            continue
        bucket, tape = match.key.split("/", 1)
        events = read_journal(folders[bucket] / tape / "events.jsonl")
        board = match.summary
        settlement = board["settlement"]
        winner_cost = settlement.get("winner_cost")
        box = settlement["box_value"]
        row = {"录像":match.key, "局号":number, "箱价":box, "净收益":net, "我方中标":settlement["own_won"],
               "出现抢拍":bool(board.get("rushes")), "自身入场费":entry}
        ranks = ranked_amounts(board.get("last_visible_final_ranking", ()))
        actual = board.get("clue_cost_receipt") or {}
        if ranks is not None and (not max(ranks.values()) or type(winner_cost) is int and winner_cost >= max(ranks.values())):
            top = max(ranks.values())
            row.update({"成交价":top, "我方出价":bool(ranks["1P"]), "终拍参与人数":sum(price > 0 for price in ranks.values())})
            rushers = {rush.get("seat") for rush in board.get("rushes", ())}
            if not rushers or len(rushers) == 1 and rushers <= set(ranks):
                rusher = next(iter(rushers), None)
                row["对手提前竞拍"] = rusher not in (None, "1P")
                if row["对手提前竞拍"] and not row["我方出价"]:
                    remaining = [price for seat, price in ranks.items() if seat not in ("1P", rusher)]
                    row.update({"抢拍者终拍报价":ranks[rusher] > 0, "抢拍者中标":ranks[rusher] == top > 0,
                                "同桌其余两位对手终拍报价率":fmean(price > 0 for price in remaining),
                                "同桌其余两位对手中标率":fmean(price == top > 0 for price in remaining)})
            trace = read_market_trace(events, opening, step, include_own=True)
            exposed = {seat:0 for seat in ranks}
            if trace is not None:
                for offer in trace.offers:
                    exposed[f"{offer.seat + 1}P"] = offer.price
            if trace is not None and exposed == ranks:
                cases = market_cases(match.key, trace.offers, opening=opening, step=step)
                row["大跳价"] = any(case.lead_offset_steps is not None and case.lead_offset_steps * step >= large
                                    for case in cases)
                row["终拍报价数"] = len(trace.offers)
            if actual.get("unexplained") == 0 and type(expense := actual.get("displayed_total")) is int:
                row["线索与抢拍实付"] = expense
                if top and row["我方中标"] is False:
                    row["未中标补偿"] = net + expense + entry
                elif row["我方中标"]:
                    row["未中标补偿"] = 0
        if first := next((frame for frame in recorded_frames(events, opening, step, entry) if frame.own == 0 and frame.costs), None):
            cost = first.costs[0]
            row.update(first_quote_metrics(cost, forecast_quantiles(first.samples), first.raw_probability(cost)))
        outcomes[match.key] = row
    return outcomes


def simulated_outcome(row):
    measures = {key: row[key] for key in ("净收益", "成交价", "线索与抢拍实付", "未中标补偿",
                                         "终拍参与人数", "大跳价", "终拍报价数")}
    measures.update({"我方中标":row["本席中标"], "我方出价":row["本人报价数"] > 0})
    if "对手提前竞拍" in row:
        measures["对手提前竞拍"] = row["对手提前竞拍"]
        if row["对手提前竞拍"] and not measures["我方出价"]:
            measures.update({key:row[key] for key in ("抢拍者终拍报价", "抢拍者中标",
                            "同桌其余两位对手终拍报价率", "同桌其余两位对手中标率")})
    if first := row["首次可报价窗口"]:
        measures.update(first_quote_metrics(first["总费用"], first["估值"], first["亏损概率"]))
    return measures


def compare(observed, simulated):
    summary = {}
    by_table = defaultdict(list)
    for row in simulated:
        by_table[row["盘面"]].append(simulated_outcome(row))
    keys = sorted({key for predictions in by_table.values() for row in predictions for key in row})
    for key in keys:
        deltas, actual, predicted = [], [], []
        for tape, values in by_table.items():
            match = observed.get(tape, {})
            eligible = [row[key] for row in values if key in row]
            if match.get(key) is not None and eligible:
                actual.append(match[key])
                predicted.append(fmean(eligible))
                deltas.append(predicted[-1] - actual[-1])
        if deltas:
            summary[key] = {"同盘面数":len(deltas), "实盘":round(fmean(actual),4), "仿真":round(fmean(predicted),4),
                            "仿真减实盘":round(fmean(deltas),4), "按盘面重采样95%区间":paired_interval(deltas)}
    return summary


def paired_simulation_deltas(baseline, candidate):
    by_seed = {(row["盘面"], row["随机种子"]):row for row in baseline}
    measures = ("净收益", "成交价", "终拍参与人数", "我方中标", "我方出价", "对手提前竞拍",
                "抢拍者终拍报价", "抢拍者中标")
    by_box = defaultdict(lambda: defaultdict(list))
    for row in candidate:
        tape = row["盘面"]
        if (current := by_seed.get((tape, row["随机种子"]))) is None:
            continue
        first, second = simulated_outcome(current), simulated_outcome(row)
        for field in measures:
            if field in first and field in second:
                by_box[field][tape].append(second[field] - first[field])
    return {field:{"独立盘面":len(groups), "配对净变化":round(fmean(means), 4),
                   "按盘面重采样95%区间":paired_interval(means)}
            for field, groups in by_box.items() if (means := [fmean(values) for values in groups.values()])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", required=True, type=Path)
    parser.add_argument("--simulation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    active = args.active.resolve()
    plan = EliteRollout(active / "新贵场模型发布配置.json", active)
    prices = json.loads(Path(plan.data["room_prices"]).read_text(encoding="utf-8"))
    simulation = json.loads(args.simulation.read_text(encoding="utf-8"))
    holdout = set(simulation["留出录像"])
    if holdout.intersection(simulation["训练录像"]):
        parser.error("仿真训练和留出盘面存在重叠")
    observed = observed_outcomes(plan, prices, holdout)
    if not observed:
        parser.error("没有取到对应的已核对结算")
    simulations = simulation["逐盘逐种子收支"]
    estimates = {label:compare(observed, rows) for label, rows in simulations.items()}
    report = {"口径":"先将每个盘面的不同模拟随机种子平均，再让每张桌等权对比实盘。"
                    "估价比较仅使用当时有合法首笔报价且倒计时3到10秒的画面。模拟与实盘的首笔成本可以不同。"
                    "少量录像无法核对的字段不纳入该指标。补偿通过在已核对钱包净额中加回本人费用计算。"
                    "抢拍者的终拍表现仅使用我方终拍未出价且出现可核实对手抢拍的局。",
              "模拟口径文件":str(args.simulation.resolve()), "实盘录像数":len(observed),
              "仿真与实盘":estimates, "实盘逐局":sorted(observed.values(),key=lambda game:game["局号"])}
    baseline = "录像节奏对手·我方领先后跟价"
    if baseline in simulations:
        report["相对基线的同种子仿真差"] = {
            label:paired_simulation_deltas(simulations[baseline], rows)
            for label, rows in simulations.items() if label != baseline}
    save(args.output, report)
    print(json.dumps({"实盘录像数":len(observed), **{label:{key:metrics[key] for key in
                      ("我方出价", "成交价", "净收益", "首笔亏损概率", "对手提前竞拍", "抢拍者终拍报价", "抢拍者中标")
                      if key in metrics}
                      for label,metrics in estimates.items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
