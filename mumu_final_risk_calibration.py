"""Validate loss-probability calibration on chronological final-auction recordings."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from math import exp, log
from pathlib import Path
from statistics import fmean

from mumu_generic_selfplay import paired_interval
from mumu_live_batch import read_journal


@dataclass(frozen=True)
class Opportunity:
    match: int
    is_rebid: bool
    price: int
    margin_if_awarded: int
    predicted: float
    confirmed: bool


def recorded_opportunities(active, through):
    rooms = defaultdict(list)
    accounted = set()
    for event in read_journal(active/"batch.jsonl"):
        match = event.get("goal_net", {}).get("confirmed_rounds", 0)
        if (event.get("event") != "完成一局" or not 0 < match <= through or match in accounted
                or event.get("room") not in ("新贵场", "富豪场")):
            continue
        path = active/event["folder"]/"summary.json"
        if not path.is_file():
            continue
        recording = json.loads(path.read_text(encoding="utf-8"))
        if recording.get("settlement") != event.get("settlement"):
            continue
        accounted.add(match)
        notes = recording.get("model_bids") or ()
        taken = {(row.get("bid_number"), row.get("target")) for row in notes if row.get("status") == "出价回执已确认"}
        opportunities = {}
        for row in notes:
            ordinal, quote = row.get("bid_number"), row.get("target")
            cost, prediction = row.get("if_won_total_cost"), row.get("if_won_loss_probability")
            if not (type(cost) is int and type(ordinal) is int and type(quote) is int and 0 < quote <= cost
                    and type(prediction) in (int, float) and 0. <= prediction <= 1.
                    and not row.get("exact_box_value")):
                continue
            key = ordinal, quote
            margin = event["settlement"]["box_value"]-cost
            opportunities.setdefault(key, Opportunity(match, ordinal > 1, quote, margin, prediction, key in taken))
        rooms[event["room"]].extend(opportunities.values())
    return rooms


def corrected(probability, offset):
    p = min(.995, max(.005, probability))
    return 1./(1.+exp(-log(p/(1.-p))-offset))


def fit_offset(rows, *, prior=0.):
    counts = Counter(row.match for row in rows)
    samples = [(row.predicted, row.margin_if_awarded < 0, 1/counts[row.match]) for row in rows]
    low, high = -4., 4.
    for _ in range(32):
        center = (low+high)/2
        gradient = sum(weight*(corrected(p, center)-loss) for p,loss,weight in samples) + 4*(center-prior)
        if gradient > 0.:
            high = center
        else:
            low = center
    return (low+high)/2


def assess(rows, predictions):
    boards = defaultdict(list)
    for row in rows:
        boards[row.match].append(row)
    if not boards:
        return {"独立盘面":0, "报价数":0}
    actual = fmean(fmean(row.margin_if_awarded < 0 for row in items) for items in boards.values())
    baseline_errors = [fmean((row.predicted-(row.margin_if_awarded < 0))**2 for row in items) for items in boards.values()]
    scores = {}
    for name,predict in predictions.items():
        errors = [fmean((predict(row)-(row.margin_if_awarded < 0))**2 for row in items) for items in boards.values()]
        differences = [1000*(new-old) for new,old in zip(errors,baseline_errors,strict=True)]
        removed = [row for row in rows if row.predicted <= .225 < predict(row)]
        added = [row for row in rows if predict(row) <= .225 < row.predicted]
        scores[name] = {"盘面等权平均预测":round(fmean(fmean(predict(row) for row in items) for items in boards.values()),4),
                        "Brier":round(fmean(errors),5),
                        "相对原模型Brier差乘1000的95%区间":paired_interval(differences) if len(boards)>1 else None,
                        "新增拦截":len(removed),"拦截中按该价成交会亏":sum(row.margin_if_awarded < 0 for row in removed),
                        "新增放行":len(added),"放行中按该价成交会亏":sum(row.margin_if_awarded < 0 for row in added)}
    return {"独立盘面":len(boards),"报价数":len(rows),"盘面等权实际亏损率":round(actual,4),"复核":scores}


def compare(rows, cutoff):
    training = [row for row in rows if row.match < cutoff]
    testing = [row for row in rows if row.match >= cutoff]
    pooled = fit_offset(training)
    conditional = {state:fit_offset([row for row in training if row.is_rebid == state], prior=pooled)
                   for state in (False, True)}
    confirmed_rebids = [row for row in training if row.confirmed and row.is_rebid]
    confirmed_offset = fit_offset(confirmed_rebids)
    predictions = {"原模型":lambda row:row.predicted, "校准总体偏差":lambda row:corrected(row.predicted,pooled),
                   "分别校准首笔和跟价":lambda row:corrected(row.predicted,conditional[row.is_rebid]),
                   "只用有回执跟价校准原本放行的跟价":lambda row: corrected(row.predicted,confirmed_offset)
                   if row.is_rebid and row.predicted <= .225 else row.predicted}
    return {"拟合盘面":len({row.match for row in training}),"拟合报价数":len(training),
            "拟合跟价数":sum(row.is_rebid for row in training),"拟合有回执跟价数":len(confirmed_rebids),
            "校准对数赔率偏差":{"总体":round(pooled,4),"首笔":round(conditional[False],4),
                 "跟价":round(conditional[True],4),"有回执跟价":round(confirmed_offset,4)},
            "所有实际评估过的报价":assess(testing,predictions),
            "亏损率估计在45%以下的报价":assess([row for row in testing if row.predicted <= .45],predictions),
            "有真实回执的首笔":assess([row for row in testing if row.confirmed and not row.is_rebid],predictions),
            "有真实回执的跟价":assess([row for row in testing if row.confirmed and row.is_rebid],predictions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", type=Path, required=True)
    parser.add_argument("--cutoff", type=int, default=650)
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"口径":"每桌同一报价仅取一次，以整箱价值减报价、入场及线索费核对若按该价成交的盈亏。按桌等权。回执证明实盘确实报过价。",
              "影响范围":"仅核对已记录的报价机会。规则调整会改变成交和后续对手动作，模型校准本身不证明整局收益。",
              "留出起点":args.cutoff,"截至":args.through,
              "场次":{room:compare(rows,args.cutoff) for room,rows in recorded_opportunities(args.active,args.through).items()}}
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
