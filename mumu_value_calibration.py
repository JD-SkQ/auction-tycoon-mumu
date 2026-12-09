"""Compare full-box estimates using only information available before the final bid."""

from __future__ import annotations

import argparse
from bisect import bisect_left
import json
from math import sqrt
from pathlib import Path
from statistics import fmean, quantiles

import numpy as np

from mumu_elite_rollout import EliteGuide, EliteRollout, PublicClueRollout, elite_rounds
from mumu_live_batch import AUTOPLAY_RECORDS, read_journal
from mumu_live_policy import rescale_forecast


def replay_inputs(guide, row, band, prior):
    center, evidence = guide.clues.estimate(guide.visible.latest_board, prior, guide.prior, guide.catalog)
    lo, hi = band or (0, 0)
    rarity = guide.visible.latest_board.get("cells", ())
    premium_cells = sum(cell.get("rarity") in ("S", "Z") for cell in rarity)
    observed = np.asarray([center/prior-1, min(2,lo/prior), min(4,hi/prior),
                           evidence/8, len(rarity)/120,premium_cells/12], dtype=np.float64)
    offsets = (total-prior for total in guide.totals)
    values = [max(lo,center+offset/max(1,evidence)**.5) for offset in offsets]
    plain = fmean(values)
    bounded = fmean(min(hi,value) for value in values) if band else plain
    return observed, center, bounded, plain


def sample_history(rows, new_guide, *, opening, step, entry_fee, limit=100):
    known, samples = [], []
    for index,(path, actual, role) in enumerate(rows):
        if len(known) >= 8 and index >= len(rows)-limit:
            before = tuple(known)
            prior = fmean(before)
            guide = new_guide(role, before)
            band = None
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                text = ""
            for line in text.splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if row.get("model_bid") or row.get("model_clue"):
                    continue
                guide.observe(row)
                if row["phase"] != "最终拍卖":
                    continue
                if row.get("estimate"):
                    band = row["estimate"]
                if type(row.get("timer")) is not int or not 0 < row["timer"] <= 10:
                    continue
                if not row.get("my_bid_panel") or not guide.totals:
                    continue
                x, center, bounded, plain = replay_inputs(guide,row,band,prior)
                forecast = guide.box_values({**row, "estimate": band})
                panel = row["my_bid_panel"]
                highest, spent = panel.get("highest"), row.get("this_round_spent")
                ranks = {rank.get("seat"): rank.get("amount") for rank in row.get("leaderboard", ())}
                cost = None
                if (type(highest) is int and type(spent) is int and spent >= 0
                        and set(ranks) == {"1P", "2P", "3P", "4P"}
                        and all(type(amount) is int and amount >= 0 for amount in ranks.values())
                        and highest == max(ranks.values())):
                    cost = (highest + step if highest else opening) + spent + entry_fee
                lower_bound = max(band[0] if band else 0, guide.clues.selector_price_floor(guide.prior))
                samples.append({"match":f"{path.parent.parent.name}/{path.parent.name}",
                                "target":actual,"prior":prior,"reference":band,"seconds_left":row["timer"],
                                "center":center,"bounded":bounded,"plain":plain,"features":x.tolist(),
                                "forecast":forecast,"floor":lower_bound,"quote_cost":cost})
                break
        known.append(actual)
    return samples


def statistics(predictions, actual):
    error = np.asarray(predictions)-np.asarray(actual)
    return {"盘面":len(error),"平均偏差":round(float(np.mean(error))),
            "平均绝对误差":round(float(np.mean(np.abs(error)))),
            "均方根误差":round(sqrt(float(np.mean(error**2))))}


def fit_ridge(rows, penalty):
    matrix = np.asarray([r["features"] for r in rows])
    averages = matrix.mean(axis=0)
    scales = np.maximum(matrix.std(axis=0),.05)
    x = np.column_stack((np.ones(len(rows)), (matrix-averages)/scales))
    target = np.asarray([(r["target"]-r["prior"])/r["prior"] for r in rows])
    cost = np.diag([0]+[penalty]*(x.shape[1]-1))
    weights = np.linalg.solve(x.T@x+cost,x.T@target)
    return {"校准系数":weights.tolist(),"特征均值":averages.tolist(),"特征尺度":scales.tolist()}


def predict_ridge(model, rows):
    intercept,*weights = model["校准系数"]
    means,scales = np.asarray(model["特征均值"]),np.asarray(model["特征尺度"])
    return [max(0,r["prior"]*(1+intercept+((np.asarray(r["features"])-means)/scales)@weights)) for r in rows]


def distribution_scores(rows, width):
    errors, covered, below, above, brier = [], [], [], [], []
    for row in rows:
        raw = row["forecast"]
        truth = row["target"]
        if len(raw) == 1:
            continue
        values = sorted(rescale_forecast(tuple(raw), width, row["floor"]))
        count = len(values)
        divergence = sum((2 * i + 1 - count) * value for i, value in enumerate(values)) / count**2
        errors.append(fmean(abs(value-truth) for value in values) - divergence)
        deciles = quantiles(values, n=10, method="inclusive")
        low, high = deciles[0], deciles[-1]
        covered.append(low <= truth <= high)
        below.append(truth < low)
        above.append(truth > high)
        if (cost := row["quote_cost"]) is not None:
            loss_probability = bisect_left(values, cost) / count
            brier.append((loss_probability - (truth < cost))**2)
    return {"盘面":len(errors),"已知精准总价的盘面":len(rows)-len(errors),
            "CRPS":round(fmean(errors), 2) if errors else None,
            "P10至P90实测覆盖":round(fmean(covered), 4) if covered else None,
            "低于P10":sum(below),"高于P90":sum(above),"可核对最小报价":len(brier),
            "中标亏损概率Brier分数":round(fmean(brier), 5) if brier else None}


def compare(rows):
    if len(rows) < 18:
        raise ValueError("需要至少18幅有终拍前线索和结算价的真实盘面")
    final_count = max(6,len(rows)//4)
    middle_count = max(4,(len(rows)-final_count)//4)
    train, validate, held = (rows[:-final_count-middle_count],rows[-final_count-middle_count:-final_count],rows[-final_count:])
    options = (4,12,40)
    validation = {}
    for penalty in options:
        estimator = fit_ridge(train,penalty)
        validation[penalty] = statistics(predict_ridge(estimator,validate),[r["target"] for r in validate])
    penalty = min(options,key=lambda x:validation[x]["均方根误差"])
    estimator = fit_ridge([*train,*validate],penalty)
    actual = [r["target"] for r in held]
    results = {name:statistics([r[key] for r in held],actual)
               for name,key in (("现行参考价硬范围","bounded"),("参考价只取下界","plain"),("前序均值","prior"))}
    results["岭回归校准"] = statistics(predict_ridge(estimator,held),actual)
    widths = (1., 1.15, 1.30, 1.50, 1.75, 2.)
    distribution_fit = {width:distribution_scores([*train,*validate],width) for width in widths}
    width = min(widths,key=lambda option:distribution_fit[option]["CRPS"]) if distribution_fit[1.]["盘面"] else 1.
    return {"训练盘面":[r["match"] for r in train],"选参盘面":[r["match"] for r in validate],
            "独立复核盘面":[r["match"] for r in held],"岭回归正则系数":penalty,"选参结果":validation,"校准模型":estimator,
            "独立复核":results,"推荐":min(results,key=lambda name:results[name]["均方根误差"]),
            "估值区间统计":{"有范围":sum(bool(r["reference"]) for r in rows),
                          "超出上界":sum(r["target"]>r["reference"][1] for r in rows if r["reference"]),
                          "跌破下界":sum(r["target"]<r["reference"][0] for r in rows if r["reference"])},
            "区间校准":{"早期盘面选参":distribution_fit,"选定宽度倍率":width,
                        "独立留出":{"原策略":distribution_scores(held,1.),"按早期盘面校准":distribution_scores(held,width)},
                        "说明":"沿用原估价分布的均值，调整样本与均值的距离。保留当时可见的价值下界，精准总价局单列。"
                               "CRPS和Brier越低越好。"},
            "回放样本":[{key:value for key,value in row.items() if key != "forecast"} for row in rows]}


def public_rows(folders):
    for folder in folders:
        for row in read_journal(folder/"batch.jsonl"):
            if row.get("event") != "完成一局" or row.get("room","大众场") != "大众场":
                continue
            settlement = row.get("settlement") or {}
            value = settlement.get("box_value")
            if type(value) is int and value > 0 and type(settlement.get("my_delta")) is int:
                yield folder/row["folder"]/"events.jsonl",value,row.get("character") or "通用角色"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active",type=Path,required=True)
    parser.add_argument("--room",choices=("新贵场","大众场"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    active = args.active.resolve()
    config = active/f"{args.room}模型发布配置.json"
    rollout_config = json.loads(config.read_text(encoding="utf-8"))
    rules = json.loads(Path(rollout_config["room_prices"]).read_text(encoding="utf-8"))
    if args.room == "新贵场":
        rollout = EliteRollout(config,active)
        policy, _ = rollout.policy(2_000_000,[],role="挽昼")
        if policy.guide is None:
            raise ValueError("没有可用于录像复算的模型")
        lookup = {folder.name:folder for folder in rollout.folders}
        rows = []
        for row in elite_rounds(rollout.folders):
            folder, name = row.key.split("/",1)
            value = row.summary["settlement"].get("box_value")
            if not row.summary.get("recording_continuation") and type(value) is int and value>0:
                rows.append((lookup[folder]/name/"events.jsonl",value,row.summary.get("lobby_role") or "通用角色"))
    else:
        rollout = PublicClueRollout(config,active)
        rollout.guide(AUTOPLAY_RECORDS,"挽昼")
        rows = list(public_rows((AUTOPLAY_RECORDS,active)))

    def make(role, totals):
        return EliteGuide(*rollout.parts,0,role=role,totals=totals,reference_lower_only=True)

    result = compare(sample_history(rows,make,opening=rules["final_opening"],step=rules["bid_step"],
                                    entry_fee=rules["entry_fee"] if args.room == "新贵场" else 0))
    result["场次"] = args.room
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k not in ("训练盘面","选参盘面","独立复核盘面","回放样本")},
                     ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
