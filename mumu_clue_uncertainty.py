"""Test whether identified attributes improve calibration of live box-price forecasts."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from math import exp, isfinite, log1p
from pathlib import Path
from statistics import fmean, median, pvariance

import numpy as np

from mumu_box_value import CATALOG_PATH, read_catalog
from mumu_clue_sim import item_keys
from mumu_elite_forecast_review import compare_forecasts, verified_quote_samples
from mumu_elite_rollout import EliteGuide, _event_rows, verified_room_rounds
from mumu_generic_selfplay import paired_interval
from mumu_market_behavior import wallet_records
from mumu_market_replay import ranked_amounts, recorded_final_controls


BASE = "实盘原估值"
POOL = "前序误差校准"
COUNT = "前序误差及盘面数量"
ATTRIBUTES = "前序误差及已识别字段"
QUANTILES = tuple(i/20 for i in range(1, 20))
VARIANTS = {BASE:"forecast", "只做等分位抽样":"quantiles", POOL:"pooled", COUNT:"by_count", ATTRIBUTES:"by_attribute"}


class AttributeEvidence:
    """Measure how much the observed fields narrow the catalogue price candidates."""

    def __init__(self, catalog):
        pools = defaultdict(list)
        for item in {item for items in catalog.values() for item in items}:
            for key in item_keys((item.width, item.height), item.rarity, item.category):
                pools[key].append(log1p(item.price))
        variance = pvariance(pools[()])
        self.information = {key:max(0., 1-pvariance(values)/variance)*len(values)/(len(values)+6)
                            for key,values in pools.items()} if variance else {}

    def item_information(self, item) -> float:
        if item.known_price is not None:
            return 1.
        return next((self.information[key] for key in item_keys(item.shape,item.rarity,item.category)
                     if key in self.information), 0.)

    def features(self, items, numbers) -> tuple[float, float, float]:
        private_items = tuple(items)
        mass = sum(self.item_information(item) for item in private_items)
        return log1p(len(private_items)), log1p(len(numbers)), mass/max(1, len(private_items))


def live_rows(active: Path, room: str, through: int, rules: dict) -> list[dict]:
    catalog = read_catalog(CATALOG_PATH)
    evidence = AttributeEvidence(catalog)
    ledger = wallet_records([active])
    step, opening, fee = (rules[key] for key in ("bid_step", "final_opening", "entry_fee"))
    rows = []
    for match in verified_room_rounds((active,), room):
        result = match.summary["settlement"]
        receipt = ledger.get(match.key, {})
        number = (receipt.get("goal_net") or {}).get("confirmed_rounds")
        if (type(number) is not int or number > through or match.summary.get("recording_continuation")
                or type(target := result.get("box_value")) is not int or target <= 0
                or (receipt.get("settlement") or {}).get("box_value") != target):
            continue
        path = active / match.key.split("/", 1)[1] / "events.jsonl"
        guide = EliteGuide(None, None, None, catalog, 0, 0, opening=opening, step=step,
                           jump=rules["large_raise"], role=match.summary.get("lobby_role") or "通用角色")
        events = list(_event_rows(path))
        found = set()
        for event in recorded_final_controls(events):
            if not event.get("model_clue") or event.get("auction_award"):
                guide.observe(event)
            if (event.get("phase") != "最终拍卖" or type(timer := event.get("timer")) is not int or not 3 <= timer <= 14
                    or not (note := event.get("model_bid")) or not (ranks := ranked_amounts(event.get("leaderboard", ())))):
                continue
            follow = ranks["1P"] > 0
            if follow in found:
                continue
            highest = max(ranks.values())
            price = highest+step if highest else opening
            if (values := verified_quote_samples(event, price, step, fee)) is None:
                continue
            found.add(follow)
            items = guide.clues.board_memory.items(guide.visible.latest_board, catalog)
            numbers = tuple(guide.clues.confirmed_numbers())
            raw_floor = (event.get("estimate") or (0,))[0]
            z_floor = note.get("confirmed_z_value_floor") or 0
            bounds = [bound for bound in (raw_floor,z_floor) if type(bound) in (int,float) and isfinite(bound)]
            floor = float(max([sum(item.known_price or 0 for item in items), *bounds]))
            rows.append({"number":number, "match":match.key, "follow":follow, "target":target, "forecast":values,
                         "floor":floor, "step":step, "quote_cost":note["if_won_total_cost"],
                         "features":evidence.features(items,numbers),
                         "items":len(items), "rarities":sum(item.rarity is not None for item in items),
                         "categories":sum(item.category is not None for item in items),
                         "frame":event.get("image"), "clock":timer})
            if len(found) == 2:
                break
    return sorted(rows,key=lambda row:(row["number"],row["follow"]))


def forecast_scale(values, step):
    low, middle, high = np.quantile(values,(.1,.5,.9))
    return float(middle), max(step, middle-low), max(step, high-middle)


@dataclass(frozen=True)
class ResidualCalibration:
    columns: int
    center: tuple[float, ...]
    scale: tuple[float, ...]
    slopes: tuple[float, ...]
    residuals: tuple[float, ...]

    def multiplier(self, features) -> float:
        if not self.columns:
            return 1.
        standardized = (np.asarray(features[:self.columns])-self.center)/self.scale
        return exp(float(np.clip(standardized @ self.slopes,-.5,.5)))

    def forecast(self, values, floor, step, features) -> tuple[float, ...]:
        middle, lower, upper = forecast_scale(values,step)
        multiplier = self.multiplier(features)
        empirical = tuple(max(floor, middle+residual*multiplier*(lower if residual < 0 else upper))
                          for residual in self.residuals)
        # Keep the logged forecast's shape in half the samples.
        return (*map(float,np.quantile(values,QUANTILES)), *empirical)


def fit(rows, columns: int) -> ResidualCalibration:
    residuals = []
    for row in rows:
        middle, lower, upper = forecast_scale(row["forecast"],row["step"])
        error = row["target"]-middle
        residuals.append(error/(lower if error < 0 else upper))
    if not columns:
        return ResidualCalibration(0,(),(),(),tuple(map(float,np.quantile(residuals,QUANTILES))))
    features = np.asarray([row["features"][:columns] for row in rows])
    center = features.mean(axis=0)
    scale = np.maximum(features.std(axis=0),.12)
    standardized = (features-center)/scale
    deviations = np.log(.15+np.abs(np.asarray(residuals)-median(residuals)))
    slopes = np.linalg.solve(standardized.T @ standardized+32*np.eye(columns),
                             standardized.T @ (deviations-deviations.mean()))
    adjusted = residuals/np.exp(np.clip(standardized @ slopes,-.5,.5))
    return ResidualCalibration(columns,tuple(map(float,center)),tuple(map(float,scale)),tuple(map(float,slopes)),
                               tuple(map(float,np.quantile(adjusted,QUANTILES))))


def crps(values, actual) -> float:
    sorted_values = sorted(values)
    count = len(sorted_values)
    separation = sum((2*index-count+1)*value for index,value in enumerate(sorted_values))/count**2
    return fmean(abs(value-actual) for value in sorted_values)-separation


def evaluate(rows, split_number: int | None = None):
    games = sorted({row["number"] for row in rows})
    if len(games) < 20:
        raise ValueError("缺少20局有报价和结算可核对的录像")
    cutoff = split_number if split_number is not None else games[(2*len(games))//3-1]
    training = [row for row in rows if row["number"] <= cutoff and not row["follow"]]
    if len(training) < 16:
        raise ValueError("训练期的首笔报价太少")
    models = {key:fit(training,columns) for key,columns in (("pooled",0),("by_count",2),("by_attribute",3))}
    result = {}
    for follow, label in ((False,"首笔"),(True,"跟价")):
        test = [row for row in rows if row["number"] > cutoff and row["follow"] == follow]
        for row in test:
            row["quantiles"] = tuple(map(float,np.quantile(row["forecast"],QUANTILES)))
            for key,model in models.items():
                row[key] = model.forecast(row["forecast"],row["floor"],row["step"],row["features"])
        attribute_delta = [crps(row["by_attribute"],row["target"])-crps(row["by_count"],row["target"]) for row in test]
        result[label] = {"独立盘面":len(test), "实测箱价低于当时下界":sum(row["target"]<row["floor"] for row in test),
                         "加入字段相对只用数量的CRPS差":round(fmean(attribute_delta),2) if test else None,
                         "加入字段相对只用数量的CRPS差95%区间":paired_interval(attribute_delta) if len(test)>1 else None,
                         "分布与报价风险":compare_forecasts(test,VARIANTS), "逐盘":test}
    return {"拟合截止实盘局":cutoff,"拟合首笔数":len(training),"前序模型":{name:asdict(model) for name,model in models.items()},
            "拟合录像":[row["match"] for row in training],"验证":result}


def numpy_scalar(value):
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError(f"报告不支持 {type(value).__name__}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", type=Path, required=True)
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit-through", type=int)
    args = parser.parse_args()
    report = {"口径":"只用当时日志中能按榜单、钱包、费用和亏损概率独立核对的报价。"
                       "每场用时间前段的首笔拟合，后段首次与跟价分别验收。"
                       "每个方案保留一半实盘估值样本。字段方案额外用已识别的轮廓、品质与品类减少图鉴价格的离散度。",
              "冻结截止":args.through,"场次":{}}
    for room in ("新贵场", "富豪场"):
        config = json.loads((args.active/f"{room}模型发布配置.json").read_text(encoding="utf-8"))
        rules = json.loads(Path(config["room_prices"]).read_text(encoding="utf-8"))
        rows = live_rows(args.active,room,args.through,rules)
        print(room,"可核对报价",len(rows), flush=True)
        report["场次"][room] = evaluate(rows,args.fit_through)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,default=numpy_scalar)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
