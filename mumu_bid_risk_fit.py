"""Compare terminal bid-risk predictions on chronologically held-out MuMu recordings."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits

from mumu_elite_forecast_review import RISK_LIMIT, verified_quote_samples
from mumu_elite_match_review import save
from mumu_elite_rollout import EliteRollout, elite_rounds
from mumu_generic_selfplay import paired_interval
from mumu_live_batch import read_journal
from mumu_live_policy import forecast_quantiles
from mumu_market_behavior import wallet_records
from mumu_market_replay import ranked_amounts


PRICE_SCALE = 1_000_000
LADDER_STEPS = 4
RAW = "实盘原始概率"
CALIBRATED = "仅重新校准原始概率"
VISIBLE = "报价与当前可见盘面"
RIVALS = "再使用对手当前报价"


@dataclass(frozen=True)
class QuoteFrame:
    second: float
    clock: int
    own: int
    minimum: int
    costs: tuple[int, ...]
    samples: tuple[float, ...]
    context: tuple[float, ...]
    rivals: tuple[float, ...]

    def raw_probability(self, cost: int) -> float:
        return bisect_left(self.samples, cost) / len(self.samples)

    def features(self, cost: int, include_rivals: bool) -> tuple[float, ...]:
        return (self.raw_probability(cost), cost / PRICE_SCALE, *self.context,
                *(self.rivals if include_rivals else ()))


def recorded_frames(events, opening: int, step: int, entry: int) -> tuple[QuoteFrame, ...]:
    frames = {}
    for row in events:
        clock = row.get("timer")
        if row.get("phase") != "最终拍卖" or type(clock) is not int or not 3 <= clock <= 10:
            continue
        ranks = ranked_amounts(row.get("leaderboard", ()))
        note = row.get("model_bid") or {}
        quote = note.get("target")
        if ranks is None or type(quote) is not int:
            continue
        own = ranks["1P"]
        highest = max(ranks.values())
        if own and own == highest or quote != (highest + step if highest else opening):
            continue
        if bool(own) in frames or not (samples := verified_quote_samples(row, quote, step, entry)):
            continue
        spend = row["this_round_spent"] + entry
        costs = tuple(price + spend for price in range(quote, min(row["wallet"], quote + LADDER_STEPS * step) + 1, step))
        quantiles = forecast_quantiles(samples)
        cells = row.get("cells") or ()
        band = row.get("estimate")
        lower, upper = band if band else (0, 0)
        context = (fmean(samples) / PRICE_SCALE, (quantiles["p90"] - quantiles["p10"]) / PRICE_SCALE,
                   lower / PRICE_SCALE, upper / PRICE_SCALE, len(cells) / 120,
                   sum(cell.get("rarity") in ("S", "Z") for cell in cells) / 120,
                   sum(cell.get("rarity") in ("C", "B", "A", "S", "Z") for cell in cells) / 120,
                   clock / 10, bool(own), spend / PRICE_SCALE)
        peers = sorted((price for seat,price in ranks.items() if seat != "1P"), reverse=True)
        rivals = (peers[0] / PRICE_SCALE, peers[1] / PRICE_SCALE, sum(price > 0 for price in peers) / 3)
        frames[bool(own)] = QuoteFrame(row["seconds"], clock, own, quote, costs, tuple(sorted(samples)), context, rivals)
    return tuple(frames.values())


@dataclass(frozen=True)
class RecordedBox:
    number: int
    identity: str
    truth: int
    frames: tuple[QuoteFrame, ...]


def load_boxes(active: Path, role: str, through: int) -> list[RecordedBox]:
    plan = EliteRollout(active / "新贵场模型发布配置.json", active)
    ledger = wallet_records(plan.folders)
    folders = {folder.name: folder for folder in plan.folders}
    terms = json.loads(Path(plan.data["room_prices"]).read_text(encoding="utf-8"))
    opening, step, entry = (terms[key] for key in ("final_opening", "bid_step", "entry_fee"))
    boxes = []
    for match in elite_rounds(plan.folders):
        accepted = ledger.get(match.key, {})
        number = (accepted.get("goal_net") or {}).get("confirmed_rounds")
        if accepted.get("character") != role or type(number) is not int or number > through:
            continue
        group, name = match.key.split("/", 1)
        if frames := recorded_frames(read_journal(folders[group] / name / "events.jsonl"), opening, step, entry):
            boxes.append(RecordedBox(number, match.key, match.summary["settlement"]["box_value"], frames))
    boxes.sort(key=lambda box: box.number)
    if len(boxes) < 48 or len({box.number for box in boxes}) != len(boxes):
        raise ValueError("需要至少48个同角色、录像可核对且局号唯一的盘面")
    return boxes


def fit_models(boxes: list[RecordedBox]):
    early = [(frame, cost, box.truth < cost, 1 / (len(box.frames) * len(frame.costs)))
             for box in boxes for frame in box.frames for cost in frame.costs]
    targets = np.asarray([label for _, _, label, _ in early])
    weights = np.asarray([weight for _, _, _, weight in early])
    calibration = IsotonicRegression(out_of_bounds="clip").fit(
        [frame.raw_probability(cost) for frame,cost,_,_ in early], targets, sample_weight=weights)
    models = {RAW: lambda frame, costs: [frame.raw_probability(cost) for cost in costs],
              CALIBRATED: lambda frame, costs: calibration.predict([frame.raw_probability(cost) for cost in costs])}
    for name, include_rivals in ((VISIBLE, False), (RIVALS, True)):
        values = [frame.features(cost, include_rivals) for frame,cost,_,_ in early]
        constraints = [1, 1] + [0] * (len(values[0]) - 2)
        model = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=6, min_samples_leaf=24,
                                               l2_regularization=1., monotonic_cst=constraints, random_state=42)
        model.fit(values, targets, sample_weight=weights)
        models[name] = lambda frame, costs, model=model, include_rivals=include_rivals: model.predict_proba(
            [frame.features(cost, include_rivals) for cost in costs])[:, 1]
    return models


def score(records):
    by_box = {}
    for row in records:
        by_box.setdefault(row["局次"], []).append(row)
    results = {}

    def squared_error(row, name):
        return (row["风险"][name] - (row["若中标净收益"] < 0)) ** 2

    for name in records[0]["风险"]:
        scores = [fmean(squared_error(row, name) for row in rows) for rows in by_box.values()]
        deltas = [10_000 * fmean(squared_error(row, name) - squared_error(row, RAW) for row in rows)
                  for rows in by_box.values()]
        accepted = [r for r in records if r["风险"][name] <= RISK_LIMIT]
        results[name] = {"Brier": round(fmean(scores), 5),
                         "相对实盘概率误差差95%区间": [round(bound / 10_000, 5) for bound in paired_interval(deltas)],
                         "过风险门槛的窗口": len(accepted),
                         "其中若中标会亏": sum(row["若中标净收益"] < 0 for row in accepted)}
    return {"独立盘面":len(by_box), "报价窗口":len(records), "结果":results}


def walk_forward(boxes: list[RecordedBox]) -> dict:
    cut = len(boxes) // 2
    remainder = len(boxes) - cut
    boundaries = [cut + remainder * i // 3 for i in range(4)]
    results, observations = {}, []
    for start, end in zip(boundaries, boundaries[1:]):
        models = fit_models(boxes[:start])
        portion = []
        for box in boxes[start:end]:
            for frame in box.frames:
                risks = {}
                for name, predict in models.items():
                    ladder = predict(frame, frame.costs)
                    if np.any(np.diff(ladder) < -1e-8):
                        raise RuntimeError(f"{name} 对同一盘的较高报价给出了更低亏损概率")
                    risks[name] = float(ladder[0])
                portion.append({"局次":box.number, "盘面":box.identity, "决定秒数":frame.second,
                                "倒计时":frame.clock, "本轮已报价":frame.own, "最低报价":frame.minimum,
                                "含费用报价":frame.costs[0], "结算箱价":box.truth,
                                "若中标净收益":box.truth-frame.costs[0], "风险":risks})
        results[f"{boxes[start].number}至{boxes[end-1].number}"] = {"较早的训练盘面":start, **score(portion)}
        observations.extend(portion)
    return {"前向区间":results, "所有留出":score(observations), "逐笔":observations}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--role", required=True)
    parser.add_argument("--through-round", type=int, required=True)
    args = parser.parse_args()
    boxes = load_boxes(args.active, args.role, args.through_round)
    with threadpool_limits(limits=2):
        result = walk_forward(boxes)
    outcome = {"角色":args.role, "冻结截止局":args.through_round, "完整证据盘面":len(boxes),
               "口径":"每盘取首次合法首笔和首次合法跟价的原始估价，最多各一笔。候选只看当时的盘面和当前报价。"
                      "模型只用更早结算训练。训练时同一局的合法报价阶梯合计权重为1，评估只比较录像中当时的最低价。",
               **result}
    save(args.output, outcome)
    print(json.dumps(result["所有留出"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
