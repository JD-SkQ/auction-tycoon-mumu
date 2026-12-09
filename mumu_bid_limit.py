"""Evaluate a reserve against overestimation before committing to a bid."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
from math import ceil
from pathlib import Path
from random import Random
from statistics import fmean

from mumu_auction_rl import (
    Decision, DoubleQ, Observation, calibrate_recordings, joint_market_scenarios, jump_stress_scenarios,
    load_validated_model, score,
)
from mumu_auction_sim import ClueObservation, fit, read_samples, save_report, with_catalog_prior
from mumu_bid_windows import ExecutionWindows, recorded_windows
from mumu_box_value import match_order


@dataclass(frozen=True)
class BoxPriceCalibration:
    mean_estimate: float
    mean_value: float
    slope: float
    residuals: tuple[float, ...]

    def price(self, estimate: float, quantile: float | None = None) -> float:
        prediction = self.mean_value + self.slope * (estimate - self.mean_estimate)
        if quantile is not None:
            prediction += self.residuals[ceil(quantile * len(self.residuals)) - 1]
        return prediction


def fit_box_calibration(path: Path, last_training: int) -> BoxPriceCalibration:
    pairs = []
    for sample in read_samples([path]):
        name = sample.id.rsplit("/", 1)[-1]
        if match_order(name)[0] > last_training:
            continue
        notes = json.loads((path / name / "summary.json").read_text(encoding="utf-8")).get("model_bids", ())
        quote = next((row for row in notes if type(row.get("estimate")) is int and type(row.get("fees")) is int), None)
        if quote is not None:
            pairs.append((quote["estimate"], sample.value))
    if len(pairs) < 2:
        raise ValueError("估值校准需要较早录像中的首次真实估值和结算")
    mean_estimate, mean_value = (fmean(values) for values in zip(*pairs, strict=True))
    variance = fmean((estimate - mean_estimate)**2 for estimate, _ in pairs)
    covariance = fmean((estimate - mean_estimate) * (value - mean_value) for estimate, value in pairs)
    # Shrink weak correlations toward the mean of the observed settlement values.
    slope = max(0., covariance / (variance + 20_000**2))
    residuals = sorted(value - (mean_value + slope * (estimate - mean_estimate)) for estimate, value in pairs)
    return BoxPriceCalibration(mean_estimate, mean_value, slope, tuple(residuals))


@dataclass(frozen=True)
class PriceLimit:
    strategy: DoubleQ
    reserve: int | None
    calibration: BoxPriceCalibration | None = None
    quantile: float | None = None

    def __getattr__(self, name):
        return getattr(self.strategy, name)

    def choose(self, observation: Observation | ClueObservation, rng: Random, epsilon: float) -> Decision:
        cap = None
        if isinstance(observation, Observation) and (self.reserve is not None or self.calibration is not None):
            value = (observation.estimate if self.calibration is None else
                     self.calibration.price(observation.estimate, self.quantile))
            cap = max(0, int(value) - observation.fees - (self.reserve or 0))
        return self.strategy.choose(observation, rng, epsilon, maximum_price=cap)


def error_reserves(forecasts: list[dict], training_ids: set[str]) -> list[int | None]:
    errors = sorted(max(0, row["estimates"][-1] - row["value"])
                    for row in forecasts if row["recording"] in training_ids)
    if not errors:
        raise ValueError("训练录像中缺少可用于估值校准的样本")
    amounts = {0}
    for q in (.50, .75, .90):
        amounts.add(5_000*ceil(errors[ceil(q*len(errors))-1] / 5_000))
    return [None, *sorted(amounts)]


def rows_by_recording(scenarios, learned: list[int], baseline: list[int]) -> list[dict]:
    grouped = {}
    for (scenario, _), new, old in zip(scenarios, learned, baseline, strict=True):
        grouped.setdefault(scenario.recording_id, []).append(new-old)
    return [{"recording": key, "mean_delta": round(fmean(values)), "simulations": len(values)}
            for key, values in sorted(grouped.items())]


def evaluate(args: argparse.Namespace) -> dict:
    policy, metadata, _ = load_validated_model(args.model, args.training_report, (args.data,), args.layout_audit)
    samples = read_samples([args.data])
    if policy.clocked:
        samples = [sample for sample in samples if sample.market_offers is not None]
    split = len(samples) - max(2, len(samples)//4)
    if split < 7:
        raise ValueError("需要至少七局训练录像及独立留出的结算")
    train, held_out = samples[:split], samples[split:]
    train_ids, held_ids = ({item.id for item in group} for group in (train, held_out))
    if held_ids.intersection(metadata["training_recording_ids"]):
        raise ValueError("模型训练录像与本次留出录像重叠")
    evaluation_layouts = args.evaluation_layout_audit or args.layout_audit
    fit_model = with_catalog_prior(fit(train), evaluation_layouts, semantic_clues=True)
    timing = replace(ExecutionWindows.from_windows(recorded_windows(args.data), train_ids), clocked_market=policy.clocked)
    calibration = calibrate_recordings(args.data, evaluation_layouts)
    reserves = error_reserves(calibration["matches"], train_ids)
    recorded_weight = metadata.get("recorded_value_fraction", 0.)

    def run(margin, worlds):
        return score(PriceLimit(policy, margin), worlds, one_own_bid=True, execution=timing)

    tuning = joint_market_scenarios(fit_model, policy, args.games, args.seed)
    tuning_jumps = jump_stress_scenarios(tuning, args.seed+1)
    tuning_observed = (joint_market_scenarios(fit_model, policy, args.games, args.seed, observed_box_value=True)
                       if recorded_weight else None)
    rows = []
    for margin in reserves:
        normal, _ = run(margin, tuning)
        jump, _ = run(margin, tuning_jumps)
        utility = fmean(item["mean_net"]-.15*item["std_net"] for item in (normal, jump))
        row = {"reserve": margin, "base": normal, "jump": jump}
        if tuning_observed is not None:
            observed, _ = run(margin, tuning_observed)
            utility = (1-recorded_weight)*utility + recorded_weight*(observed["mean_net"]-.15*observed["std_net"])
            row["recorded_box_values"] = observed
        rows.append({**row, "selection_score": round(utility, 2)})
    chosen = max(rows, key=lambda row: row["selection_score"])["reserve"]
    test_model = replace(fit_model, samples=tuple(held_out))
    normal = joint_market_scenarios(test_model, policy, args.games, args.seed+202)
    observed = joint_market_scenarios(test_model, policy, args.games, args.seed+202, observed_box_value=True)
    studies = {}
    for name, worlds in (("catalog_and_prior", normal), ("rival_jumps", jump_stress_scenarios(normal, args.seed+203)),
                         ("recorded_box_values", observed)):
        base, plain = run(None, worlds)
        limited, revised = run(chosen, worlds)
        paired = rows_by_recording(worlds, revised, plain)
        studies[name] = {"selected": limited, "unrestricted": base,
                         "mean_delta": round(fmean(a-b for a,b in zip(revised, plain, strict=True))),
                         "profiles_improved": sum(row["mean_delta"] > 0 for row in paired),
                         "profiles_worsened": sum(row["mean_delta"] < 0 for row in paired),
                         "per_recording": paired}
    return {
        "model_sha256": metadata["model_sha256"], "training_recordings": [s.id for s in train],
        "held_out_recordings": [s.id for s in held_out], "simulations_per_comparison": args.games,
        "selection_note": "根据较早录像的估值误差产生候选预留额，只在模拟训练档案上选取。",
        "clocked_market": policy.clocked, "tuning_weight_recorded_box_values": recorded_weight,
        "selected_reserve": chosen, "tuning": rows, "validation": studies,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="评估最终出价保留估值误差的策略")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--training-report", required=True, type=Path)
    parser.add_argument("--layout-audit", required=True, type=Path)
    parser.add_argument("--evaluation-layout-audit", type=Path, help="仅用于对照模拟与校准的较新盘面核对结果")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--games", type=int, default=4_000)
    parser.add_argument("--seed", type=int, default=4083)
    args = parser.parse_args()
    if args.games < 2:
        parser.error("至少需要两场模拟")
    try:
        report = evaluate(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    save_report(report, args.output)
    print("预留额", report["selected_reserve"])
    for name, study in report["validation"].items():
        print(name, study["mean_delta"], study["profiles_improved"], study["profiles_worsened"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
