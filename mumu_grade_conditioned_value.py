"""Validate whether targeted reveals cause the live estimator to overvalue a box."""

import argparse
from collections import Counter
import json
from math import isclose
from pathlib import Path
from statistics import fmean

import torch

from mumu_box_value import CATALOG_PATH, read_catalog
from mumu_clue_uncertainty import numpy_scalar
from mumu_elite_forecast_review import compare_forecasts, verified_quote_samples
from mumu_elite_rollout import EliteGuide, _event_rows, final_box_and_rivals, read_model_release
from mumu_generic_selfplay import recorded_room_context
from mumu_live_batch import read_journal
from mumu_live_policy import worst_decile
from mumu_market_replay import ranked_amounts, recorded_final_controls
from mumu_royal_rollout import RoyalRollout, royal_validation


VARIANTS = {"实盘原估值": "forecast", "按已知品质取参照": "matched_grade", "混合": "half"}


def verified_support(logged, reconstructed) -> bool:
    return len(logged) == len(reconstructed) and all(
        isclose(a, b, rel_tol=0, abs_tol=.01) for a, b in zip(sorted(logged), sorted(reconstructed), strict=True)
    )


def quote_checks(guide: EliteGuide, events, rules, truth: int, tail_guard) -> tuple[list[dict], int]:
    step, opening, fee = (rules[key] for key in ("bid_step", "final_opening", "entry_fee"))
    cases = {}
    discrepancies = set()
    for event in recorded_final_controls(events):
        if not event.get("model_clue") or event.get("auction_award"):
            guide.observe(event)
        timer = event.get("timer")
        if (event.get("phase") != "最终拍卖" or type(timer) is not int or not 3 <= timer <= 14
                or not (ranks := ranked_amounts(event.get("leaderboard", ())))):
            continue
        follow = ranks["1P"] > 0
        if follow in cases:
            continue
        high = max(ranks.values())
        price = high + step if high else opening
        logged = verified_quote_samples(event, price, step, fee)
        if logged is None:
            continue
        recreated = guide.box_values(event)
        if not verified_support(logged, recreated):
            discrepancies.add(follow)
            continue
        grade = guide.box_values(event, item_baseline_by_grade=True)
        half = (*logged, *grade)
        cost = event["model_bid"]["if_won_total_cost"]
        width, loss_steps = tail_guard
        risk = {}
        for name, values in zip(VARIANTS, (logged, grade, half), strict=True):
            widened = guide.wider_risk_values(event, values, width)
            loss = fmean(value < cost for value in values)
            wide_loss = fmean(value < cost for value in widened)
            tail = worst_decile(widened) - cost
            risk[name] = {"中标亏损概率": round(loss, 4), "宽区间最差一成均值": round(tail),
                          "宽区间中标亏损概率": round(wide_loss, 4),
                          "通过风险门槛": max(loss, wide_loss) <= .225 and tail >= -step * loss_steps}
        revealed = guide.clues.board_memory.items(guide.visible.latest_board, guide.catalog)
        cases[follow] = {"follow": follow, "target": truth, "quote_cost": cost, "quote": price, "floor": 0,
                         "frame": event.get("image"), "forecast": logged, "matched_grade": grade, "half": half,
                         "已见品质": dict(Counter(item.rarity or "未确认品质" for item in revealed)), "风控": risk}
    return list(cases.values()), len(discrepancies - cases.keys())


def run(active: Path, through: int, split: int, release_path: Path | None = None) -> dict:
    plan = RoyalRollout(active / "富豪场模型发布配置.json", active)
    games = plan.rounds()
    release = read_model_release(release_path or Path(plan.data["release"]))
    approval = royal_validation(release, {match.key for match in games})
    if not release or not approval or plan.tail_guard is None:
        raise ValueError("缺少已验收的富豪场模型或终拍风控配置")
    digest = release["model_sha256"]
    trained = set(release["completed_real_rounds_at_training"])
    prices = Path(plan.data["room_prices"])
    rules = json.loads(prices.read_text(encoding="utf-8"))
    seed = torch.load(release["model"], map_location="cpu", weights_only=True)
    make, training, _, encoder, info = recorded_room_context(
        list(plan.folders), prices, Path(plan.data["layout_audit"]), coin_scale=seed["coin_scale"],
        training_ids=trained, validation_ids=set(approval["held_out"]), empirical_mean=True, read_card_stars=True,
    )
    print("已重建模型使用的藏品图鉴先验", flush=True)
    prior = make(training[0], 0, recorded=True).prior
    catalog = read_catalog(CATALOG_PATH)
    journal = read_journal(active / "batch.jsonl")
    starts = {row["folder"]: row for row in journal if row["event"] == "开始一局"}
    ends = {row["folder"]: row for row in journal if row["event"] == "完成一局"}
    rows = []
    mismatches = 0
    for index, match in enumerate(games):
        name = Path(match.key).name
        end = ends.get(name, {})
        start = starts.get(name, {})
        number = (end.get("goal_net") or {}).get("confirmed_rounds")
        truth = match.summary["settlement"]["box_value"]
        if (type(number) is not int or number > through or (start.get("royal_rollout") or {}).get("trained_model") != digest
                or match.key in trained or type(truth) is not int or truth <= 0
                or truth != (end.get("settlement") or {}).get("box_value") or match.summary.get("recording_continuation")):
            continue
        totals, _ = final_box_and_rivals(game.summary for game in games[:index])
        guide = EliteGuide(encoder, None, prior, catalog, info["盲盒估值先验"], 0, totals=totals,
                           role=start.get("character") or "通用角色", opening=rules["final_opening"],
                           step=rules["bid_step"], jump=rules["large_raise"], forecast_width=plan.forecast_width)
        cases, difference = quote_checks(guide, list(_event_rows(active / name / "events.jsonl")),
                                         rules, truth, plan.tail_guard)
        mismatches += difference
        settled_pieces = (match.summary.get("settlement_layout") or {}).get("items", ())
        grades = dict(Counter(item["rarity"] for item in settled_pieces)) if settled_pieces else None
        for case in cases:
            case.update(number=number, match=match.key, 结算品质=grades,
                        该报价实际中标=(match.summary["settlement"].get("own_won") is True
                                   and match.summary["settlement"].get("winner_cost") == case["quote_cost"]))
            rows.append(case)
    if not rows:
        raise ValueError("未能复现任何实盘报价的原始估值")
    groups = {}
    diagnosis = {837, 868}
    for label, subset in (("较早", [row for row in rows if row["number"] <= split and row["number"] not in diagnosis]),
                          ("后段", [row for row in rows if row["number"] > split and row["number"] not in diagnosis])):
        groups[label] = {}
        for stage, follow in (("首笔", False), ("跟价", True)):
            cases = [row for row in subset if row["follow"] == follow]
            groups[label][stage] = {"盘面数": len(cases), "预测对照": compare_forecasts(cases, VARIANTS),
                                    "两道风险门槛放行且成交会亏": {
                                        model: sum(row["风控"][model]["通过风险门槛"] and row["target"] < row["quote_cost"]
                                                   for row in cases) for model in VARIANTS}}
    return {"场次": "富豪场", "模型": digest, "冻结至": through, "分段局次": split,
            "估值无法独立复原的阶段数": mismatches,
            "口径": "每局各取最早可核实且可复原原估值的一笔首次报价和一次跟价。"
                    "候选仅改变用已见藏品对整箱估价时的参照价格。确认的线索、实盘估值分布宽度、"
                    "参考估值界限和风险门槛相同。实际结算只用于核验。"
                    "提出假设时先检查的第837、868局单独保留在逐笔证据，排除于汇总评估。", "结果": groups, "逐笔": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", required=True, type=Path)
    parser.add_argument("--through", required=True, type=int)
    parser.add_argument("--split", required=True, type=int)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = run(args.active, args.through, args.split, args.release)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=numpy_scalar) + "\n", encoding="utf-8")
    print(json.dumps(result["结果"], ensure_ascii=False, indent=2, default=numpy_scalar))


if __name__ == "__main__":
    main()
