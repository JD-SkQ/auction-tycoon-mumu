"""Compare exact replay and local empirical value sampling per auction room."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from statistics import fmean, quantiles

from mumu_box_value import CATALOG_PATH, read_catalog
from mumu_generic_selfplay import recorded_room_context
from mumu_value_prior import simulated_totals


def checked_total(world, catalog):
    if world is None or len(world.board.slots) != len(world.board.items):
        raise ValueError("无法从图鉴重建盘面")
    for slot, item in zip(world.board.slots, world.board.items, strict=True):
        if (item not in catalog[slot.width, slot.height]
                or (slot.rarity is not None and slot.rarity != item.rarity)
                or (slot.category is not None and slot.category != item.category)):
            raise ValueError("抽到和盘面轮廓、品质或品类冲突的藏品")
    return world.board.total


def distribution_metrics(samples, observed):
    n = len(samples)
    sorted_prices = sorted(samples)
    width = sum((2*index+1-n)*price for index, price in enumerate(sorted_prices))/(n*n)
    cut = quantiles(sorted_prices, n=10, method="inclusive") if n > 1 else [samples[0]]*9
    crps = fmean(fmean(abs(price-actual) for price in sorted_prices)-width for actual in observed)
    return {**simulated_totals(samples, None),
            "80%预测区间":[round(cut[0]),round(cut[-1])], "区间覆盖留出盒数":sum(cut[0] <= value <= cut[-1] for value in observed),
            "分布误差CRPS":round(crps, 2)}


def item_mix(exact, synthetic, draws):
    return {"合成箱中不同图鉴组合数":len(synthetic), "固定总价中不同图鉴组合数":len(exact),
            "每箱项目频率":[{**asdict(item),"固定总价每箱":round(exact[item]/draws, 5),
                             "按场次抽样每箱":round(synthetic[item]/draws, 5)}
                            for item in sorted(exact.keys() | synthetic.keys(), key=lambda item:(item.rarity,item.category,
                                                                                               item.width,item.height,item.price))]}


def upper_grades(counts):
    """Summarize S/Z separately so that a correct mean cannot hide excess rare items."""
    return {grade:{"盘面":len(counts),
                   "含该品质比例":round(fmean(count[grade] > 0 for count in counts), 4) if counts else None,
                   "每盘件数":round(fmean(count[grade] for count in counts), 4) if counts else None}
            for grade in ("S", "Z")}


def validate(folders, prices, audit, draws, *, training_ids=None, validation_ids=None):
    catalog = read_catalog(CATALOG_PATH)
    make, train, test, _, source = recorded_room_context(folders, prices, audit, empirical_mean=True,
                                                         sample_training_boxes=True,
                                                         training_ids=training_ids, validation_ids=validation_ids)
    model_info = source["价值分布"]
    bounds = model_info["训练盘面抽样范围"]
    exact_totals, sampled_totals = [], []
    exact_items, sampled_items = Counter(), Counter()
    exact_grades, sampled_grades, held_grades = [], [], []
    varied = 0
    for index, profile in enumerate(train):
        original, alternative = [], []
        low, high = bounds.get(profile.id, (profile.value, profile.value))
        for repetition in range(draws):
            seed = 7301 + index*13831 + repetition
            from_tape = make(profile, seed, recorded=True)
            sampled = make(profile, seed)
            actual = checked_total(from_tape, catalog)
            generated = checked_total(sampled, catalog)
            if actual != profile.value or not low <= generated <= high:
                raise ValueError("固定总价对照或训练盒价超出约束")
            original.append(actual)
            alternative.append(generated)
            exact_items.update(from_tape.board.items)
            sampled_items.update(sampled.board.items)
            exact_grades.append(Counter(item.rarity for item in from_tape.board.items))
            sampled_grades.append(Counter(item.rarity for item in sampled.board.items))
        exact_totals.extend(original)
        sampled_totals.extend(alternative)
        varied += len(set(alternative)) > 1
    observed = [profile.value for profile in test]
    held_rebuilds = 0
    for profile in test:
        if (world := make(profile, 61871, recorded=True)) is not None:
            if checked_total(world, catalog) != profile.value:
                raise ValueError("留出实际盘面没有使用原始结算价")
            held_rebuilds += 1
            if all(slot.rarity is not None for slot in world.board.slots):
                held_grades.append(Counter(slot.rarity for slot in world.board.slots))
    return {"场次":source["场次"], "训练盘面数":len(train), "留出盘面总价":observed, "可按原价复算的留出盘面数":held_rebuilds,
            "训练录像":source["训练录像"], "留出录像":source["留出录像"],
            "抽样后总价发生变化的训练盘面数":varied, "每盘抽样次数":draws,
            "固定结算总价":distribution_metrics(exact_totals, observed),
            "场次经验分布":distribution_metrics(sampled_totals, observed),
            "高品质分布":{"固定结算总价":upper_grades(exact_grades), "场次经验分布":upper_grades(sampled_grades),
                          "品质完整的实盘留出":upper_grades(held_grades)},
            "单件直接可确认数":model_info["单件唯一可确认数"],
            "单件分布":item_mix(exact_items, sampled_items, len(sampled_totals)), "训练盘面抽样范围":bounds}


def compare_checkpoints(folders, prices, audit, pairs, repeat, *, training_ids=None, validation_ids=None):
    import torch

    from mumu_generic_selfplay import (BargainValuePolicy, SEATS, checkpoint_clue_model, evaluate, load_weights,
                                       seat_aggressions, styled_rule, weight_arrays, with_final_timing)
    from mumu_live_policy import LIVE_PROFIT_AGGRESSION
    from mumu_role_learning import RoleEncoder
    from mumu_role_strategy_eval import ROLES
    from random import Random

    torch.set_num_threads(1)
    documents = {Path(path):torch.load(path, map_location="cpu", weights_only=True) for _, old, new in pairs for path in (old, new)}
    schemas = {model["schema"] for model in documents.values()}
    scales = {model["coin_scale"] for model in documents.values()}
    clocks = {bool(model.get("timed_auction")) for model in documents.values()}
    if len(schemas) != 1 or len(scales) != 1 or len(clocks) != 1:
        raise ValueError("抽样对照须使用相同的模型结构、币值比例和倒计时设置")
    scale = next(iter(scales))
    make, train, test, encoder, info = recorded_room_context(
        folders, prices, audit, coin_scale=scale, empirical_mean=True, read_card_stars=schemas == {2},
        training_ids=training_ids, validation_ids=validation_ids)
    if clocks == {True}:
        make = with_final_timing(make)
    if schemas == {2}:
        encoder = RoleEncoder(encoder.categories, coin_scale=scale)
    clue_limit = max((profile.ordinary_price or 1600 for profile in train), default=1600)

    def rivals(seed):
        return tuple(styled_rule(style, scale, trade=style.level >= 50, clue_limit=clue_limit)
                     for style in seat_aggressions(seed, SEATS-1))

    def strategy(path):
        path = Path(path)
        weights = weight_arrays(load_weights(path, encoder, info["场次"]))
        clue_head = checkpoint_clue_model(documents[path])
        clues = weight_arrays(clue_head) if clue_head is not None else None
        return lambda seed: BargainValuePolicy(encoder, Random(seed), 0, weights, None, allow_paid_clues=True,
                                               allow_clue_auction=True, allow_rush=True, clue_weights=clues,
                                               aggression=LIVE_PROFIT_AGGRESSION)

    policies, contrasts = {}, {}
    for seed, old, new in pairs:
        reference, candidate = f"{seed}/固定总价", f"{seed}/经验分布"
        policies.update({reference:strategy(old), candidate:strategy(new)})
        contrasts[candidate] = {"相对同训练种子固定总价":reference}
    sample = next((world for profile in train if (world := make(profile, 0, recorded=True)) is not None), None)
    if sample is None:
        raise ValueError("找不到可重建的角色测试盘面")
    desired = ("挽昼", "佩洛伊斯") if schemas == {2} else ("通用角色",)
    roles = tuple(role for role in desired if not ROLES[role].high_star_deck or len(sample.decks.private_high) >= 3)
    measurements = {role:evaluate(make, test, policies, repeat, rivals=rivals, roles=dict.fromkeys(policies, ROLES[role]),
                                  comparisons=contrasts)
                    for role in roles}
    return {"场次":info["场次"], "训练盘面":info["训练录像"], "留出盘面":info["留出录像"],
            "按实盘倒计时验证":clocks == {True},
            "每个留出盘面发牌次数":repeat, "缺少已核实技能输入的角色":[role for role in desired if role not in roles],
            "比较":measurements}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--room-prices", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=48)
    parser.add_argument("--training-snapshot", type=Path)
    parser.add_argument("--validation-snapshot", type=Path)
    parser.add_argument("--policy-pair", action="append", nargs=3, metavar=("SEED", "EXACT", "EMPIRICAL"),
                        help="核对同训练种子的固定总价、经验分布续训模型")
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("每个盘面至少抽样两次")
    if bool(args.training_snapshot) != bool(args.validation_snapshot):
        parser.error("训练和留出录像须同时指定")
    split = {key:set(json.loads(path.read_text(encoding="utf-8"))) for key,path in (
        ("training_ids", args.training_snapshot), ("validation_ids", args.validation_snapshot)) if path is not None}
    if args.policy_pair:
        report = compare_checkpoints(args.data, args.room_prices, args.audit, args.policy_pair, args.draws, **split)
    else:
        report = validate(args.data, args.room_prices, args.audit, args.draws, **split)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    if args.policy_pair:
        for role, metrics in report["比较"].items():
            print(role, {name:row["模型平均净收益"] for name, row in metrics.items()}, flush=True)
    else:
        print(json.dumps({name:report[name] for name in ("场次", "训练盘面数", "抽样后总价发生变化的训练盘面数",
                                                         "固定结算总价", "场次经验分布")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
