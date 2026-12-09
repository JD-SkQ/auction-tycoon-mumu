"""Measure the effect of permitting a Royal player to rush on matched auctions."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean

import torch

from mumu_auction_opponent_styles import extreme_assignments, extreme_opponent
from mumu_generic_selfplay import (
    RUSH, SEATS, BargainValuePolicy, RoleSkills, checkpoint_clue_model, load_weights, paired_interval,
    recorded_room_context, seat_aggressions, styled_rule, weight_arrays,
)
from mumu_live_policy import LIVE_PROFIT_AGGRESSION
from mumu_role_learning import RoleEncoder
from mumu_role_strategy_eval import ROLES


def pair(world, seat, role, stress, encoder, weights, clues, entry_fee, clue_limit):
    seed = world.seed
    contenders = [rival for rival in range(SEATS) if rival != seat]
    styles = seat_aggressions(seed)
    extremes = extreme_assignments(seed, contenders, stress)
    roles = tuple(role if rival == seat else RoleSkills() for rival in range(SEATS))

    def play(allow_rush):
        policies = []
        for rival in range(SEATS):
            if rival == seat:
                policies.append(BargainValuePolicy(encoder, Random(seed), 0, weights, None, allow_paid_clues=True,
                                                  allow_clue_auction=True, allow_rush=allow_rush, entry_fee=entry_fee,
                                                  clue_weights=clues, aggression=LIVE_PROFIT_AGGRESSION))
                continue
            style = styles[rival]
            policy = styled_rule(style, encoder.coin_scale, trade=style.level >= 50, clue_limit=clue_limit)
            if rival in extremes:
                policy = extreme_opponent(policy, extremes[rival], seed, rival, seat)
            policies.append(policy)
        match = world.replay(roles=roles)
        return match, match.run(tuple(policies))

    early, allowed = play(True)
    later, waiting = play(False)
    own_rush = next((event for event in allowed.actions if event.action == RUSH and event.seat == seat), None)
    return {
        "net": allowed.profit[seat] - waiting.profit[seat],
        "allowed_net": allowed.profit[seat], "waiting_net": waiting.profit[seat],
        "rush_round": own_rush.round if own_rush else None, "rush_fee": own_rush.price if own_rush else 0,
        "opponent_clues": sum(len(later.players[rival].private) - len(early.players[rival].private) for rival in contenders),
        "own_clues": len(later.players[seat].private) - len(early.players[seat].private),
        "public_clues": len(later.public_clues) - len(early.public_clues),
        "price": allowed.final_price - waiting.final_price if allowed.leader is not None and waiting.leader is not None else None,
    }


def summary(rows, *, independent_layouts):
    acted = [row for row in rows if row["rush_round"] is not None]
    if any(row["net"] for row in rows if row["rush_round"] is None):
        raise ValueError("未选择提前竞拍的配对中，动作开关意外影响了结算")
    differences = [row["net"] for row in rows]

    def average(samples, key):
        values = [row[key] for row in samples if row[key] is not None]
        return round(fmean(values), 2) if values else None

    return {"配对局数": len(rows), "主动提前竞拍": len(acted),
            "提前竞拍回合": dict(Counter(row["rush_round"] for row in acted)),
            "允许时平均净收益": average(rows, "allowed_net"), "继续收集时平均净收益": average(rows, "waiting_net"),
            "允许提前竞拍平均净增量": average(rows, "net"),
            "按盘面重采样95%区间": paired_interval(differences) if independent_layouts else None,
            "实际选择提前竞拍的配对": {"平均净增量": average(acted, "net"),
                "收益改善局数": sum(row["net"] > 0 for row in acted),
                "自身少获得私有线索": average(acted, "own_clues"), "对手合计少获得私有线索": average(acted, "opponent_clues"),
                "全桌少获得公共线索": average(acted, "public_clues"), "平均提前竞拍费": average(acted, "rush_fee"),
                "双方均成交时平均价差": average(acted, "price")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--pairs-per-group", type=int, default=192)
    args = parser.parse_args()
    if args.pairs_per_group < 12:
        parser.error("每组至少需要12个盘面")
    torch.set_num_threads(1)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    make, training, held, encoder, info = recorded_room_context(
        [args.data], Path(config["room_prices"]), Path(config["layout_audit"]), royal_scenarios=True,
        clue_reference=args.reference, coin_scale=checkpoint["coin_scale"], empirical_mean=True, read_card_stars=True)
    encoder = RoleEncoder(encoder.categories, coin_scale=encoder.coin_scale)
    weights = weight_arrays(load_weights(args.model, encoder, "富豪场"))
    head = checkpoint_clue_model(checkpoint)
    clues = weight_arrays(head) if head is not None else None
    clue_limit = max(profile.ordinary_price or 1600 for profile in training)
    roles = tuple(ROLES[name] for name in ("佩洛伊斯", "艾莲", "蕾米埃尔"))
    seed = 6692481
    rng = Random(seed)
    scenarios, receipts = {}, {}
    for stress in range(SEATS):
        simulated = []
        for index in range(args.pairs_per_group):
            world = make(training[0], rng.getrandbits(64), scenario_seed=rng.getrandbits(64))
            simulated.append(pair(world, index % SEATS, roles[index % len(roles)], stress, encoder, weights, clues,
                                  info["入场费"], clue_limit))
        scenarios[str(stress)] = summary(simulated, independent_layouts=True)
        actual = []
        for profile in held:
            for index in range(24):
                world = make(profile, rng.getrandbits(64), recorded=True)
                if world is not None:
                    world.final_timing = (30., 5., .75)
                    actual.append(pair(world, index % SEATS, roles[index % len(roles)], stress, encoder, weights, clues,
                                       info["入场费"], clue_limit))
        if actual:
            receipts[str(stress)] = summary(actual, independent_layouts=False)
        print(stress, scenarios[str(stress)]["允许提前竞拍平均净增量"], flush=True)
    data = {"模型": args.model.name, "模型SHA256": sha256(args.model.read_bytes()).hexdigest(), "种子": seed,
            "角色": [role.name for role in roles], "分组": "同桌激进对手人数，0至3",
            "随机盘面同条件配对": scenarios, "真机留出盘面同条件回放": receipts,
            "真机盘面ID": [profile.id for profile in held]}
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
