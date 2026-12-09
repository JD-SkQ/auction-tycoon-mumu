"""Learn final-bid gains from paired continuations in the four-seat simulator."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from statistics import fmean

import numpy as np
import torch
from torch import nn

from mumu_generic_selfplay import ACTIONS, FINAL, PASS, SEATS, STEP, evaluate, fixed_policy, match_context, match_number
from mumu_value_prior import BOX_BOUNDS, simulated_totals


QUOTES = (PASS, FINAL, FINAL+1, FINAL+2)
BASELINE = fixed_policy(40_000)
REFERENCE = "零支出规则"
AGGRESSIVE = (fixed_policy(0, trade=True), fixed_policy(15_000), fixed_policy(35_000))


def collect(make_match, profiles, count, rng, *, stress_training=False):
    observations, gains, masks = [], [], []
    totals = []
    sampled_actions = Counter()
    for number in range(count):
        seed = rng.getrandbits(64)
        world = make_match(rng.choice(profiles), seed)
        totals.append(world.board.total)
        focus = number % SEATS
        opponents = tuple(BASELINE if seat == focus else fixed_policy(rng.randrange(10_000, 90_001, 10_000),
                                                                     trade=rng.random() < .55)
                          for seat in range(SEATS))
        continuations = (opponents,)
        if stress_training:
            # The two continuations inherit the exact same active bids, visible clues and spending.
            stronger = (*AGGRESSIVE[:focus], BASELINE, *AGGRESSIVE[focus:])
            continuations += (stronger,)

        def collect_position(view, turn):
            if view.seat != focus or len(view.legal_prices) == 1:
                return
            order = world.orders[view.round-1]
            observations.append(view)
            baseline_action = BASELINE(view)
            action_gains = []
            for continuation in continuations:
                future = {}
                for action in view.legal_prices:
                    branch = world.branch_final()
                    branch.final(view.round, order, continuation, start=turn, first_action=action)
                    future[action] = branch.settle(view.round, order).profit[focus]
                baseline = future[baseline_action]
                action_gains.append([(future.get(action, baseline)-baseline)/STEP for action in QUOTES])
            gains.append(action_gains)
            masks.append([action in view.legal_prices for action in QUOTES])
            sampled_actions.update(view.legal_prices.keys())

        def explore(view):
            if view.phase == 3 and len(view.legal_prices) > 1 and rng.random() < .28:
                return rng.choice(tuple(view.legal_prices))
            return BASELINE(view)

        policy = (*opponents[:focus], explore, *opponents[focus+1:])
        world.run(policy, observe_final=collect_position)
        if (number+1) % 600 == 0:
            print(f"已收集 {number+1}/{count} 局，得到 {len(gains)} 个配对出价时点", flush=True)
    return observations, np.asarray(gains, np.float32), np.asarray(masks, np.bool_), sampled_actions, totals


def fit(encoder, observations, gains, masks, seed, epochs):
    encoded = torch.from_numpy(np.stack([encoder(obs) for obs in observations]))
    target = torch.from_numpy(gains)
    available = torch.from_numpy(masks)[:, None, :].expand_as(target)
    networks = []
    for offset in (0, 16411, 77213):
        torch.manual_seed(seed+offset)
        rng = torch.Generator().manual_seed(seed+offset)
        network = build_network(encoded.shape[1], target.shape[1]*len(QUOTES))
        optimizer = torch.optim.AdamW(network.parameters(), lr=.001, weight_decay=.004)
        for _ in range(epochs):
            for selection in torch.randperm(len(observations), generator=rng).split(256):
                truth = target[selection]
                residual = (network(encoded[selection]).reshape_as(truth)-truth)[available[selection]]
                loss = residual.square().mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(), 2.0)
                optimizer.step()
        networks.append(network)
    return networks


def advantage_predictor(encoder, networks):
    weights = [(model[0].weight.detach().numpy().T.copy(), model[0].bias.detach().numpy().copy(),
                model[2].weight.detach().numpy().T.copy(), model[2].bias.detach().numpy().copy())
               for model in networks]

    def predict(view, baseline):
        features = encoder(view)
        estimates = sum(np.maximum(features @ left + bias, 0) @ right + out
                        for left, bias, right, out in weights) / len(weights)
        estimates = estimates.reshape(-1, len(QUOTES))
        return (estimates-estimates[:, [QUOTES.index(baseline)]])*STEP

    return predict


def policy_factory(encoder, networks, minimum_gain, *, once=False, actions=QUOTES):
    predict = advantage_predictor(encoder, networks)

    def build(_seed):
        changed = False

        def choose(view):
            nonlocal changed
            selected = BASELINE(view)
            if minimum_gain is None or view.phase != 3 or len(view.legal_prices) == 1 or (once and changed):
                return selected
            # An action should improve on the baseline in both continuations when both are trained.
            advantage = predict(view, selected).min(axis=0)
            best = max((index for index, action in enumerate(QUOTES)
                        if action == selected or (action in actions and action in view.legal_prices)),
                       key=advantage.__getitem__)
            gain = advantage[best]
            if gain > minimum_gain and QUOTES[best] != selected:
                changed = True
                return QUOTES[best]
            return selected

        return choose

    return build


def build_network(features, outputs=len(QUOTES)):
    return nn.Sequential(nn.Linear(features, 64), nn.ReLU(), nn.Linear(64, outputs))


def load_networks(path, encoder):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["schema"] != 1 or tuple(saved["actions"]) != tuple(ACTIONS[a] for a in QUOTES):
        raise ValueError("模型的最终竞拍动作与模拟器不符")
    if tuple(saved["categories"]) != tuple(encoder.categories):
        raise ValueError("模型的盘面编码与当前图鉴不符")
    outputs = saved["states"][0]["2.bias"].shape[0]
    if outputs not in (len(QUOTES), 2*len(QUOTES)):
        raise ValueError("模型的收益预测维数与当前模拟不符")
    networks = [build_network(saved["features"], outputs) for _ in saved["states"]]
    for model, weights in zip(networks, saved["states"], strict=True):
        model.load_state_dict(weights)
    return networks


def compare(make_match, calibrate, heldout, choices, repeat, comparison, *, fresh_after=None):
    lineups = {"混合对手":None, "积极对手":AGGRESSIVE}
    tuning = {name:evaluate(make_match, calibrate, choices, repeat, second_reference=REFERENCE, rivals=rivals)
              for name, rivals in lineups.items()}
    # Keep the original rule unless the smallest gain across tuning lineups is positive.
    scores = {name:min(group[name]["相对零支出规则增量"] for group in tuning.values()) for name in choices}
    selected = max(choices, key=scores.get)
    final_choices = {name:choices[name] for name in dict.fromkeys((REFERENCE, selected, *comparison))}
    windows = {"原留出":[profile for profile in heldout if match_number(profile) <= 119],
               "近期留出":[profile for profile in heldout if 119 < match_number(profile)
                           and (fresh_after is None or match_number(profile) <= fresh_after)]}
    if fresh_after is not None:
        windows["新增留出"] = [profile for profile in heldout if match_number(profile) > fresh_after]
    tests = {window:{name:evaluate(make_match, data, final_choices, repeat,
                                  second_reference=REFERENCE, rivals=rivals) for name, rivals in lineups.items()}
             for window, data in windows.items() if data}
    comparison = {"调阈值盘面":[profile.id for profile in calibrate],
                  "已知留出盘面":{window:[profile.id for profile in data] for window, data in windows.items()},
                  "选择的方案":selected, "调阈值的最差对手增量":scores, "调阈值":tuning, "留出":tests}
    print("选中",selected,scores,flush=True)
    for window, rows in tests.items():
        for name, group in rows.items():
            print(window,name,{p:(s["相对零支出规则增量"],s["相对零支出规则95%区间"]) for p,s in group.items()},flush=True)
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--additional-audit", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--one-intervention-audit", action="store_true", help="读取模型并核对每局最多一次改动报价")
    parser.add_argument("--legacy-layout-sampling", action="store_true", help="复现实验时沿用不限制总价的藏品组合")
    parser.add_argument("--stress-training", action="store_true", help="从同一出价时点再模拟积极跟价的后续")
    parser.add_argument("--fresh-after", type=int, help="将此局之后的真实盘面单列验证")
    parser.add_argument("--episodes", type=int, default=2400)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--repeat", type=int, default=12)
    parser.add_argument("--seed", type=int, default=67199)
    args = parser.parse_args()
    if args.episodes < 24 or args.epochs < 1 or args.repeat < SEATS:
        parser.error("至少 24 局训练、1 个训练轮次和每盘面 4 次配对")
    torch.set_num_threads(1)
    rng = Random(args.seed)
    bounds = None if args.one_intervention_audit or args.legacy_layout_sampling else BOX_BOUNDS
    make_match, profiles, heldout, encoder = match_context(args.data, args.audit, args.additional_audit,
                                                        synthetic_bounds=bounds)
    calibrate = [profile for profile in profiles if match_number(profile) > 73]
    if args.one_intervention_audit:
        networks = load_networks(args.model, encoder)
        choices = {REFERENCE:policy_factory(encoder, networks, None),
                   "允许重复改价":policy_factory(encoder, networks, 0)}
        for label, actions in (("最多一次改价", QUOTES), ("最多一次等待或最低价", (PASS, FINAL)),
                               ("最多一次改为等待", (PASS,))):
            for threshold in (0, 4_000, 10_000, 20_000):
                choices[f"{label}，门槛{threshold}"] = policy_factory(encoder, networks, threshold,
                                                               once=True, actions=actions)
        report = compare(make_match, calibrate, heldout, choices, args.repeat,
                         ("允许重复改价", "最多一次改价，门槛0", "最多一次改为等待，门槛0"),
                         fresh_after=args.fresh_after)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        return
    learn = [profile for profile in profiles if match_number(profile) <= 73]
    if not learn or not calibrate:
        raise ValueError("训练或调阈值阶段缺少可用的已核对盘面")
    observations, gains, masks, sampled, totals = collect(make_match, learn, args.episodes, rng,
                                                         stress_training=args.stress_training)
    networks = fit(encoder, observations, gains, masks, args.seed, args.epochs)
    names = {f"至少增加{amount}": amount for amount in (0, 4_000, 10_000, 20_000)}
    options = {"once":True, "actions":(PASS, FINAL)} if args.stress_training else {}
    choices = {name:policy_factory(encoder, networks, value, **options) for name, value in names.items()}
    choices[REFERENCE] = policy_factory(encoder, networks, None)
    result = compare(make_match, calibrate, heldout, choices, args.repeat, ("至少增加0",), fresh_after=args.fresh_after)
    labels = ("混合对手", "积极对手") if args.stress_training else ("混合对手",)
    metadata = {"训练盘面":[profile.id for profile in learn],
                "配对时点":len(observations), "模拟训练局数":args.episodes, "训练种子":args.seed, "模拟总价范围":bounds,
                "模拟总价":simulated_totals(totals),
                "积极续拍训练":args.stress_training,
                "候选动作样本":{ACTIONS[a]:sampled[a] for a in QUOTES},
                "平均相对规则回报":{label:{ACTIONS[a]:round(float(fmean(gains[masks[:, i], group, i]))*STEP, 2)
                                         for i, a in enumerate(QUOTES)} for group,label in enumerate(labels)},
                **result}
    torch.save({"schema":1, "features":len(encoder(observations[0])), "actions":tuple(ACTIONS[a] for a in QUOTES),
                "categories":tuple(encoder.categories), "minimum_gain":names.get(result["选择的方案"]),
                "synthetic_box_bounds":bounds, "once":args.stress_training, "override_actions":options.get("actions", QUOTES),
                "states":[model.state_dict() for model in networks]}, args.model)
    args.output.write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
