"""Fit a CPU-only action value model from paired optional-spending rollouts."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import json
from math import log1p
import os
from pathlib import Path
from random import Random

from mumu_auction_rl import play_episode
from mumu_auction_sim import MarketPolicy, Policy, draw
from mumu_market_strategy import information_priority, prepare, summarize


STAGES = ("线索购买", "线索拍卖", "抢拍阶段")
THRESHOLDS = (0., 500., 1_500., 3_000., 6_000., 10_000., float("inf"))
REWARD_SCALE = 40_000
environment = None


@dataclass(frozen=True)
class Choice:
    stage: int
    round: int
    slot: int
    ceiling: int
    inputs: tuple[float, ...]


def from_view(stage, view, slot, ceiling, rule=None):
    encoded = (*(float(stage == i) for i in range(3)), view.round/4, slot/3,
               ceiling/40_000, view.estimate/300_000, log1p(view.precision)/5,
               view.free_left/3, getattr(view, "paid", 0)/50_000,
               float(getattr(view, "balance", None) is not None),
               min(1., getattr(view, "balance", None)/800_000) if getattr(view, "balance", None) is not None else 0.,
               information_priority(rule)/5 if rule else 0., len(rule.reveals)/3 if rule else 0.,
               (rule.count or 0)/5 if rule else 0., float(bool(rule and rule.grade)),
               float(bool(rule and rule.categories)), float(bool(rule and rule.cells)))
    return Choice(stage, view.round, slot, ceiling, encoded)


def market_policy(select):
    def paid(view):
        choices = [from_view(0, view, card.slot, view.price, card.rule) for card in view.offers if card.rule]
        choice = select(choices)
        return choice.slot if choice else 0

    def auction(view, lots):
        choices = [from_view(1, view, lot.slot, lot.opening*raises, lot.rule)
                   for lot in lots if lot.rule for raises in (1, 2)]
        choice = select(choices)
        return (choice.slot, choice.ceiling) if choice else None

    def blitz(view, fee):
        return view.phase == "线索购买" and select([from_view(2, view, 0, fee)]) is not None

    return MarketPolicy(paid, auction, blitz)


def start_worker(*args):
    global environment
    environment = prepare(*args)


def rollout(profile, seed, selector, observed=True):
    prior, _anchor, policy, execution, _train, _holdout = environment
    model = replace(prior, samples=(profile,))
    decision_rng = Random(seed ^ 0x7797)

    def free_pick(view):
        return policy.choose(view, decision_rng, 0).action if view.seat == 0 else None

    world = draw(model, Random(seed), clue_picker=free_pick, market_policy=market_policy(selector),
                 observed_box_value=observed, log=True)
    rivals = tuple(Policy(fixed_cap=cap) for cap in world.rival_bids)
    episode = play_episode(world, policy, (None, *rivals), Random(seed ^ 0x73D1),
                           one_own_bid=True, execution=execution)
    fees = {stage: sum(a.get("cost", 0) for a in world.clue_actions
                       if a.get("seat") == 1 and a["phase"] == stage) for stage in STAGES}
    assert sum(fees.values()) == world.fees[0]
    return profile.id, episode.profit[0], episode.leader == 0, fees, world.rounds


def counterfactuals(task):
    profile, repeats, seed_start = task
    cases = []
    for i in range(repeats):
        candidates = []

        def observe(choices):
            candidates.extend(choices)
            return None

        seed = seed_start+i
        base = rollout(profile, seed, observe)
        outcomes = []
        for candidate in candidates:
            spent = False

            def select(choices):
                nonlocal spent
                if not spent and candidate in choices:
                    spent = True
                    return candidate
                return None

            result = rollout(profile, seed, select)
            outcomes.append((candidate, result))
        cases.append((base, outcomes))
    return cases, os.getpid()


def collect(workers, profiles, repeats, seed_start):
    tasks = [(p, repeats, seed_start+k*104729) for k, p in enumerate(profiles)]
    chunks = list(workers.map(counterfactuals, tasks))
    return [case for cases, _ in chunks for case in cases], {pid for _, pid in chunks}


def fit_value(cases):
    import torch

    torch.manual_seed(17134)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    records = [(choice.inputs, (result[1]-base[1])/REWARD_SCALE)
               for base, choices in cases for choice, result in choices]
    inputs = torch.tensor([values for values, _ in records], dtype=torch.float32)
    targets = torch.tensor([gain for _, gain in records], dtype=torch.float32)
    model = torch.nn.Sequential(torch.nn.Linear(inputs.shape[1], 64), torch.nn.SiLU(),
                                torch.nn.Linear(64, 32), torch.nn.SiLU(), torch.nn.Linear(32, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.005)
    for _ in range(30):
        for batch in torch.randperm(len(inputs)).split(256):
            loss = (model(inputs[batch]).squeeze(1)-targets[batch]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    model.eval()
    return model


def estimate(cases, model):
    import torch

    inputs = [choice.inputs for _, choices in cases for choice, _ in choices]
    with torch.inference_mode():
        predictions = (model(torch.tensor(inputs, dtype=torch.float32)).flatten()*REWARD_SCALE).tolist()
    numbers = iter(predictions)
    return [(base, [(choice, result, next(numbers)) for choice, result in choices])
            for base, choices in cases]


def gate(base, choices, threshold, stage):
    grouped = {}
    for choice, result, prediction in choices:
        if stage is not None and choice.stage != stage:
            continue
        phase = 0 if choice.stage == 2 else 1 if choice.stage == 0 else 2
        grouped.setdefault((choice.round, phase), []).append((prediction, result))
    for key in sorted(grouped):
        prediction, result = max(grouped[key], key=lambda item: item[0])
        if prediction > threshold:
            return result
    return base


def observed_regret(base, choices):
    # Optimistic diagnostic only. This selection observes future simulated payoffs.
    return max((base, *(result for _, result, _ in choices)), key=lambda row: row[1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 1))
    args = parser.parse_args()
    params = args.data, args.audit, args.policy, 90, 119
    _, _, _, _, train, heldout = prepare(*params)
    tune_size = max(12, len(train)//5)
    train, tune = train[:-tune_size], train[-tune_size:]
    print(f"Q 模型用 {len(train)} 局拟合，{len(tune)} 局选阈值，{len(heldout)} 局留出检验", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=start_worker, initargs=params) as executor:
        fit_cases, a = collect(executor, train, 12, 14231)
        tune_cases, b = collect(executor, tune, 20, 12518321)
        held_cases, c = collect(executor, heldout, 45, 32121)
    model = fit_value(fit_cases)
    tuned = estimate(tune_cases, model)
    held = estimate(held_cases, model)
    base = [row for row,_ in held]
    result = {}
    for name, stage in (("任意一种", None), *((stage, i) for i,stage in enumerate(STAGES))):
        threshold = max(reversed(THRESHOLDS), key=lambda t: sum(gate(row,choices,t,stage)[1] for row,choices in tuned))
        outcomes = [gate(row,choices,threshold,stage) for row,choices in held]
        result[name] = {"模拟选定阈值": None if threshold == float("inf") else threshold,
                        **summarize(outcomes, base, {})}
    upper = [observed_regret(row, choices) for row, choices in held]
    report = {"训练录像": [s.id for s in train], "调阈值录像": [s.id for s in tune], "留出录像": [s.id for s in heldout],
              "监督反事实动作对数": sum(len(actions) for _,actions in fit_cases),
              "免费基线": summarize(base,base,{}), "已训练门控": result,
              "可见未来的上界诊断": summarize(upper,base,{}),
              "模拟进程": [os.getpid(), *sorted(a | b | c)]}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for name,data in result.items():
        print(name, data["模拟选定阈值"], data["平均增量"], data["按录像重采样95%区间"], flush=True)


if __name__ == "__main__":
    main()
