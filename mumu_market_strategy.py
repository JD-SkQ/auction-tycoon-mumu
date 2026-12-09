"""Compare optional information spending policies in a CPU-only replay simulation."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from random import Random
from statistics import fmean, median

from mumu_auction_rl import DoubleQ, play_episode
from mumu_auction_sim import MarketPolicy, Policy, STEP, draw, fit, read_samples, with_catalog_prior
from mumu_bid_windows import ExecutionWindows, recorded_windows
from mumu_box_value import PER_CELL_VALUE, match_order


@dataclass(frozen=True)
class Rule:
    purchase_tier: int | None = None
    auction_limit: int = 0
    window: int | None = None
    blitz_round: int | None = None
    blitz_surplus: int | None = None
    blitz_phase: str = "线索购买"

    def compile(self, anchor: float, *, noise: float | None, race: float) -> MarketPolicy:
        def near(estimate, paid):
            return self.window is None or abs(estimate-anchor-paid) <= self.window

        def purchase(view):
            choices = [c for c in view.offers if c.tier >= self.purchase_tier and c.rule is not None]
            if choices and near(view.estimate, 0):
                return max(choices, key=lambda c: (c.tier, information_priority(c.rule), -c.slot)).slot
            return 0

        def auction(view, lots):
            choices = [lot for lot in lots if lot.rule is not None and lot.opening <= self.auction_limit]
            if choices and near(view.estimate, view.paid):
                lot = max(choices, key=lambda l: (information_priority(l.rule), -l.opening, -l.slot))
                return lot.slot, self.auction_limit // lot.opening * lot.opening
            return None

        def blitz(view, fee):
            return (view.round >= self.blitz_round and view.phase == self.blitz_phase
                    and (self.blitz_surplus is None or view.estimate-anchor-view.paid-fee >= self.blitz_surplus))

        return MarketPolicy(purchase if self.purchase_tier is not None else None,
                            auction if self.auction_limit else None,
                            blitz if self.blitz_round is not None else None,
                            blitz_signal_noise=noise, same_phase_blitz_chance=race)


def information_priority(rule):
    if rule.metric == "总价值":
        return 5 if not (rule.categories or rule.grade or rule.cells) else 4
    if rule.metric in ("平均单件价值", PER_CELL_VALUE, "总件数", "总占格数"):
        return 3
    if rule.metric in ("最高单件价值", "最低单件价值", "最高品质"):
        return 2
    return 1 + min(2, len(rule.reveals) - 1) if rule.reveals else 0


def match_number(sample):
    return match_order(sample.id.split("/", 1)[1])[0]


def prepare(data, audit, policy_file, split, last):
    samples = [s for s in read_samples([data]) if s.market_offers is not None and match_number(s) <= last]
    train = [s for s in samples if match_number(s) <= split]
    heldout = [s for s in samples if match_number(s) > split]
    if len(train) < 12 or len(heldout) < 6:
        raise ValueError("训练或留出录像不足")
    prior = with_catalog_prior(fit(train), audit,
                               semantic_clues=True, recorded_semantic_clues=True)
    anchor = median(max(sample.rival_bids) for sample in train)
    policy = DoubleQ.from_data(json.loads(policy_file.read_text(encoding="utf-8")))
    execution = replace(ExecutionWindows.from_windows(recorded_windows(data), {s.id for s in train}),
                        clocked_market=True, own_confirm_limit=2, follow_up_reserve=60_000,
                        follow_up_seconds=5, follow_up_minimum_only=True, follow_up_confirm_seconds=2)
    return prior, anchor, policy, execution, train, heldout


environment = None


def start_worker(*args):
    global environment
    environment = prepare(*args)


def stress_rivals(world, shift):
    if not world.own_blitz or shift == 0:
        return world
    offers = tuple(replace(offer, price=max(world.opening, offer.price+shift))
                   if offer.price > world.opening else offer for offer in world.market_offers)
    limits = tuple(max((offer.price for offer in offers if offer.seat == seat), default=0)
                   for seat in (1, 2, 3))
    return replace(world, market_offers=offers, rival_bids=limits)


def simulate(task):
    name, rule, holdout, repetitions, noise, race, shift, observed = task
    prior, anchor, final_policy, execution, train, test = environment
    market = rule.compile(anchor, noise=noise, race=race)
    totals = []
    mix = Counter()
    for index, profile in enumerate(test if holdout else train):
        model = replace(prior, samples=(profile,))
        for repeat in range(repetitions):
            seed = (11021 if holdout else 7379) + index * 88177 + repeat
            action_rng = Random(seed ^ 0x601C)

            def free_pick(view):
                return final_policy.choose(view, action_rng, 0).action if view.seat == 0 else None

            world = draw(model, Random(seed), clue_picker=free_pick, market_policy=market,
                         observed_box_value=observed, log=True)
            rival_world = stress_rivals(world, shift)
            rivals = tuple(Policy(fixed_cap=cap) for cap in rival_world.rival_bids)
            episode = play_episode(rival_world, final_policy, (None, *rivals), Random(seed ^ 0x73D1),
                                   one_own_bid=True, execution=execution)
            costs = {stage: sum(a.get("cost", 0) for a in world.clue_actions
                                if a.get("seat") == 1 and a["phase"] == stage)
                     for stage in ("线索购买", "线索拍卖", "抢拍阶段")}
            assert sum(costs.values()) == world.fees[0]
            mix[world.box_source] += 1
            totals.append((profile.id, episode.profit[0], episode.leader == 0, costs, world.rounds))
    return name, totals, dict(mix), os.getpid()


def summarize(rows, reference, sources):
    clusters = defaultdict(list)
    nets, costs, rounds = [], Counter(), Counter()
    changed, losses, wins, activations = 0, 0, 0, Counter()
    for (rid, gain, win, fee, level), (other, base, *_rest) in zip(rows, reference, strict=True):
        if rid != other:
            raise ValueError("比较策略时使用了不同的录像")
        clusters[rid].append(gain-base)
        nets.append(gain)
        costs.update(fee)
        if fee["抢拍阶段"]:
            rounds[level] += 1
        wins += win
        losses += gain < 0
        for stage, price in fee.items():
            if price:
                activations[stage] += 1
        changed += any(fee.values())
    means = [fmean(group) for group in clusters.values()]
    rng = Random(31217)
    boot = sorted(fmean(rng.choices(means, k=len(means))) for _ in range(3000))
    return {"模拟局数": len(nets), "平均净收益": round(fmean(nets), 2), "平均增量": round(fmean(means), 2),
            "按录像重采样95%区间": [round(boot[75], 2), round(boot[2924], 2)],
            "胜率": round(wins/len(nets), 4), "净亏率": round(losses/len(nets), 4),
            "支出局数": changed, "分阶段支出局数": dict(activations), "抢拍发生回合": dict(rounds),
            "各阶段每局平均实付": {stage: round(paid/len(nets), 2) for stage, paid in costs.items()},
            "每局平均实付": round(sum(costs.values())/len(nets), 2),
            "盒值来源": sources}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-through", type=int, default=90)
    parser.add_argument("--last", type=int, default=119)
    parser.add_argument("--train-repetitions", type=int, default=12)
    parser.add_argument("--test-repetitions", type=int, default=60)
    parser.add_argument("--workers", type=int, default=min(24, os.cpu_count() or 1))
    args = parser.parse_args()
    params = args.data, args.audit, args.policy, args.train_through, args.last
    _prior, anchor, _policy, _execution, train, heldout = prepare(*params)
    print(f"CPU 并行 {args.workers} 进程，{len(train)} 局训练录像，{len(heldout)} 局留出录像", flush=True)
    train_rules = {"免费基线": Rule()}
    train_rules.update({f"购买/{tier}/{window}": Rule(purchase_tier=tier, window=window)
                        for tier in (0, 1, 2) for window in (None, 55_000)})
    train_rules.update({f"线索竞价/{cap}/{window}": Rule(auction_limit=cap, window=window)
                        for cap in (800, 1_600, 3_200, 6_400) for window in (None, 55_000)})
    train_rules.update({f"提前竞拍/{round_}/{surplus}": Rule(blitz_round=round_, blitz_surplus=surplus)
                        for round_ in (2, 3, 4) for surplus in (None, 0, 35_000)})
    with ProcessPoolExecutor(max_workers=args.workers, initializer=start_worker, initargs=params) as workers:
        tasks = [(name, rule, False, args.train_repetitions, 1.6, .5, 0, True)
                 for name, rule in train_rules.items()]
        train_runs = list(workers.map(simulate, tasks))
        results = {name: rows for name, rows, _, _ in train_runs}
        training_scores = {name: round(fmean(r[1] for r in rows), 2) for name, rows in results.items()}
        chosen = {prefix: max((name for name in train_rules if name.startswith(prefix+"/")),
                              key=training_scores.get)
                  for prefix in ("购买", "线索竞价", "提前竞拍")}
        print("训练规则筛选完成", chosen, flush=True)
        pay, bid, blitz = (train_rules[chosen[k]] for k in chosen)
        test_rules = {"免费基线": Rule(), "直接购买线索": train_rules["购买/0/None"],
                      "选择性购买线索": pay, "低价竞价线索": train_rules["线索竞价/800/None"],
                      "选择性竞价线索": bid, "付费购买＋竞价线索": replace(bid, purchase_tier=pay.purchase_tier),
                      "提前竞拍第2回合": train_rules["提前竞拍/2/None"],
                      "提前竞拍第4回合": train_rules["提前竞拍/4/None"], "选择性提前竞拍": blitz}
        test = [(k, v, True, args.test_repetitions, 1.6, .5, 0, True) for k, v in test_rules.items()]
        test.extend((f"选择性提前竞拍/{desc}", blitz, True, args.test_repetitions, noise, race, shift, True)
                    for desc, noise, race, shift in (
                        ("对手少出2万", 1.6, .5, -STEP), ("对手多出2万", 1.6, .5, STEP),
                        ("私有线索较弱", 2.8, .5, 0), ("同阶段抢先率为25%", 1.6, .25, 0),
                        ("同阶段抢先率为75%", 1.6, .75, 0)))
        test.extend((k+"/合成盒值", v, True, args.test_repetitions, 1.6, .5, 0, False)
                    for k, v in test_rules.items() if k in ("免费基线", "选择性购买线索", "选择性竞价线索", "选择性提前竞拍"))
        test_runs = list(workers.map(simulate, test))
        evaluated = {name: (rows, mix) for name, rows, mix, _ in test_runs}
    report = {"训练录像": [s.id for s in train], "留出录像": [s.id for s in heldout],
              "对手报价参考": anchor, "训练各方案收益": training_scores, "训练选出的规则": chosen,
              "模拟进程": [os.getpid(), *sorted({pid for _, _, _, pid in train_runs+test_runs})],
              "结果": {name: summarize(rows, evaluated["免费基线"+("/合成盒值" if name.endswith("/合成盒值") else "")][0], mix)
                       for name, (rows, mix) in evaluated.items()}}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    for name, row in report["结果"].items():
        print(name, row["平均净收益"], row["平均增量"], row["按录像重采样95%区间"], flush=True)


if __name__ == "__main__":
    main()
