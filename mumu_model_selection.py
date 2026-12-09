"""Compare final-auction strategies on paired recorded boards."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import fmean, median

import numpy as np
from mumu_bid_windows import MarketOffer, counteroffer_samples, lead_history
from mumu_clue_sim import identified_box_values
from mumu_generic_selfplay import (ACTIONS, FINAL, PASS, SEATS, BargainValuePolicy, checkpoint_clue_model, evaluate,
                                   load_weights, recorded_room_context, seat_aggressions, styled_rule,
                                   weight_arrays)
from mumu_live_policy import LIVE_PROFIT_AGGRESSION, RivalSpending, expected_auction_returns, reply_chance, timed_auction_returns
from mumu_opponent_replies import ReplyCase
from mumu_reply_windows import calibrated_pair, room_replies
from mumu_role_learning import RoleEncoder
from mumu_role_strategy_eval import ROLES


def final_features(view, action: int, coin_unit: float) -> list[float]:
    last = [0]*SEATS
    counterbid_count = 0
    for event in view.public_actions:
        if event.action >= FINAL:
            last[event.seat] = event.price
            counterbid_count += event.seat != view.seat
    current = max(last) or (view.opening_price if view.leader is not None else 0)
    price = view.legal_prices[action]
    rivals = sorted(last[seat]/coin_unit for seat in range(SEATS) if seat != view.seat)
    return [view.round/4, view.turns_left/24, view.attempts_left/5, view.estimate/coin_unit, view.evidence/8,
            view.cash/coin_unit, view.spent/coin_unit, price/coin_unit, current/coin_unit,
            (view.estimate-price)/coin_unit, (price-current)/coin_unit, *rivals,
            last[view.seat]/coin_unit, counterbid_count/15, len(view.board)/24,
            len(view.public_clues)/4, len(view.private_clues)/12, (action-FINAL)/2,
            (view.timer_seconds or 0)/30, (view.seconds_since_offer or 0)/5]


def within_bid_window(view, window_seconds: int) -> bool:
    return view.timer_seconds is None or 0 < view.timer_seconds <= window_seconds


def expected_policy(view, totals, recent, step, rebate, unsold, reply_delays, *, reply_profiles=None, window_seconds=10,
                    entry_fee=0, price_forecast=None, own_reply_hazard=None, rival_spending=RivalSpending()):
    price = view.legal_prices.get(FINAL)
    if price is None or not within_bid_window(view, window_seconds):
        return PASS
    if price_forecast is None:
        price_forecast = identified_box_values((*view.private_clues, *view.public_clues))
        if not price_forecast:
            center = fmean(totals)
            price_forecast = tuple(max(0, view.estimate+(total-center)/max(1, view.evidence)**.5) for total in totals)
    values = price_forecast
    current = price-step if view.leader is not None else 0
    remaining = view.timer_seconds if view.timer_seconds is not None else 10.
    if current and reply_profiles:
        wait_profile, bid_profile = reply_profiles
        active = {event.seat for event in view.public_actions if event.action >= FINAL}
        elapsed = view.seconds_since_offer or 0.
        after_submission = max(remaining, 5.)
        wait_reply = wait_profile.chance(current, round(remaining+elapsed), len(active), elapsed, remaining)
        bidders = len(active | {view.seat})
        bid_reply = bid_profile.chance(price, round(after_submission), bidders, 0., after_submission)
        if own_reply_hazard is not None and view.seconds_since_offer is not None:
            offers = [MarketOffer(event.final_seconds, event.seat, event.price)
                      for event in view.public_actions if event.action >= FINAL and event.final_seconds is not None]
            if offers and offers[-1].price == current:
                history = lead_history(offers, offers[-1].seconds+elapsed, step)
                quote = ReplyCase("", view.seat, price, round(after_submission), bidders, None, history)
                bid_reply = own_reply_hazard.chance(quote, 0., after_submission)
        bid, wait = timed_auction_returns(values, price, current, rebate, rival_prices=recent, step=step,
                                          wait_reply_chance=wait_reply, bid_reply_chance=bid_reply,
                                          rival_entry_fee=entry_fee, rival_spending=rival_spending)
        return FINAL if bid > wait else PASS
    bid, wait = expected_auction_returns(values, price, current, rebate, unsold, rival_prices=recent, step=step,
                    wait_reply_chance=reply_chance(reply_delays,view.seconds_since_offer or 0.,remaining) if current else 1.,
                    bid_reply_chance=reply_chance(reply_delays,0.,max(remaining,5.)), aggression=LIVE_PROFIT_AGGRESSION,
                    rival_entry_fee=entry_fee, rival_spending=rival_spending)
    return FINAL if bid > wait else PASS


def predict_policy(model, threshold, view, coin_unit):
    actions = [action for action in view.legal_prices if action >= FINAL]
    if not actions:
        return PASS
    scores = model.predict([final_features(view, action, coin_unit) for action in actions])
    index = int(np.argmax(scores))
    return actions[index] if scores[index] > threshold else PASS


def training_positions(make, profiles, opponents, common, quote, skills, episodes, coin_unit, window_seconds):
    rng = Random(27827)
    inputs, targets = [], []
    for i in range(episodes):
        focus, seed = i % SEATS, rng.getrandbits(63)
        match = make(rng.choice(profiles), seed)
        if match is None:
            continue
        rivals = opponents(seed)
        team = (*rivals[:focus], common(seed, quote), *rivals[focus:])
        world = match.replay(roles=tuple(skills if seat == focus else ROLES["通用角色"] for seat in range(SEATS)))
        seen = set()

        def observe(view, turn):
            actions = [action for action in view.legal_prices if action >= FINAL]
            if view.seat != focus or not actions or not within_bid_window(view, window_seconds):
                return
            timer = view.timer_seconds if view.timer_seconds is not None else 0.
            key = view.legal_prices[actions[0]], sum(timer > cut for cut in (2.,5.,10.))
            if key in seen:
                return
            seen.add(key)
            order = world.orders[view.round-1]

            def net(action):
                branch = world.branch_final()
                branch.final(view.round, order, team, start=turn, first_action=action)
                return branch.settle(view.round, order).profit[focus]

            waiting = net(PASS)
            for action in actions:
                inputs.append(final_features(view, action, coin_unit))
                targets.append((net(action)-waiting)/coin_unit)

        world.run(team, observe_final=observe)
        if (i+1) % 300 == 0 or i+1 == episodes:
            print(f"已采样 {i+1}/{episodes} 盘，累计 {len(targets)} 个报价与等待对比", flush=True)
    if not inputs:
        raise ValueError("训练盘面没有可比较的报价")
    return np.asarray(inputs, dtype=np.float32), np.asarray(targets, dtype=np.float32)


def candidate_regressors():
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.tree import DecisionTreeRegressor

    return {
        **{f"线性回归 α={alpha}":Ridge(alpha=alpha) for alpha in (2, 20)},
        **{f"决策树深度{depth}":DecisionTreeRegressor(max_depth=depth, min_samples_leaf=30, random_state=17)
           for depth in (3, 6)},
        **{f"随机森林深度{depth}":RandomForestRegressor(n_estimators=56, max_depth=depth, min_samples_leaf=20,
                                                         max_features=.8, n_jobs=6, random_state=17) for depth in (5, 9)},
        **{f"梯度提升树叶数{leaves}":HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=leaves,
                                                                   learning_rate=.07, l2_regularization=2, random_state=17)
           for leaves in (7, 15)},
        **{f"神经网络{'×'.join(map(str, widths))}":MLPRegressor(hidden_layer_sizes=widths, alpha=.003,
                                                               max_iter=160, random_state=17)
           for widths in ((32,), (64, 32))},
    }


def main() -> None:
    import joblib
    import torch
    from threadpoolctl import threadpool_limits

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--room-prices", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--initial-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--role", default="挽昼", choices=tuple(ROLES))
    parser.add_argument("--episodes", type=int, default=1500)
    parser.add_argument("--repeat", type=int, default=48)
    parser.add_argument("--bid-window", type=int, default=10, metavar="SECONDS",
                        help="每个候选策略共用的终拍报价窗口")
    args = parser.parse_args()
    if not 1 <= args.bid_window <= 30:
        parser.error("终拍报价窗口须为1至30秒")
    torch.set_num_threads(1)
    saved = torch.load(args.initial_model, weights_only=True, map_location="cpu")
    base_match, training, reserved, encoder, info = recorded_room_context(args.data,args.room_prices,args.audit,
                    read_card_stars=True,coin_scale=saved.get("coin_scale"),empirical_mean=True)
    if len(reserved) < 4:
        parser.error("至少需要四个留出盘面，分别用于选型和独立复核")
    validation, test = reserved[:len(reserved)//2], reserved[len(reserved)//2:]
    if saved["schema"] == 2:
        encoder = RoleEncoder(encoder.categories, coin_scale=encoder.coin_scale)
    weights = weight_arrays(load_weights(args.initial_model,encoder,info["场次"]))
    extra = checkpoint_clue_model(saved)
    extra = weight_arrays(extra) if extra is not None else None
    unit = info["初始本金模拟值"]
    scale = encoder.coin_scale
    skills = ROLES[args.role]
    totals = tuple(profile.value for profile in training)
    recent = tuple(max(profile.rival_bids) for profile in training)
    opening = info["最终起拍"]
    step = info["最小加价"]
    training_ids = {profile.id for profile in training}
    reply_recordings = [row for row in room_replies(tuple(args.data), info["场次"], opening, step)
                        if row.identity in training_ids]
    reply_profiles = calibrated_pair(reply_recordings)
    clue_limit = max((profile.ordinary_price or 1600 for profile in training), default=1600)
    timelines = tuple(profile.market_offers for profile in training if profile.market_offers)
    starts = tuple(max(0, min(29, offers[0].seconds)) for offers in timelines)
    response_windows = tuple(row for offers in timelines for row in counteroffer_samples(offers))
    answers = tuple(row.delay for row in response_windows if row.delay is not None)
    tick = min(1.2, max(.55, median(answers)/4)) if answers else .75

    def make(profile, seed, *, recorded=False):
        world = base_match(profile, seed, recorded=recorded)
        if world is not None:
            world.final_timing = (30.,5.,tick)
        return world

    def opponents(seed):
        rng = Random(seed ^ 21427)

        def timed(policy, entry_delay, reply_delay):
            def choose(view):
                if view.phase == 3 and view.timer_seconds is not None:
                    if view.leader is None and 30-view.timer_seconds < entry_delay:
                        return PASS
                    if view.seconds_since_offer is not None and view.seconds_since_offer < reply_delay:
                        return PASS
                return policy(view)
            return choose

        return tuple(timed(styled_rule(style, scale, trade=seat % 2 == 0, clue_limit=clue_limit),
                           rng.choice(starts) if starts else 12., rng.choice(answers) if answers else 1.5)
                     for seat, style in enumerate(seat_aggressions(seed, SEATS-1)))

    def common(seed, final=None):
        policy = BargainValuePolicy(encoder,Random(seed),0,weights,None,allow_paid_clues=True,allow_clue_auction=True,
                                     clue_weights=extra)
        policy.final_policy = final

        def choose(view):
            if view.phase == 3 and not within_bid_window(view, args.bid_window):
                return PASS
            return policy(view)

        return choose

    def quote(view, *, profiles=None):
        return expected_policy(view, totals, recent, step, info["亏损补贴比例假设"],
                               info["流拍罚金假设"], answers, reply_profiles=profiles, window_seconds=args.bid_window,
                               entry_fee=info["入场费"])

    current = "预期净收益规则"
    timed_model = "考虑停手与剩余时间的预期收益规则"
    action_names = (*ACTIONS[:-2], f"最低价加{info['最小加价']:,}", f"最低价加{info['大额加价']:,}")
    variants = {current:lambda seed:common(seed,quote), "全部等待":lambda seed:common(seed,lambda view:PASS),
                "自博弈神经网络":common}
    if reply_profiles is not None:
        variants[timed_model] = lambda seed: common(seed, lambda view: quote(view, profiles=reply_profiles))
    trained = {}
    x,y = training_positions(make,training,opponents,common,quote,skills,args.episodes,unit,args.bid_window)
    with threadpool_limits(limits=3):
        for name, model in candidate_regressors().items():
            model.fit(x,y)
            if hasattr(model,"n_jobs"):
                model.n_jobs = 1
            for cutoff in (0,.008,.02):
                variant = f"{name}，门槛{cutoff:g}"
                trained[variant] = model, cutoff
                variants[variant] = lambda seed, model=model, cutoff=cutoff:common(
                    seed,lambda view:predict_policy(model,cutoff,view,unit))
            print(f"已拟合 {name}", flush=True)
    with threadpool_limits(limits=1):
        fit_results = evaluate(make,validation,variants,args.repeat,rivals=opponents,roles=dict.fromkeys(variants,skills),
                               action_names=action_names)
        winning = max(fit_results,key=lambda name:fit_results[name]["模型平均净收益"])
        forest = max((name for name in trained if name.startswith("随机森林")),
                     key=lambda name:fit_results[name]["模型平均净收益"])
        compare = {name:variants[name] for name in dict.fromkeys((current,"全部等待","自博弈神经网络",timed_model,winning,forest))
                   if name in variants}
        held_results = evaluate(make,test,compare,args.repeat,rivals=opponents,roles=dict.fromkeys(compare,skills),
                                seed_base=194072,comparisons={name:{"相对当前规则":current} for name in compare},
                                action_names=action_names)
    estimator, cutoff = trained.get(winning, (None,None))
    forest_model, forest_cutoff = trained[forest]
    joblib.dump({"selected":winning,"estimator":estimator,"cutoff":cutoff,"coin_unit":unit,"room":info["场次"],
                 "role":args.role,"source_sha256":sha256(args.initial_model.read_bytes()).hexdigest(),
                 "window_seconds":args.bid_window,
                 "forest_review":{"label":forest,"estimator":forest_model,"cutoff":forest_cutoff},
                 **({"reply_profiles":reply_profiles} if winning == timed_model else {})},args.model)
    report = {"场次":info["场次"],"角色":args.role,"评估目标":"每局平均净收益，四人相同盘面对比",
              "受评策略共用出价窗口秒数":args.bid_window,
              "训练配对数":len(y),"训练盘面":[profile.id for profile in training],
              "选型盘面":[profile.id for profile in validation],"复核盘面":[profile.id for profile in test],
              "选择结果":winning,"随机森林选型结果":forest,"选型比较":fit_results,"独立盘面复核":held_results,
              "时间校准":{"首笔样本数":len(starts),"首笔间隔中位数":median(starts) if starts else None,
                         "可评跟价时点":len(response_windows),"跟价样本数":len(answers),
                         "停手校准盘面数":len(reply_recordings),
                         "等待和出价各自的样本数":[profile.counts[()][0] for profile in reply_profiles or ()],
                         "跟价间隔中位数":median(answers) if answers else None,
                         "起始秒数":30,"报价后至少保留秒数":5,"模拟轮转步长":tick},
              "线索出现频率":info["线索出现频率"],
              "价值分布":info["价值分布"],
              "模型SHA256":sha256(args.model.read_bytes()).hexdigest()}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(winning, json.dumps(held_results[winning],ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
