"""Fit and test the auction planner against recorded and reactive opponents."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
import json
from math import ceil, comb, isfinite
from pathlib import Path
from random import Random
from statistics import fmean, median

import numpy as np

from mumu_auction_opponent_styles import (EXTREME_STYLES, auction_content, extreme_assignments, extreme_opponent,
                                         prepare_clue_competition, recorded_clue_bid, recorded_clue_competition,
                                         recorded_content_competition)
from mumu_auction_planner import AuctionPlanner, AuctionState, RecordedOpponent, reply_features
from mumu_auction_sim import read_samples, rival_fee_residual, wallet_after_entry
from mumu_bid_windows import FINAL_SECONDS, read_market_trace
from mumu_generic_selfplay import (FINAL, MIN_RECORDED_AUCTION_PANELS, PASS, RUSH, SEATS, BargainValuePolicy, Card, Decks, PurchaseTiming, RoleSkills, bid_at_or_below, checkpoint_clue_model,
                                   clue_rule_identity, has_large_bid_jump, load_weights, normalized_purchase, observed_auction_panels, paired_interval, recorded_room_context, rerank_free_clue, rush_pattern, seat_aggressions, styled_rule,
                                   submitted_actions, weight_arrays, without_paid_outlines)
from mumu_live_policy import (LIVE_PROFIT_AGGRESSION, ROYAL_EVIDENCE_EXPONENTS, ROYAL_ZERO_RISK_TAIL,
                             UI_TIMING, RivalSpending, forecast_quantiles, rescale_forecast)
from mumu_clue_observer import LIVE_AUCTION_MULTIPLIER, LIVE_BUY_MULTIPLIER
from mumu_clue_sim import ALL, ClueRule, identified_box_values, late_clue_priority
from mumu_clue_withdrawal import choose_withdrawal_bid, load_withdrawal_artifact
from mumu_elite_grade_prior import EliteGradePrior, blend_grade_price
from mumu_model_selection import expected_policy
from mumu_opponent_replies import market_cases
from mumu_reply_windows import BlendedReplyProfile, ReplyHazardProfile, calibrated_pair, reply_cohorts, room_replies
from mumu_role_learning import RoleEncoder
from mumu_role_strategy_eval import ROLES
from mumu_rush_information import information_effects, summarize_information


STAGES = ("线索购买", "公共线索", "线索拍卖")
CURRENT = "现用线索与终拍"
TRAINED = "续训线索与现用终拍"
TRAINED_WITHOUT_CLUE_HEAD = "续训模型只用主网络选线索"
CURRENT_WITH_TRAINED_CLUE_HEAD = "现用主网络搭配续训线索收益网络"
TRAINED_PURCHASE = "只替换线索选购"
TRAINED_CLUE_AUCTION = "只替换线索竞价"
TRAINED_PAID_PURCHASE = "保留免费选购，仅替换付费选购"
TRAINED_PAID_CLUES = "保留免费选购，替换付费选购与线索竞价"
SLOT_AVERAGED_PURCHASE = "选购评分消除卡位"
SLOT_AVERAGED_REORDER = "选购决定固定，仅重排卡片"
SLOT_CANONICAL_PURCHASE = "按内容固定顺序后决策"
SLOT_VOTED_PURCHASE = "购买意愿按换位投票"
PURCHASE_ORDER_MODES = {SLOT_AVERAGED_PURCHASE: "averaged", SLOT_AVERAGED_REORDER: "averaged",
                        SLOT_CANONICAL_PURCHASE: "canonical", SLOT_VOTED_PURCHASE: "vote"}
ELITE_GRADE_COUNTS = {"按已确认S和Z件数估价": "conditioned", "混合已确认S和Z件数估价": "mixed",
                     "只用S和Z件数调整期望收益": "conditioned_return", "只用S和Z件数修正低估": "upside_return"}
AVERAGED_GRADE_PURCHASE = "选购去卡位且混合品质件数估价"
CANONICAL_GRADE_PURCHASE = "内容固定排序且混合品质件数估价"
JOINT_ELITE_MODES = {AVERAGED_GRADE_PURCHASE: "averaged", CANONICAL_GRADE_PURCHASE: "canonical"}
EVIDENCE_ALIGNMENT_PHASES = {"仅线索阶段证据与实盘一致": (0,2), "仅终拍阶段证据与实盘一致": (3,),
                             "线索和终拍证据均与实盘一致": (0,2,3)}
FIRST_QUOTE_RESIDUAL = "富豪场首笔估值按历史误差校准"
FIRST_QUOTE_DIRECT_TAIL = "首笔用经验尾部替代固定放宽"
FIRST_QUOTE_RESIDUAL_USES = {FIRST_QUOTE_RESIDUAL: (True,True,True),
                            "首笔只校准亏损风险": (True,True,False), "首笔只校准预期收益": (False,False,True),
                            "首笔只校准亏损概率": (False,True,False), "首笔只校准尾部损失": (True,False,False),
                            FIRST_QUOTE_DIRECT_TAIL: (True,False,False)}
GRADE_CONDITIONED_FINAL = "终拍按已知品质取参照"
GRADE_CONDITIONED_MIX = "终拍混合同品质估值"
GRADE_CONDITIONED_FOLLOW = "仅跟价混合同品质估值"
GRADE_CONDITIONED_VARIANTS = (GRADE_CONDITIONED_FINAL, GRADE_CONDITIONED_MIX, GRADE_CONDITIONED_FOLLOW)
ANIMATED_QUOTE = "固定报价按实测滚动时间"
ANIMATED_LEAD_PREFILL = "固定报价按实测滚动时间且领先时先加一档"
TRAINED_FREE_ORDER = "只用候选权重挑选免费线索"
VALUE_FREE_ORDER = "只按可补充的估值信息挑选免费线索"
TRAINED_FREE_DECISION = "只有免费候选时，采用候选的选购或等待决定"
FREE_DECISION_WITHOUT_PAID_OUTLINES = "候选决定免费线索，并跳过付费纯轮廓"
TRAINED_HALF_MARGIN = "续训付费线索需多覆盖半份报价"
TRAINED_FULL_MARGIN = "续训付费线索需多覆盖一份报价"
TRAINED_CONTESTED_MARGIN = "同一条线索已出现两次他人报价时提高门槛"
TRAINED_CONTESTED_HALF_MARGIN = "同一条线索已出现两次他人报价时增加半份报价门槛"
OLD_CLUE_AUCTION_LIMIT = "恢复线索竞价五倍上限"
NO_CLUE_PURCHASE_LIMIT = "去掉普通线索选购倍数上限"
EARLIER_FINAL_QUOTES = "整个终拍阶段均可按收益判断报价"
LIVE_FINAL_WINDOW = 10
EARLY_LOW_RISK_FIRST = "已有对手开价且首笔低风险时提前到14秒"
EARLY_FINAL_WINDOWS = {"终拍剩余12秒起允许报价":12, "终拍剩余15秒起允许报价":15,
                       EARLIER_FINAL_QUOTES:FINAL_SECONDS, EARLY_LOW_RISK_FIRST:14}
NO_FIRST_RISK_LIMIT = "首笔只按净收益判断"
CALIBRATED_FIRST_RISK_LIMIT = "首笔亏损门槛校准"
RECORDED_PURCHASE_CLOCK = "选购使用录像倒计时特征"
TIMED_PURCHASE = "选购使用实测时钟和回执时长"
TIMED_PURCHASE_RECHECK = "选购等待后按时钟重算"
SKIP_OUTLINE_PURCHASE = "跳过只显示轮廓的付费选购"
SKIP_OUTLINE_AUCTION = "跳过只显示轮廓的线索竞价"
TRAINED_VALUE_AUCTION = "候选只添加可推导金额的线索竞价"
OUTLINE_AND_VALUE_AUCTION = "跳过付费轮廓并使用候选金额竞价"
ROYAL_INHERITED = "富豪场原拟启用的无上限与无首笔风险门槛"
ROYAL_RECORDED_OPPONENTS = "录像节奏对手"
REACTIVE_RECORDED_OPPONENTS = "录像节奏对手·我方领先后跟价"
ALIGNED_RECORDED_OPPONENTS = "录像节奏对手·保持原跟价时点"
ALIGNED_REACTIVE_OPPONENTS = "保持原跟价时点·我方领先后跟价"
LINKED_RUSH_OPPONENTS = "抢拍席位与终拍来自同一录像·我方领先后跟价"
RANKED_RUSH_OPPONENTS = "保留同一组终拍报价·校准抢拍席位"
ROYAL_VALUE_REPLY_OPPONENTS = "录像节奏对手·跟价按报价与箱价比例"
RECENT_PRICE_REPLY_OPPONENTS = "录像节奏对手·近期实录按报价跟价"
FOCAL_RATIO_REPLY_OPPONENTS = "录像节奏对手·本方领先后按报价占箱价比例跟价"
FOCAL_BLENDED_REPLY_OPPONENTS = "录像节奏对手·本方领先后混合两种跟价概率"
ROYAL_LAYOUT_TAIL = "历史相似盘面校验尾部亏损"
ROYAL_LAYOUT_FORECAST = "历史相似盘面参与估值和决策"
ROYAL_CALIBRATED_RISK = "修正低端后复查亏损概率"
ROYAL_CALIBRATED_TAIL = "修正低端后替代额外放宽的尾损检查"
ROYAL_CALIBRATED_VALUE = "修正低端后更新估值与报价决策"
ROYAL_CALIBRATED_RETURN = "仅在比较报价和等待的收益时修正低端"
ROYAL_TAIL_CALIBRATION_OPTIONS = (ROYAL_CALIBRATED_RISK, ROYAL_CALIBRATED_TAIL,
                                  ROYAL_CALIBRATED_VALUE, ROYAL_CALIBRATED_RETURN)
EARLY_RECORDED_OPPONENTS = "录像节奏对手·早段使用对手实录"
POOLED = "现用线索与规划（总体对手）"
PLANNER = "现用线索与规划（对手树）"
JOINT = "续训线索与规划（对手树）"
GUARDED = "现用线索与规划（逐次约束中标风险）"
CALIBRATED = "现用线索与跟价概率校准"
HAZARD_CLOCK = "短时跟价按报价与时钟"
HAZARD_PACE = "短时跟价加入近期报价历史"
FIRST_GUARD = "现用线索与首笔中标风险门槛"
COMBINED = "跟价概率校准与首笔风险门槛"
BUY_ONLY = "只购买线索"
AUCTION_ONLY = "只竞价线索"
FREE_ONLY = "只用免费线索"
PELOIS_FREE_ONLY = "佩洛伊斯·只用免费线索"
PELOIS_NORMAL = "佩洛伊斯·可选付费线索"
HALF_COST_HURDLE = "多扣半份报价后仍有收益才花费"
COST_HURDLE = "多扣一份报价后仍有收益才花费"
WIDE_VALUES = "现用模型与估值区间校准"
WIDE_FIRST_GUARD = "估值区间校准与首笔风险门槛"
PLAN_MINIMUM = "按跟价规划，仅最低价"
PLAN_POOLED_MINIMUM = "按总体跟价规划，仅最低价"
PLAN_SMALL_RAISE = "按跟价规划，可多加一档"
PLAN_LARGE_RAISE = "按跟价规划，可多加一档或大档"
ZERO_SPEND = "零投入且不报最终价"
WAIT_FINAL = "沿用线索策略，终拍等待"
TAIL_ONE = "限制中标最差一成亏损为一档"
TAIL_TWO = "限制中标最差一成亏损为两档"
REBID_TAIL_ONE = "仅跟价限制中标最差一成亏损为一档"
THIRD_BID_TAIL_ONE = "从第三笔报价起限制中标最差一成亏损为一档"
REBID_TAIL_STARTS = {REBID_TAIL_ONE: 1, THIRD_BID_TAIL_ONE: 2}
ROYAL_LOWER_CAP = "阶段上限下调一档"
ROYAL_WIDE_AT_CAP = "仅上限价用更宽估值核对亏损概率"
ROYAL_STAY_AT_CAP = "仅上限价校验中标后的留场余额"
ROYAL_STAY_VARIANTS = (ROYAL_LOWER_CAP, ROYAL_WIDE_AT_CAP, ROYAL_STAY_AT_CAP)
WAIT_FOR_RUSH = "选购未结束时等待抢拍"
FINAL_FREE_CLUES = "等待抢拍并在第四轮用剩余免费线索"
FINAL_TARGETED_CLUES = "等待抢拍并在第四轮领取能补充估值的免费线索"
RUSH_LEARNED = "仅允许现用模型选择提前竞拍"
RUSH_SECOND_CONFIDENT = "第二轮公共线索后按可承受报价抢拍"
RUSH_SECOND_PROBE = "第二轮公共线索后直接抢拍对照"
RUSH_CONFIDENT = "第三轮公共线索后按可承受报价抢拍"
RUSH_PROBE = "第三轮公共线索后直接抢拍对照"
RUSH_LATE_CONFIDENT = "第四轮公共线索后按可承受报价抢拍"
RUSH_LATE_PROBE = "第四轮公共线索后直接抢拍对照"
FIRST_RISK_275 = "首笔允许27.5%中标亏损概率"
ALL_RISK_275 = "首笔及跟价允许27.5%中标亏损概率"
RISK_275_WITH_TAIL = "27.5%中标亏损概率且新增报价受尾部约束"
REBID_RISK_275 = "仅跟价允许27.5%中标亏损概率"
REBID_RISK_275_ONE_STEP = "仅跟价放宽且新增报价尾部净亏最多一档"
VISIBLE_RIVAL_FEES = "计入对手可见抢拍费"
FITTED_RIVAL_FEES = "计入对手可见抢拍费与历史杂费"
MEASURED_EXECUTION = "加入实测报价执行耗时"
LEGACY_EXECUTION = "把报价前等待计入执行耗时"
DIRECT_EXECUTION = "按直接提交的实测耗时"
PREFILL_EXECUTION = "按预填后提交的实测耗时"
ARCHIVED_FORECAST = "只替换为同盘实盘报价前估值"
ARCHIVED_REFERENCE = "仿真估值使用实盘参考区间"
REACTIVE_PEERS = "仅替换我方报价后的对手反应"
ARCHIVED_REACTIVE = "同时使用实盘估值和对手跟价反应"
RECORDED_AUCTION_PANELS = "按录像同屏三张竞价卡发牌"
RECOMBINED_AUCTION_PANELS = "按实测频数重组竞价卡"
CONDITIONAL_WIN_RISK = "按没人跟价的条件估计中标亏损"
CONDITIONAL_AUCTION_RETURN = "按可能盒值与跟价联合计算终拍收益"
CONDITIONAL_AUCTION_AMOUNT = "按条件收益比较最低价与加价档位"


def simulated_rival_spending(view, misc_fee: int) -> RivalSpending:
    visible = {event.seat: event.price for event in view.public_actions if event.action == RUSH}
    spending = {seat: misc_fee+visible.get(seat, 0) for seat in range(SEATS) if seat != view.seat}
    return RivalSpending(spending.get(view.leader, 0),
                         tuple(fee for seat, fee in spending.items() if seat != view.leader),
                         tuple(spending.values()))


def markets_near_value(value: int, tape_values: tuple[int, ...], traces: tuple) -> tuple:
    size = max(8, len(tape_values)//3)
    closest = sorted(zip(tape_values, traces, strict=True), key=lambda tape:abs(tape[0]-value))[:size]
    return tuple(trace for _, trace in closest)


def delay_bid(policy, delays: tuple[float, ...], seed: int, counts: Counter, *, quote_interval: float):
    """A prepared bid must still match the observed market when it is ready to send."""
    pending = None
    rng = Random(seed ^ 0x5C110)

    def choose(view):
        nonlocal pending
        action = policy(view)
        if view.phase != 3:
            return action
        if action < FINAL:
            if pending is not None:
                counts["预填后改为等待"] += 1
                pending = None
            return action
        last = next((event for event in reversed(view.public_actions) if event.action >= FINAL), None)
        elapsed = (30.-view.timer_seconds if last is None
                   else last.final_seconds+(view.seconds_since_offer or 0.))
        target = view.legal_prices[action]
        if pending is None or pending[0] != target:
            if pending is not None:
                counts["对手加价后重新预填"] += 1
            else:
                counts["模拟开始预填"] += 1
            rounds = rng.choice(delays)/quote_interval
            whole = int(rounds)
            # Round to adjacent turns without inflating short tap delays into full turns.
            pending = target, elapsed+(whole+(rng.random() < rounds-whole))*quote_interval
        if elapsed+1e-6 < pending[1]:
            return PASS
        pending = None
        counts["模拟完成确认"] += 1
        return action

    return choose


def animated_quote(policy, step, jump, counts, *, increment_seconds, lead_safe=None):
    """Retain completed cursor movements while exact submissions race the next rival quote."""
    cursor = None
    pending_increment = None
    pending_confirm = None
    last_target = None

    def choose(view):
        nonlocal cursor, pending_increment, pending_confirm, last_target
        action = policy(view)
        if view.phase != 3:
            return action
        if cursor is None:
            cursor = view.opening_price
        last = next((event for event in reversed(view.public_actions) if event.action >= FINAL), None)
        elapsed = 30. - view.timer_seconds if last is None else last.final_seconds + (view.seconds_since_offer or 0.)
        if pending_increment is not None and elapsed >= pending_increment[1]:
            cursor = pending_increment[0]
            pending_increment = None
        target = view.legal_prices.get(action) if action >= FINAL else None
        if last_target is not None and target is not None and target != last_target:
            counts["报价变化后保留已填金额"] += int(cursor > view.opening_price)
        if target != last_target:
            pending_confirm = None
        last_target = target
        if target is None:
            if (lead_safe is not None and last is not None and last.seat == view.seat and view.attempts_left > 0
                    and pending_increment is None and cursor == last.price and 2 <= view.timer_seconds <= LIVE_FINAL_WINDOW
                    and any(event.action >= FINAL and event.seat != view.seat for event in view.public_actions)
                    and lead_safe(view, last.price + 2 * step)):
                pending_increment = cursor + step, elapsed + increment_seconds
                counts["领先时先加一档"] += 1
            return PASS
        if pending_increment is not None or cursor > target:
            return PASS
        if cursor == target:
            if pending_confirm is None:
                pending_confirm = elapsed + UI_TIMING.confirm_seconds
            if elapsed < pending_confirm:
                return PASS
            counts["固定金额提交"] += 1
            return action
        gap = target - cursor
        jumps, remainder = divmod(gap, jump)
        steps, remainder = divmod(remainder, step)
        if remainder or view.timer_seconds <= UI_TIMING.confirm_seconds + (jumps + steps) * increment_seconds:
            return PASS
        pending_increment = cursor + (jump if jumps else step), elapsed + increment_seconds
        counts["追价调价按键"] += 1
        return PASS

    return choose


def react_to_focal_quotes(rivals, focus, profile, increases, seed, counts, *, reply_odds=1., late_reply_odds=1., bid_step=None,
                          early_market=None, reference_box_value=None):
    """Sample a table response to a new lead, optionally conditioned on the simulated box value."""
    lead_key = None
    response_due = None
    response_increase = 0

    def adapt(policy):
        def choose(view):
            nonlocal lead_key, response_due, response_increase
            if view.phase != 3 or view.leader != focus or view.seconds_since_offer is None:
                return policy(view)
            bids = [event for event in view.public_actions if event.action >= FINAL]
            if not bids or bids[-1].seat != focus:
                return policy(view)
            last = bids[-1]
            quote = last.price, last.final_seconds
            if lead_key != quote:
                lead_key = quote
                counts["实录反应模型接管的本人领先"] += 1
                clock = max(1, round(view.timer_seconds+view.seconds_since_offer))
                bidders = len({event.seat for event in bids})
                if early_market is not None and clock > LIVE_FINAL_WINDOW:
                    model, markups = early_market
                    counts["早段使用对手实录的本人领先"] += 1
                else:
                    model, markups = profile, increases
                # Paired policies share the random draw for the same numbered lead.
                # Price and time change the response probability through the profile.
                lead_number = sum(event.seat == focus for event in bids)
                draw = Random(seed ^ (lead_number * 0x2CC453))
                target = draw.random()
                response_due = None
                reply_price = round(1_000_000*last.price/reference_box_value) if reference_box_value is not None else last.price
                chance = model.chance(reply_price, clock, bidders, 0., clock)
                shifted = chance
                early = 0.
                if reply_odds != 1.:
                    shifted = chance * reply_odds / (1 - chance + chance * reply_odds)
                elif late_reply_odds != 1. and clock > 5:
                    early = model.chance(reply_price, clock, bidders, 0., 5.)
                    late = chance-early
                    if late > 0. and chance < 1.:
                        shifted = early+(1-early)*late*late_reply_odds/(1-chance+late*late_reply_odds)
                if target < shifted:
                    # Keep the fitted timing within the affected part of the countdown.
                    if shifted != chance and target >= early:
                        target = early+(target-early)*(chance-early)/(shifted-early)
                    lower, upper = 0., float(clock)
                    for _ in range(12):
                        estimate = (lower+upper)/2
                        if model.chance(reply_price, clock, bidders, 0., estimate) < target:
                            lower = estimate
                        else:
                            upper = estimate
                    response_due = upper
                    response_increase = draw.choice(markups)
            if response_due is None or view.seconds_since_offer < response_due:
                return PASS
            choice = bid_at_or_below(view, last.price+response_increase, bid_step=bid_step)
            if choice == PASS:
                return PASS
            counts["本人领先后按实录模型完成跟价"] += 1
            return choice

        return choose

    return {seat:adapt(policy) for seat, policy in rivals.items()}


def early_peer_leads(recordings):
    return [case for row in recordings if not row.own_bid for case in row.cases
            if case.clock is not None and case.clock > LIVE_FINAL_WINDOW]


def lead_rows(recordings, *, latest_jump=True):
    for row in recordings:
        for case in row.cases:
            if type(case.clock) is not int or case.clock <= 0:
                continue
            history = case.history
            jumped = (case.lead_offset_steps > 0 if latest_jump and case.lead_offset_steps is not None
                      else bool(history.previous_jump))
            state = AuctionState(case.price, case.lead_seat == 0, case.clock, 0., case.bidders,
                                 history.recent_quotes, jumped, 0)
            reply = case.reply
            observed = (reply.delay, reply.markup) if reply else (None, 0)
            yield state, observed


def fit_opponent(training, recordings, opening, step, jump, *, latest_jump=True):
    from sklearn.tree import DecisionTreeClassifier

    samples = tuple(lead_rows(recordings, latest_jump=latest_jump))
    features = [reply_features(board, opening, step) for board, _ in samples]
    targets = [0 if delay is None or delay > min(5, board.seconds) else
               2 if increase >= 3*step else 1 for board, (delay, increase) in samples]
    model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=12, random_state=724)
    model.fit(features, targets)
    leaves = defaultdict(list)
    for node, (_, reply) in zip(model.apply(features), samples, strict=True):
        leaves[str(node)].append(reply)
    openers = []
    for profile in training:
        if profile.rush_fee or profile.market_offers is None or profile.own_final_bid != 0:
            continue
        if profile.market_offers:
            first = profile.market_offers[0]
            openers.append((first.seconds, first.price-opening))
        else:
            openers.append((None, 0))
    tree = model.tree_
    large_jump_games = sum(any(case.reply is not None and case.reply.markup >= step+jump for case in row.cases)
                           for row in recordings)
    return {"opening_samples":openers, "all_leads":[reply for _, reply in samples],
            "tree":{"feature":tree.feature.tolist(), "threshold":tree.threshold.tolist(),
                    "left":tree.children_left.tolist(), "right":tree.children_right.tolist()},
            "leaves":dict(leaves), "large_jump_games":large_jump_games, "visible_market_games":len(recordings),
            "latest_lead_jump":latest_jump}


def check_replies(model, reserved, step):
    rows = [(board, reply) for board, reply in lead_rows(reserved, latest_jump=model.data.get("latest_lead_jump", False))
            if board.seconds >= 2]
    errors = defaultdict(list)
    actual = Counter()
    for board, (delay, increase) in rows:
        horizon = min(5, board.seconds)
        observed = 0 if delay is None or delay > horizon else 2 if increase >= 3*step else 1
        actual[observed] += 1
        for name, pooled in (("总体统计", True), ("对手树", False)):
            branches = model(board, pooled=pooled, window=horizon)
            reply = sum(branch.probability for branch in branches)
            jump = sum(branch.probability for branch in branches if branch.increase >= 3*step)
            errors[name].append(((reply-(observed > 0))**2, (jump-(observed == 2))**2))
    return {"可核验领先报价":len(rows), "无人跟价":actual[0], "跟价":actual[1], "一次加价至少三档":actual[2],
            "Brier分数（越低越好）":{name:{"任何跟价":round(fmean(a for a,_ in values),4),
                                      "跳价":round(fmean(b for _,b in values),4)} for name, values in errors.items()}}


def observed_bid_sizes(recordings):
    groups = defaultdict(list)
    for recording in recordings:
        for case in recording.cases:
            if type(case.clock) is not int or case.clock < 5:
                continue
            offset = case.lead_offset_steps
            bucket = ("幅度未核实" if offset is None else "最低价" if offset == 0
                      else "多一档" if offset == 1 else "多两档及以上")
            groups[bucket].append(case)
    return {name:{"报价":len(cases), "独立盘面":len({case.recording for case in cases}),
                  "我方报价":sum(case.lead_seat == 0 for case in cases),
                  "五秒内被跟价":sum(case.reply is not None and case.reply.delay <= 5 for case in cases)}
            for name,cases in groups.items()}


def draw_rush_pattern(patterns, rng):
    return rng.choice(patterns) if patterns else None


def choose_rush_market(traces, plans, pattern, rng):
    """Keep the recent rush rate while using the corresponding seats' later bidding."""
    compatible = [tape for tape in traces if tape in plans and (plans[tape][0] is None) == (pattern is None)]
    exact = [tape for tape in compatible if plans[tape][0] == pattern]
    if eligible := exact or compatible:
        tape = rng.choice(eligible)
        return tape, plans[tape][1], True
    return rng.choice(traces), None, False


def rival_price_order(tape, rng=None):
    amounts = {offer.seat: offer.price for offer in tape.offers}
    seats = list(range(1, SEATS))
    if rng is not None:
        rng.shuffle(seats)
    return sorted(seats, key=lambda seat: amounts.get(seat, 0), reverse=True)


def rank_rush_seat(tape, pattern, plans, rank_history, rng):
    if pattern is None:
        return None
    if (plan := plans.get(tape)) is not None and plan[1] is not None:
        return plan[1]
    ranks = rank_history.get(pattern, rank_history[None])
    return rival_price_order(tape, rng)[rng.choice(ranks)]


def opponents(seed, focus, patterns, lead_limit, scale, *, extreme_count, step, jump_rate, starts, delays,
              market_trace=None, preserve_market_reply=False, clue_competition=None, preserve_market_prices=False,
              market_rotation_slack=None, recorded_rusher=None):
    rng = Random(seed ^ 27)
    seats = [seat for seat in range(SEATS) if seat != focus]
    styles = seat_aggressions(seed)
    rush = draw_rush_pattern(patterns, rng)
    rush_seat = rng.choice(seats)
    if recorded_rusher is not None:
        rush_seat = seats[recorded_rusher - 1]
    assigned = extreme_assignments(seed, seats, extreme_count)
    standard_seats = [seat for seat in seats if seat not in assigned]
    jump_rng = Random(seed ^ 41023)
    jump_seat = jump_rng.choice(standard_seats) if standard_seats and jump_rng.random() < jump_rate else None

    def build(seat):
        base = styled_rule(styles[seat], scale, trade=seat % 2 == 0, clue_limit=lead_limit)
        start = rng.choice(starts) if starts else 10.
        delay = rng.choice(delays) if delays else 1.5
        learned_market = None
        if market_trace is not None and seat in standard_seats:
            from mumu_market_behavior import market_schedule

            learned_market = market_schedule(market_trace, seats.index(seat)+1, preserve_reply_delay=preserve_market_reply,
                                             bid_step=step if preserve_market_prices else None,
                                             seat_mapping=(focus, *seats) if market_rotation_slack is not None else None,
                                             rotation_slack=market_rotation_slack or 0.)

        def choose(view):
            if view.phase != 3:
                if seat == rush_seat and rush == (view.round, view.phase) and RUSH in view.legal_prices:
                    return RUSH
                if view.phase == 2 and clue_competition and view.round in clue_competition:
                    return recorded_clue_bid(view, clue_competition[view.round][seat])
                return base(view)
            if learned_market is not None:
                return learned_market(view)
            clock = view.timer_seconds or 0.
            if clock <= 1:
                return PASS
            if view.leader is None and 30-clock < start:
                return PASS
            if view.seconds_since_offer is not None and view.seconds_since_offer < delay:
                return PASS
            action = base(view)
            if seat == jump_seat and action == FINAL and view.leader is not None and FINAL+2 in view.legal_prices:
                target = view.legal_prices[FINAL+2]
                if not any(event.action == FINAL+2 for event in view.own_actions) and target <= view.estimate+step:
                    return FINAL+2
            return action

        return extreme_opponent(choose, assigned[seat], seed, seat, focus) if seat in assigned else choose

    return {seat:build(seat) for seat in seats}, assigned


def planner_state(view, step):
    offers = [event for event in view.public_actions if event.action >= FINAL]
    last = [event.price for event in offers]
    if not last and view.leader is not None:
        last.append(view.opening_price)
    elapsed = view.seconds_since_offer or 0.
    if offers and (observed_at := offers[-1].final_seconds) is not None:
        recent = sum(event.final_seconds is not None and 0 < observed_at-event.final_seconds <= 5
                     for event in offers[:-1])
    else:
        recent = len(last)-1 if last and elapsed <= 5 else 0
    return AuctionState(last[-1] if last else 0, view.leader == view.seat,
                        view.timer_seconds if view.timer_seconds is not None else 10., elapsed,
                        len({event.seat for event in view.public_actions if event.action >= FINAL}),
                        min(3, recent),
                        len(last) >= 2 and last[-1]-last[-2] > step, view.attempts_left,
                        any(offer.seat == view.seat for offer in offers))


def worst_decile(values):
    return fmean(sorted(values)[:max(1, (len(values) + 9) // 10)])


def low_risk_early_first(view, values, cost):
    return (view.leader is not None and not any(event.action >= FINAL for event in view.own_actions)
            and fmean(value < cost for value in values) <= .05)


def final_cashflow(branch, result, focus):
    gross = branch.board.total-result.final_price if result.leader == focus else 0
    no_sale_fee = branch.rules.unsold_penalty if result.leader is None else 0
    refund = 0
    if result.leader not in (None, focus):
        winner_cost = result.final_price+result.fees[result.leader]+branch.entry_fee
        refund = int(max(0, winner_cost-branch.board.total)*branch.rebate)
    return gross, refund, no_sale_fee


def release_cashflow(branch, result, focus, purchase_fee, rush_fee):
    spent = result.fees[focus]
    gross, refund, no_sale_fee = final_cashflow(branch, result, focus)
    amounts = {"中标价差":gross, "未中标补偿":refund, "买线索":-purchase_fee,
               "竞价线索":-(spent-purchase_fee-rush_fee), "抢拍":-rush_fee,
               "入场":-branch.entry_fee, "流拍":-no_sale_fee}
    if sum(amounts.values()) != result.profit[focus]:
        raise RuntimeError("发布验收收支分解与模拟结算不符")
    return amounts


def record_clue_auction_content(branch, result, focus, totals):
    events = [event for event in result.actions if event.phase == 2]
    cards = {(turn, action):auction_content(card.rule)
             for turn in {event.round for event in events}
             for action, (card, _) in enumerate(branch.auction[turn-1], 4)}
    for label in cards.values():
        totals[label]["展示卡数"] += 1
    last_bids = {}
    for event in events:
        if not 4 <= event.action <= 6:
            continue
        key = event.round, event.action
        last_bids[key] = event
        if event.seat == focus:
            totals[cards[key]]["我方提交次数"] += 1
    spent = 0
    for key, event in last_bids.items():
        if event.seat == focus:
            totals[cards[key]]["我方成交次数"] += 1
            totals[cards[key]]["我方成交扣款"] += event.price
            spent += event.price
    return spent


def release_tail_cashflows(current, candidate):
    pairs = list(zip(current, candidate, strict=True))
    count = (len(pairs)+9)//10
    old_tail = sorted(current, key=lambda row:sum(row.values()))[:count]
    selected = sorted(pairs, key=lambda pair:sum(pair[1].values()))[:count]
    same_seeds, new_tail = zip(*selected, strict=True)
    return {label:{field:fmean(value[field] for value in new_tail)-fmean(value[field] for value in reference)
                   for field in new_tail[0]}
            for label,reference in (("各策略自己的最差一成", old_tail), ("候选最差一成的相同随机种子", same_seeds))}


def auction_panel_fit(training, held):
    def identity(card):
        return clue_rule_identity(card.rule)

    def counts(panels):
        return Counter(identity(card) for panel in panels for card in panel)

    def repeats(panels):
        return sum(len({identity(card) for card in panel}) < 3 for panel in panels)

    def distance(model, actual):
        a, b = sum(model.values()), sum(actual.values())
        return round(sum(abs(model[key]/a-actual[key]/b) for key in model.keys() | actual.keys())/2, 5)

    fitted, validation = Decks(training), Decks(held)
    results = {}
    for round_ in range(1, 5):
        original = Counter(map(identity, fitted.pool("auction", round_)))
        panels = fitted.recorded_auction_panels.get(round_, ())
        actual = validation.recorded_auction_panels.get(round_, ())
        use_panels = len(panels) >= MIN_RECORDED_AUCTION_PANELS
        slots = sum(original.values())
        repeated = sum(comb(n, 3)+comb(n, 2)*(slots-n) for n in original.values()) / comb(slots, 3) if slots >= 3 else None
        results[round_] = {"训练三槽回合":len(panels), "留出三槽回合":len(actual), "留出重复回合":repeats(actual),
                           "旧发牌重复概率":round(repeated, 5) if repeated is not None else None,
                           "整组发牌重复概率":round(repeats(panels)/len(panels), 5) if use_panels else repeated}
        if actual:
            held_counts = counts(actual)
            learned_sets = {frozenset(counts((panel,)).items()) for panel in panels}
            known_rules = counts(panels)
            unseen_panels = [panel for panel in actual if frozenset(counts((panel,)).items()) not in learned_sets]
            unseen_rules = sum(any(identity(card) not in known_rules for card in panel) for panel in actual)
            results[round_].update(旧发牌单卡频率距离=distance(original, held_counts),
                                   整组发牌单卡频率距离=distance(known_rules if use_panels else original, held_counts),
                                   留出有未见组合的回合=len(unseen_panels), 留出有未见单卡规则的回合=unseen_rules,
                                   有望按已知规则重组的留出新牌组=sum(all(identity(card) in known_rules for card in panel)
                                                                   and len(counts((panel,))) == 3 for panel in unseen_panels))
            if use_panels:
                rng = Random(82201+round_)
                recombined = tuple(fitted.sample_auction_panel(round_, rng, recombine=True) for _ in range(4096))
                generated_sets = {frozenset(counts((panel,)).items()) for panel in recombined}
                results[round_].update(重组抽样牌组=len(recombined), 重组发牌重复概率=round(repeats(recombined)/len(recombined),5),
                                       重组发牌单卡频率距离=distance(counts(recombined), held_counts),
                                       重组抽样命中的留出新牌组=sum(frozenset(counts((panel,)).items()) in generated_sets
                                                                   for panel in unseen_panels))
    return results


def describe_rush_patterns(patterns):
    return dict(Counter("不抢拍" if pattern is None else f"第{pattern[0]}轮{STAGES[pattern[1]]}"
                        for pattern in patterns))


def preceding_rush_profiles(folders, room, opening, step, test_ids, *, window=24):
    from mumu_elite_rollout import verified_room_rounds

    samples = {row.id:row for row in read_samples(folders, room=room, bid_step=step, default_opening=opening,
                                                  max_clue_increment=None)}
    history = []
    profiles = {}
    for match in verified_room_rounds(tuple(folders), room):
        # A held-out table only sees preceding settlements. Own rushes censor rival intent.
        if match.key in test_ids:
            profiles[match.key] = tuple(history[-window:])
        sample = samples.get(match.key)
        if sample is not None and sample.rush_seat != 0 and (pattern := rush_pattern(sample)) is not False:
            history.append(pattern)
    return profiles


def live_clue_view(view, allow_rush=False, *, buy_multiplier=LIVE_BUY_MULTIPLIER,
                   auction_multiplier=LIVE_AUCTION_MULTIPLIER, opening_times=None, observed_own_actions=False):
    if view.phase not in (0, 2):
        return view
    multiplier = buy_multiplier if view.phase == 0 else auction_multiplier
    auction_closing = view.phase == 2 and view.timer_seconds is not None and view.timer_seconds < 3
    prices = {PASS: 0}
    for action, amount in view.legal_prices.items():
        if action == RUSH and allow_rush:
            prices[action] = amount
        if not auction_closing and 1 <= action < RUSH and (slot := (action - 1) % 3) < len(view.cards):
            if view.phase == 2 and opening_times is not None and slot+1 in opening_times:
                available = opening_times[slot+1]
                if available is None or view.clue_seconds_elapsed is None or view.clue_seconds_elapsed < available:
                    continue
            base = view.cards[slot].price
            if amount == 0 or (base > 0 and (multiplier is None or amount < base * multiplier)):
                prices[action] = amount
    own = submitted_actions(view.own_actions) if observed_own_actions else view.own_actions
    return replace(view, legal_prices=prices, own_actions=own)


def average_purchase_slots(view, policy, selected: int, *, keep_purchase_decision: bool) -> int:
    return normalized_purchase(view, policy, selected, mode="averaged", keep_purchase_decision=keep_purchase_decision)


def valuation_auction_offers(view):
    confirmed = (*view.private_clues, *view.public_clues)
    if len(identified_box_values(confirmed)) == 1:
        return {PASS: 0}
    return {PASS: 0, **{action: price for action, price in view.legal_prices.items() if 4 <= action <= 6
            and view.cards[action-4].rule.metric and late_clue_priority(view.cards[action-4].rule, confirmed) >= 3}}


def purchase_support(report: dict, role: str, training_ids: set[str]) -> dict[tuple[int, int], dict[str, int]]:
    """Count independent training tables in both the bought and skipped groups."""
    training_rounds = {int(number) for number, tape in report["录像路径"].items() if tape in training_ids}
    support = {}
    for row in report["可比较条件逐组"]:
        if row["阶段"] != "线索购买" or row["角色"] != role:
            continue
        counts = {action: len(training_rounds.intersection(numbers)) for action, numbers in row["录像局号"].items()}
        if min(counts["已确认采取动作"], counts["跳过"]) >= 5:
            support[row["回合"], row["首次已确认可操作卡的最低报价"]] = counts
    return support


def empirical_box_values(view, totals, center, width, *, evidence_exponent=.5):
    if known := identified_box_values((*view.private_clues, *view.public_clues)):
        return known
    precision = max(1, view.evidence)**evidence_exponent
    return tuple(max(view.revealed_price_floor, view.estimate + (value - center) / precision * width) for value in totals)


def simulated_tail_values(view, values, width):
    if known := identified_box_values((*view.private_clues, *view.public_clues)):
        return known
    return rescale_forecast(values, width, view.revealed_price_floor)


def recorded_peer_markets(folders, training, opening, step, *, include_focal_history: bool = False):
    from mumu_live_batch import read_journal

    locations = {folder.name: folder for folder in folders}
    traces = []
    for sample in training:
        if sample.market_offers is None or (not include_focal_history and (sample.own_final_bid or not sample.market_offers)):
            continue
        source, match = sample.id.split("/", 1)
        trace = read_market_trace(read_journal(locations[source] / match / "events.jsonl"), opening, step, include_own=True)
        if trace is None or trace.opening_timer is None:
            continue
        peers = tuple(offer for offer in trace.offers if offer.seat != 0)
        focal = max((offer.price for offer in trace.offers if offer.seat == 0), default=0)
        if peers == sample.market_offers and focal == sample.own_final_bid:
            traces.append((sample.id, trace))
    return tuple(traces)


def observed_purchase_panels(events: list[dict]) -> dict[int, tuple[int, tuple[Card, ...]]]:
    previous, panels, submitted = {}, {}, set()
    for event in events:
        turn, timer = event.get("round"), event.get("timer")
        if (event.get("phase") != "线索购买" or turn not in (1, 2, 3, 4) or turn in submitted
                or turn in panels or "tab" in event or not isinstance(timer, int) or not 3 <= timer <= 30):
            continue
        order = event.get("model_clue") or {}
        clicked = order.get("status") in ("已提交付费购买", "已提交免费线索")
        if clicked:
            submitted.add(turn)
            # The journal writes the freshly checked, before-tap image with the submission event.
            age = order.get("last_frame_to_tap_ms")
            if (order["status"] != "已提交付费购买" or event.get("action") != order["status"]
                    or not event.get("image") or type(age) not in (int, float) or not 0 <= age <= 125):
                continue
        visible = {card["slot"]: card for card in event.get("clues", ())}
        if visible.keys() != {1, 2, 3}:
            continue
        cards = []
        for slot in (1, 2, 3):
            card = visible[slot]
            rule, price = ClueRule.read(card["clue"]), card.get("displayed_price")
            if (not rule or card.get("button") != "购买" or card.get("button_enabled") is False
                    or type(price) is not int or price <= 0):
                break
            cards.append(Card(rule, price, card.get("stars")))
        if len(cards) != 3:
            continue
        menu, at = tuple(cards), event["seconds"]
        slot = order.get("slot")
        checked_price = (clicked and slot in (1, 2, 3) and menu[slot-1].price == order.get("price"))
        if (saved := previous.get(turn)) is not None and saved[0] == menu and at > saved[1] and (at-saved[1] >= .12 or checked_price):
            if clicked and not checked_price:
                continue
            panels[turn] = (timer, menu)
        elif saved is None or saved[0] != menu:
            previous[turn] = (menu, at)
    return panels


def recorded_purchase_timing(folders, training):
    from mumu_elite_rollout import recorded_events

    paths = {folder.name: folder for folder in folders}
    windows, receipts = defaultdict(list), []
    for sample in training:
        source, match = sample.id.split("/", 1)
        rounds = defaultdict(list)
        submitted = {}
        for event in recorded_events(paths[source] / match / "summary.json", recover_auction_receipts=False):
            turn = event.get("round")
            if event.get("phase") != "线索购买" or turn not in (1, 2, 3, 4):
                continue
            rounds[turn].append(event)
            action = event.get("model_clue") or {}
            if action.get("status") in ("已提交付费购买", "已提交免费线索"):
                submitted[turn, action.get("slot")] = event["seconds"]
            trial = event.get("experiment") or {}
            if trial.get("evidence") in ("同阶段连续画面", "同阶段部分验证", "数值回执"):
                start = submitted.pop((turn, trial.get("slot")), None)
                received = trial.get("seconds")
                if start is not None and type(received) in (int, float) and 0 < received-start <= 3.5:
                    receipts.append(received-start)
        for turn, events in rounds.items():
            if any(event.get("purchase_rush_announced") or "抢拍" in event.get("purchase_seats", {}).values() for event in events):
                continue
            clocked = [event for event in events if type(event.get("timer")) is int and 0 <= event["timer"] <= 30]
            first = next((event["timer"] for event in clocked if event["timer"] >= 3 and len(event.get("clues", ())) == 3
                          and any(card.get("button") in ("购买", "免费") for card in event["clues"])), None)
            if first is None:
                continue
            if turn == 1:
                windows[turn].append((first, first))
                continue
            closed = next((event["timer"] for event in clocked
                           if len(seats := event.get("purchase_seats", {})) == 3 and set(seats.values()) == {"已结束"}), None)
            if closed is None and any(event["timer"] <= 3 and "选购中" in event.get("purchase_seats", {}).values()
                                      for event in clocked):
                closed = 3
            if closed is not None:
                windows[turn].append((first, min(first, max(3, closed))))
    if not all(windows.get(turn) for turn in (1, 2, 3, 4)) or not receipts:
        raise ValueError("较早录像缺少可核实的选购开始时钟、他席结束时点或购买回执")
    receipt = round(median(receipts))
    return {turn: tuple(PurchaseTiming(first, last, max(1, receipt)) for first, last in samples)
            for turn, samples in windows.items()}, receipts


def preceding_peer_markets(folders, room, opening, step, holdout, window):
    from mumu_elite_rollout import verified_room_rounds
    from mumu_market_behavior import wallet_records

    settlements = wallet_records(folders)
    completed = {}
    for row in verified_room_rounds(tuple(folders), room):
        stamp = settlements.get(row.key, {}).get("time")
        if isinstance(stamp, str):
            try:
                completed[row.key] = datetime.fromisoformat(stamp).timestamp()
            except ValueError:
                continue
    samples = [row for row in read_samples(folders, room=room, bid_step=step, default_opening=opening,
                                           max_clue_increment=None) if row.id in completed]
    traces = dict(recorded_peer_markets(folders, samples, opening, step))
    values = {row.id:row.value for row in samples}
    history = sorted(traces, key=completed.__getitem__)
    return {match:tuple((key, values[key], traces[key]) for key in history if completed[key] < completed[match])[-window:]
            for match in sorted(holdout) if match in completed}


def price_conditioned_reply_models(recent_peer_markets, opening, step, *, compare_absolute=False):
    from mumu_reply_windows import fit_profile

    absolute, relative = {}, {}
    for match, tapes in recent_peer_markets.items():
        cases = [(case, value) for key,value,tape in tapes if value > 0
                 for case in market_cases(key, tape.offers, step=step, opening=opening)]
        markups = tuple(case.reply.markup for case,_ in cases if case.reply and case.reply.markup >= step)
        if len(cases) >= 12 and len(markups) >= 5:
            relative[match] = fit_profile([replace(case, price=round(1_000_000*case.price/value)) for case,value in cases],
                                          "price_clock_bidders", censor_deadline=True), markups
            if compare_absolute:
                absolute[match] = fit_profile([case for case,_ in cases], "price_clock_bidders", censor_deadline=True), markups
    return absolute, relative


def conditional_win_risk(values, cost, quiet_probability):
    loss_count = sum(value < cost for value in values)
    if loss_count in (0, len(values)):
        return loss_count/len(values)
    quiet = tuple(quiet_probability(value) for value in values)
    total = sum(quiet)
    return sum(weight for value,weight in zip(values,quiet,strict=True) if value < cost)/total if total else loss_count/len(values)


def conditional_auction_returns(values, price, current, *, rebate, rival_entry_fee, quiet_bid, quiet_wait, after_reply):
    net_bid, net_wait = [], []
    for value in values:
        bid_quiet, wait_quiet = quiet_bid(value), quiet_wait(value)
        margin = LIVE_PROFIT_AGGRESSION.loss_adjusted_profit(value-price)
        quiet_rebate = rebate*max(0, current+rival_entry_fee-value)
        net_bid.append(bid_quiet*margin+(1-bid_quiet)*after_reply(price,value))
        net_wait.append(wait_quiet*quiet_rebate+(1-wait_quiet)*after_reply(current,value))
    return fmean(net_bid), fmean(net_wait)


def archived_final_forecasts(folders, rollout, make, training, test, encoder, info, *, use_logged_samples=False):
    from mumu_box_value import CATALOG_PATH, read_catalog
    from mumu_elite_forecast_review import first_forecast
    from mumu_elite_rollout import EliteGuide, elite_rounds
    from mumu_live_batch import read_journal

    world = next(match for sample in training if (match := make(sample, 0, recorded=True)) is not None)
    catalog = read_catalog(CATALOG_PATH)
    totals = tuple(sample.value for sample in training)
    opening, step, fee = (info[field] for field in ("最终起拍", "最小加价", "入场费"))
    ids = {sample.id for sample in test}
    locations = {folder.name:folder for folder in folders}
    forecasts = {}
    for match in elite_rounds(tuple(folders)):
        if match.key not in ids or match.summary.get("recording_continuation"):
            continue
        source, name = match.key.split("/", 1)
        guide = EliteGuide(encoder, None, world.prior, catalog, info["盲盒估值先验"], 0,
                           totals=totals, role=match.summary.get("lobby_role") or "通用角色",
                           step=step, jump=info["大额加价"], forecast_width=rollout.forecast_width,
                           reference_upper_retention=rollout.reference_upper_retention)
        events = read_journal(locations[source]/name/"events.jsonl")
        frames = events if use_logged_samples else (event for event in events if not event.get("model_bid"))
        quote = first_forecast(frames, guide, opening, step, fee, require_legal=True, use_logged_samples=use_logged_samples)
        if quote:
            forecasts[match.key] = {**quote, "reference_upper_retention":rollout.reference_upper_retention}
    return forecasts


def evaluate_policies(make, test, training, info, encoder, checkpoint_paths, role, repeat, opponent, *,
                      iterative=False, rosters=None, reply_profiles=None, release_check=False, guard_first_bid=False,
                      spending_check=False, role_comparison=False, role_candidates=(), role_spending=None,
                      calibrated_width=None, bid_size_check=False,
                      tail_check=False, pace_profiles=None, low_spend_roles=False, ordinary_market_traces=(),
                      rush_wait_width=None, release_forecast_width=1., bid_size_width=1., own_rush_width=None,
                      own_rush_profiles=None, risk_level_check=False, compare_clue_networks=False,
                      compare_clue_phases=False, compare_paid_clues=False, compare_free_clues=False, compare_clue_content=False,
                      compare_candidate_cost=False, compare_contested_clue_margin=False, compare_auction_panels=False,
                      royal_cap=None, royal_opening_baseline=False, royal_current_cap=None,
                      royal_focal_wallet=None, recorded_market_traces=(), rival_cost_check=False,
                      recorded_market_values=(), execution_profiles=None, archived_forecasts=None, focal_replies=None,
                      role_reply_odds=(), role_free_rebid_limit=None, observed_clue_competition=False,
                      compare_constraints=False, preserve_market_prices=False, current_avoids_paid_outlines=False,
                      early_peer_market=None, royal_stay_check=None, recent_peer_markets=None,
                      value_replies=None, recent_price_replies=None, quiet_risk_check=False,
                      conditional_return_check=False, compare_evidence_width=False, wait_final_check=False,
                      late_reply_odds=(), terminal_tail_guard=None, clue_pressure=1., contested_clue_margin=0.,
                      rush_information_check=False, compare_rebid_tail=False, clue_withdrawal_models=None,
                      compare_royal_reply_decision=False, held_auction_panels=None, observed_clue_auction_clock=None,
                      content_clue_windows=None, clue_auction_replay=None, focal_clue_openings=None,
                      observed_clue_own_actions=False, paid_purchase_support=None,
                      audit_recorded_clock=False, replay_observed_clock=False, rush_market_plans=None,
                      focal_ratio_replies=None, royal_layout_history=(), royal_tail_offset=None,
                      purchase_slot_ablation=False, purchase_rankers=None, purchase_recorded_only=False,
                      evidence_alignment=False, first_quote_residual=None, grade_conditioned_final=False,
                      animated_increment=None, first_risk_limit=None, purchase_clock=None, purchase_timings=None,
                      restrict_final_bid=True, clue_buy_limit=LIVE_BUY_MULTIPLIER, profit_samples=None,
                      elite_grade_prior=None, purchase_rank_base_order=None,
                      held_purchase_panels=None, held_peer_markets=None):
    import torch

    if royal_layout_history:
        from mumu_elite_forecast_review import blend_layout_prices, layout_matched_prices
    if royal_tail_offset is not None:
        from mumu_royal_tail_calibration import adjust_lower_tail

    execution_profiles = execution_profiles or {}
    clue_withdrawal_models = clue_withdrawal_models or {}
    purchase_rankers = purchase_rankers or {}
    opening, step, entry = info["最终起拍"], info["最小加价"], info["入场费"]
    rebate, unsold = info["亏损补贴比例假设"], info["流拍罚金假设"]
    as_live = (release_check or spending_check or role_comparison or calibrated_width is not None
               or bid_size_check or tail_check or pace_profiles is not None or low_spend_roles
               or rush_wait_width is not None or own_rush_width is not None or risk_level_check or rival_cost_check)
    decision_entry = 0 if as_live and info["场次"] == "大众场" else entry
    decision_unsold = 0 if as_live else unsold
    totals = tuple(profile.value for profile in training)
    center = fmean(totals)
    response_delays = tuple(delay for delay, _ in opponent.data["all_leads"] if delay is not None)
    delays = () if as_live and info["场次"] == "大众场" else response_delays
    jump_rate = opponent.data["large_jump_games"]/max(1,opponent.data["visible_market_games"])
    rival_prices = tuple(max(profile.rival_bids) for profile in training)
    positive_prices = tuple(price for price in rival_prices if price > 0)
    rush_benchmark = (opening + max(0, round((median(positive_prices)-opening)/step))*step
                      if positive_prices else opening)
    rush_confident_rounds = {RUSH_SECOND_CONFIDENT:2, RUSH_CONFIDENT:3, RUSH_LATE_CONFIDENT:4}
    rush_probe_rounds = {RUSH_SECOND_PROBE:2, RUSH_PROBE:3, RUSH_LATE_PROBE:4}
    rush_information_names = (RUSH_SECOND_CONFIDENT, RUSH_CONFIDENT, RUSH_SECOND_PROBE, RUSH_PROBE)
    patterns = tuple(pattern for profile in training if (pattern := rush_pattern(profile)) is not False)
    clue_windows = (recorded_clue_competition(training, preserve_timing=clue_auction_replay == "timed")
                    if observed_clue_competition else {})
    limit = max((profile.ordinary_price or 0 for profile in training), default=1_600)
    recorded_wallets = [row.own_opening_wallet for row in training
                        if wallet_after_entry(row.own_opening_wallet, entry) is not None]
    rival_start_times = [profile.market_offers[0].seconds for profile in training
                         if not profile.rush_fee and profile.market_offers]
    rival_reply_times = [case.reply.delay for profile in training if profile.market_offers
                         for case in market_cases(profile.id, profile.market_offers, step=step) if case.reply]
    skills = ROLES[role]
    planned_offsets = {PLAN_MINIMUM: (0,), PLAN_POOLED_MINIMUM: (0,), PLAN_SMALL_RAISE: (0, step),
                       PLAN_LARGE_RAISE: (0, step, info["大额加价"])}
    weights = []
    clue_settings = []
    free_weights = None
    for index, path in enumerate(checkpoint_paths):
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        model = load_weights(path, encoder, info["场次"])
        clues = checkpoint_clue_model(checkpoint)
        weights.append((weight_arrays(model), weight_arrays(clues) if clues is not None else None))
        if compare_free_clues and index == 1:
            free_model = checkpoint_clue_model(checkpoint, free_order=True)
            free_weights = weight_arrays(free_model) if free_model is not None else None
        clue_settings.append((bool(checkpoint.get("clue_auctions_trained")),
                              LIVE_PROFIT_AGGRESSION if checkpoint.get("heterogeneous_aggression") else None))
    stress_models = {f"网络·{path.stem}":index for index,path in enumerate(checkpoint_paths) if index >= 2}
    alternate_roles = {f"角色·{name}":skill for name,skill in ROLES.items()
                       if role_comparison and name not in ("通用角色",role)
                       and (not role_candidates or name in role_candidates)}
    free_role_variants = set()
    role_pairings = {}
    tighter_free_role = None
    if role_spending:
        paid_role = f"角色·{role_spending}"
        free_role = f"{paid_role}·只用免费线索"
        alternate_roles = dict.fromkeys((paid_role, free_role), ROLES[role_spending])
        free_role_variants = {FREE_ONLY, free_role}
        role_pairings = {"两角色都只用免费信息":(free_role, FREE_ONLY),
                         f"{role_spending}可付费的净增量":(paid_role, free_role),
                         f"{role}可付费的净增量":(CURRENT, FREE_ONLY)}
        if role_free_rebid_limit is not None:
            tighter_free_role = f"{free_role}·收紧跟价"
            alternate_roles[tighter_free_role] = ROLES[role_spending]
            free_role_variants.add(tighter_free_role)
            role_pairings["只用免费信息时收紧跟价的净增量"] = tighter_free_role, free_role
    if low_spend_roles:
        alternate_roles = dict.fromkeys((PELOIS_FREE_ONLY, PELOIS_NORMAL), ROLES["佩洛伊斯"])
    hazards = dict(zip((HAZARD_CLOCK, HAZARD_PACE), pace_profiles, strict=True)) if pace_profiles else {}
    compare_clue_paths = (compare_clue_phases or compare_paid_clues or compare_free_clues or compare_clue_content
                          or paid_purchase_support is not None)
    fitted_fee = 0
    if rival_cost_check:
        residuals = [fee for sample in training if (fee := rival_fee_residual(sample)) is not None]
        if not residuals:
            raise ValueError("训练录像缺少可计算的对手杂费")
        fitted_fee = round(median(residuals))

    def price_forecast(view, width, *, evidence_exponent=.5, reference=None):
        band = reference["event"].get("estimate") if reference is not None else None
        if (isinstance(band, (tuple, list)) and len(band) == 2
                and all(type(value) in (int, float) and isfinite(value) for value in band)
                and 0 <= band[0] <= band[1]):
            if known := identified_box_values((*view.private_clues, *view.public_clues)):
                return known
            lo, hi = band
            lo = max(lo, view.revealed_price_floor)
            if lo > hi:
                hi = float("inf")
            retention = reference["reference_upper_retention"]
            raw = empirical_box_values(view, totals, center, 1., evidence_exponent=evidence_exponent)
            bounded = tuple(max(lo, value) if value <= hi else hi+retention*(value-hi) for value in raw)
            return rescale_forecast(bounded, width, lo)
        return empirical_box_values(view, totals, center, width, evidence_exponent=evidence_exponent)

    def passes_tail_guard(view, values, cost, *, use_calibrated_width=False):
        if terminal_tail_guard is None:
            return True
        width, max_loss_steps = terminal_tail_guard
        wider = values if use_calibrated_width else simulated_tail_values(view, values, width)
        return fmean(value < cost for value in wider) <= .225 and cost-worst_decile(wider) <= max_loss_steps*step

    @lru_cache(maxsize=65_536)
    def quiet_probability(match, price_ratio, clock, bidders, elapsed=0., available=None):
        profile, _ = value_replies[match]
        return 1-profile.chance(price_ratio, clock, bidders, elapsed, clock if available is None else available)

    @lru_cache(maxsize=32_768)
    def rebate_after_reply(match, price, value):
        _, markups = value_replies[match]
        return rebate*fmean(max(0,price+increase+decision_entry-value) for increase in markups)

    def build(name, seed, rush_checks, quote_interval, match_key, quote_forecasts=None, *, grade_estimate=None):
        variant_name = name
        index = stress_models.get(name, int(name in (TRAINED, JOINT, TRAINED_WITHOUT_CLUE_HEAD, ROYAL_INHERITED,
                                                    TRAINED_HALF_MARGIN, TRAINED_FULL_MARGIN, TRAINED_CONTESTED_MARGIN,
                                                    TRAINED_CONTESTED_HALF_MARGIN)))

        def learner_for(model_index):
            main, clues = weights[model_index]
            trained_auction, aggression = (clue_settings[model_index]
                if (release_check or royal_cap is not None or rush_wait_width is not None or risk_level_check
                    or rival_cost_check or spending_check or role_comparison or own_rush_width is not None)
                else (True, None))
            if name == TRAINED_WITHOUT_CLUE_HEAD:
                clues = None
            elif name == CURRENT_WITH_TRAINED_CLUE_HEAD:
                clues = weights[1][1]
            return BargainValuePolicy(encoder, Random(seed), 0, main, None,
                                      allow_paid_clues=name not in (AUCTION_ONLY, FREE_ONLY, PELOIS_FREE_ONLY)
                                      and name not in free_role_variants,
                                      allow_clue_auction=trained_auction and name not in (BUY_ONLY, FREE_ONLY, PELOIS_FREE_ONLY)
                                      and name not in free_role_variants,
                                      clue_weights=clues, allow_rush=name in stress_models or name == RUSH_LEARNED,
                                      aggression=aggression,
                                      paid_margin_factor={HALF_COST_HURDLE:.5, COST_HURDLE:1.,
                                                          TRAINED_HALF_MARGIN:.5, TRAINED_FULL_MARGIN:1.,
                                                          TRAINED_CONTESTED_HALF_MARGIN:.5,
                                                          TRAINED_CONTESTED_MARGIN:1.}.get(name, contested_clue_margin),
                                      paid_margin_on_contested_clues=bool(contested_clue_margin)
                                      or name in (TRAINED_CONTESTED_MARGIN, TRAINED_CONTESTED_HALF_MARGIN))

        learner = learner_for(index)
        rush_round = {**rush_confident_rounds, **rush_probe_rounds}.get(name)
        replaced_phase = {TRAINED_PURCHASE: 0, TRAINED_CLUE_AUCTION: 2}.get(name)
        keep_free_choices = name in (TRAINED_PAID_PURCHASE, TRAINED_PAID_CLUES)
        use_valuation_auction = name in (TRAINED_VALUE_AUCTION, OUTLINE_AND_VALUE_AUCTION)
        skip_outline_purchase = (current_avoids_paid_outlines
                                 or name in (SKIP_OUTLINE_PURCHASE, OUTLINE_AND_VALUE_AUCTION, FREE_DECISION_WITHOUT_PAID_OUTLINES))
        free_strategy = name in (TRAINED_FREE_DECISION, FREE_DECISION_WITHOUT_PAID_OUTLINES)
        phase_learner = (learner_for(1) if replaced_phase is not None or keep_free_choices or use_valuation_auction
                         or name == TRAINED_FREE_ORDER or free_strategy else learner)
        purchase_order = PURCHASE_ORDER_MODES.get(name) or JOINT_ELITE_MODES.get(name)
        elite_grade_mode = ELITE_GRADE_COUNTS.get(name) or ("mixed" if name in JOINT_ELITE_MODES else None)
        fixed_final_rules = (name in purchase_rankers or purchase_order is not None or elite_grade_mode is not None
                             or name in EVIDENCE_ALIGNMENT_PHASES or name in FIRST_QUOTE_RESIDUAL_USES
                             or name in GRADE_CONDITIONED_VARIANTS
                             or name in (ANIMATED_QUOTE, ANIMATED_LEAD_PREFILL, RECORDED_PURCHASE_CLOCK,
                                         TIMED_PURCHASE, TIMED_PURCHASE_RECHECK))
        aligned_phases = ((0,2,3) if first_quote_residual is not None or grade_conditioned_final or animated_increment is not None
                          else EVIDENCE_ALIGNMENT_PHASES.get(name, ()))
        calibrate_first_tail, calibrate_first_risk, calibrate_first_return = FIRST_QUOTE_RESIDUAL_USES.get(name, (False,False,False))
        direct_calibrated_tail = name == FIRST_QUOTE_DIRECT_TAIL
        withdrawal_model = clue_withdrawal_models.get(name)
        withdrawn = set()
        forecast_context = None
        terminal_forecasts = {}

        @lru_cache(maxsize=8)
        def layout_values(board, private_clues, public_clues, baseline):
            clues = {clue.metric:clue.number for clue in (*private_clues, *public_clues) if clue.scope == ALL}
            prices, _ = layout_matched_prices(board, clues.get("总件数"), clues.get("最高品质"), royal_layout_history)
            if not prices:
                return baseline
            floor = sum(item.known_price or 0 for item in board)
            return blend_layout_prices(baseline, tuple(max(floor, price) for price in prices))

        @lru_cache(maxsize=8)
        def calibrated_tail_values(board, private_clues, public_clues, baseline):
            if identified_box_values((*private_clues, *public_clues)):
                return baseline
            floor = sum(item.known_price or 0 for item in board)
            return adjust_lower_tail(baseline, royal_tail_offset, step, floor)

        def terminal_values(view, width, evidence_exponent=.5):
            nonlocal forecast_context
            context = view.estimate, view.evidence, view.private_clues, view.public_clues
            if context != forecast_context:
                forecast_context = context
                terminal_forecasts.clear()
            key = width, evidence_exponent
            if key not in terminal_forecasts:
                reference = archived_forecasts[match_key] if name == ARCHIVED_REFERENCE else None
                terminal_forecasts[key] = price_forecast(view, width, evidence_exponent=evidence_exponent, reference=reference)
            return terminal_forecasts[key]

        def choose(view):
            if name == RECORDED_PURCHASE_CLOCK and view.phase == 0:
                view = replace(view, turns_left=min(24, ceil(purchase_clock * 24 / 30)))
            if view.phase in aligned_phases:
                # RecordedClues.estimate includes one unit of prior evidence.
                view = replace(view, evidence=1+view.evidence)
            if name == WAIT_FINAL and view.phase == 3:
                return PASS
            if royal_opening_baseline and name == CURRENT:
                return (FINAL if view.phase == 3 and view.leader is None and view.legal_prices.get(FINAL) == opening
                        and 0 < view.timer_seconds <= 10 else PASS)
            if name == ZERO_SPEND:
                if view.phase != 0:
                    return PASS
                free = {action: amount for action, amount in view.legal_prices.items() if action <= 3 and amount == 0}
                return learner(replace(view, legal_prices=free))
            if view.phase != 3:
                if as_live:
                    view = live_clue_view(view, allow_rush=name == RUSH_LEARNED,
                                          buy_multiplier=None if name == NO_CLUE_PURCHASE_LIMIT else
                                          3 if compare_constraints else clue_buy_limit,
                                          auction_multiplier=5 if name == OLD_CLUE_AUCTION_LIMIT else LIVE_AUCTION_MULTIPLIER,
                                          opening_times=(focal_clue_openings or {}).get(match_key, {}).get(view.round),
                                          observed_own_actions=observed_clue_own_actions)
                if skip_outline_purchase:
                    view = without_paid_outlines(view)
                if name == SKIP_OUTLINE_AUCTION:
                    view = without_paid_outlines(view, auction=True)
                if withdrawal_model is not None and view.phase == 2:
                    return choose_withdrawal_bid(view, learner, withdrawal_model, withdrawn, rush_checks)
                if use_valuation_auction and view.phase == 2:
                    valuation_offers = valuation_auction_offers(view)
                    if len(valuation_offers) > 1:
                        proposed = phase_learner(view)
                        if proposed != PASS and proposed in valuation_offers:
                            rush_checks["金额线索候选竞价替换现用动作"] += proposed != learner(view)
                            return proposed
                if own_rush_width is not None and RUSH in view.legal_prices:
                    if name == RUSH_LEARNED and learner(view) == RUSH:
                        return RUSH
                    if (view.round, view.phase) == (rush_round, 1):
                        if name in rush_probe_rounds:
                            return RUSH
                        if name in rush_confident_rounds:
                            fee = view.legal_prices[RUSH]
                            cost = rush_benchmark+view.spent+decision_entry+fee
                            forecast = price_forecast(view, own_rush_width)
                            can_afford = rush_benchmark+fee <= view.cash
                            within_cap = royal_cap is None or rush_benchmark <= royal_cap
                            enough_margin = (fmean(forecast) >= cost+step if restrict_final_bid else fmean(forecast) > cost)
                            within_risk = not restrict_final_bid or fmean(value < cost for value in forecast) <= .225
                            rush_checks[f"第{view.round}轮有抢拍机会"] += 1
                            rush_checks["余额满足"] += can_afford
                            rush_checks["终拍上限允许"] += within_cap
                            rush_checks["期望净额满足"] += enough_margin
                            rush_checks["中标亏损概率满足"] += within_risk
                            if can_afford and within_cap and enough_margin and within_risk and passes_tail_guard(view, forecast, cost):
                                return RUSH
                    view = replace(view, legal_prices={action: amount for action, amount in view.legal_prices.items()
                                                       if action != RUSH})
                use_trained = view.phase == replaced_phase or (name == TRAINED_PAID_CLUES and view.phase == 2)
                if keep_free_choices and view.phase == 0:
                    use_trained = not any(1 <= action <= 3 and price == 0 for action, price in view.legal_prices.items())
                    if name == TRAINED_PAID_PURCHASE and paid_purchase_support is not None:
                        offered = {price for action, price in view.legal_prices.items() if 1 <= action <= 3}
                        use_trained = len(offered) == 1 and (view.round, next(iter(offered))) in paid_purchase_support
                        rush_checks["有录像样本的付费选购时点"] += use_trained
                selected = phase_learner(view) if use_trained else learner(view)
                if name in purchase_rankers:
                    initial = (normalized_purchase(view, learner, selected, mode=purchase_rank_base_order)
                               if purchase_rank_base_order is not None else selected)
                    alternative = purchase_rankers[name].choose(view, initial)
                    rush_checks["同价卡内容模型改选"] += alternative != selected
                    return alternative
                if purchase_order is not None:
                    alternative = normalized_purchase(view, learner, selected, mode=purchase_order,
                                                      keep_purchase_decision=name == SLOT_AVERAGED_REORDER)
                    if alternative != selected:
                        rush_checks["消除卡位后改选"] += 1
                        rush_checks["消除卡位后改变买或等"] += (alternative == PASS) != (selected == PASS)
                    return alternative
                if (free_strategy and view.phase == 0 and len(view.legal_prices) > 1
                        and all(price == 0 for price in view.legal_prices.values())):
                    alternative = phase_learner(view)
                    rush_checks["候选改变免费选购或等待次数"] += alternative != selected
                    rush_checks["由等待改为领取次数"] += selected == PASS and alternative != PASS
                    rush_checks["由领取改为等待次数"] += selected != PASS and alternative == PASS
                    return alternative
                if name in (TRAINED_FREE_ORDER, VALUE_FREE_ORDER):
                    def by_value(free_view):
                        confirmed = (*free_view.private_clues, *free_view.public_clues)
                        return max((slot for slot in free_view.legal_prices if slot != PASS),
                                   key=lambda slot: (late_clue_priority(free_view.cards[slot-1].rule, confirmed),
                                                     slot == selected))

                    def by_trained_order(free_view):
                        if free_weights is None:
                            return phase_learner(free_view)
                        incoming, bias, outgoing, output_bias = free_weights
                        scores = np.maximum(phase_learner.features(view) @ incoming + bias, 0) @ outgoing + output_bias
                        return max((slot for slot in free_view.legal_prices if slot != PASS),
                                   key=lambda slot: (scores[slot-1], slot == selected))

                    reordered = rerank_free_clue(view, selected, by_trained_order if name == TRAINED_FREE_ORDER else by_value)
                    rush_checks["改选另一张免费线索次数"] += reordered != selected
                    return reordered
                if name in (FINAL_FREE_CLUES, FINAL_TARGETED_CLUES) and view.phase == 0 and view.round == 4 and selected == PASS:
                    free = [action for action, amount in view.legal_prices.items() if 1 <= action <= 3 and amount == 0]
                    if free:
                        if name == FINAL_TARGETED_CLUES:
                            confirmed = (*view.private_clues, *view.public_clues)
                            priority, neg_slot = max((late_clue_priority(view.cards[slot-1].rule, confirmed), -slot)
                                                     for slot in free)
                            if not priority:
                                return PASS
                            rush_checks["第四轮按规则额外领取免费"] += 1
                            return -neg_slot
                        rush_checks["第四轮按规则额外领取免费"] += 1
                        return max(free, key=lambda action: (view.cards[action-1].rule.metric == "总价值",
                                     bool(view.cards[action-1].rule.metric or view.cards[action-1].rule.full_artwork),
                                     len(view.cards[action-1].rule.reveals), -action))
                return selected
            return choose_final(view, CURRENT if fixed_final_rules else name)

        def choose_final(view, name):
            price = view.legal_prices.get(FINAL)
            window = EARLY_FINAL_WINDOWS.get(name, LIVE_FINAL_WINDOW)
            if (price is None or view.timer_seconds <= 0
                    or restrict_final_bid and not 1 < view.timer_seconds <= window):
                return PASS
            cap = royal_current_cap if name == CURRENT and royal_current_cap is not None else royal_cap
            if cap is not None and name != ROYAL_INHERITED and price > cap:
                return PASS
            if name == ROYAL_LOWER_CAP and price > cap-step:
                return PASS
            if name in stress_models:
                return learner(view)
            width = calibrated_width if name in (WIDE_VALUES, WIDE_FIRST_GUARD) else 1.
            if release_check or spending_check or role_comparison or tail_check or risk_level_check or rival_cost_check:
                width = release_forecast_width
            if bid_size_check:
                width = bid_size_width
            if rush_wait_width is not None:
                width = rush_wait_width
            if own_rush_width is not None:
                width = own_rush_width
            values = (archived_forecasts[match_key]["forecast"] if name in (ARCHIVED_FORECAST, ARCHIVED_REACTIVE)
                      else terminal_values(view, width, ROYAL_EVIDENCE_EXPONENTS.get(name, .5)))
            if variant_name in GRADE_CONDITIONED_VARIANTS and len(values) > 1:
                following = any(event.action >= FINAL for event in view.own_actions)
                if variant_name != GRADE_CONDITIONED_FOLLOW or following:
                    grade_view = replace(view, estimate=grade_estimate(view.seat))
                    grade_values = terminal_values(grade_view, width)
                    values = grade_values if variant_name == GRADE_CONDITIONED_FINAL else values + grade_values
            grade_return = None
            if elite_grade_mode is not None and len(values) > 1:
                known = ((clue.scope, clue.metric, clue.number) for clue in (*view.public_clues, *view.private_clues))
                if conditional := elite_grade_prior.samples(known):
                    if elite_grade_mode in ("conditioned_return", "upside_return"):
                        grade_return = blend_grade_price(values, conditional, "conditioned", floor=view.revealed_price_floor)
                        if elite_grade_mode == "upside_return" and fmean(grade_return) <= fmean(values):
                            grade_return = None
                    else:
                        values = blend_grade_price(values, conditional, elite_grade_mode, floor=view.revealed_price_floor)
                    rush_checks["品质件数支持的报价判断"] += 1
            risk_values = guard_values = values
            if grade_return is not None:
                values = grade_return
            use_calibrated_width = False
            if ((calibrate_first_tail or calibrate_first_risk or calibrate_first_return) and len(values) > 1 and min(values) < max(values)
                    and not any(event.action >= FINAL for event in view.own_actions)):
                floor = sum(item.known_price or 0 for item in view.board)
                calibrated = first_quote_residual.forecast(values, floor, step, ())
                if calibrate_first_tail:
                    guard_values = calibrated
                    use_calibrated_width = direct_calibrated_tail
                if calibrate_first_risk:
                    risk_values = calibrated
                if calibrate_first_return:
                    values = calibrated
                rush_checks["首笔估值误差校准机会"] += 1
            cost = price + view.spent + decision_entry
            use_calibrated_tail = False
            if name in ROYAL_TAIL_CALIBRATION_OPTIONS:
                calibrated = calibrated_tail_values(view.board, view.private_clues, view.public_clues, values)
                if calibrated != values:
                    rush_checks["低端样本修正机会"] += 1
                    use_calibrated_tail = name in (ROYAL_CALIBRATED_TAIL, ROYAL_CALIBRATED_VALUE)
                    if name != ROYAL_CALIBRATED_RETURN:
                        risk_values = calibrated
                    if name in (ROYAL_CALIBRATED_VALUE, ROYAL_CALIBRATED_RETURN):
                        values = calibrated
            if name in (ROYAL_LAYOUT_TAIL, ROYAL_LAYOUT_FORECAST) and len(values) > 1:
                guard_values = layout_values(view.board, view.private_clues, view.public_clues, values)
                rush_checks["相似盘面校验报价机会"] += guard_values is not values
                if name == ROYAL_LAYOUT_FORECAST:
                    values = guard_values
                elif not passes_tail_guard(view, values, cost):
                    return PASS
            if name == ROYAL_ZERO_RISK_TAIL and len(values) > 1 and cost <= min(values):
                rush_checks["零风险报价复查次数"] += 1
                if not passes_tail_guard(view, terminal_values(view, width, 0.), cost):
                    rush_checks["零风险报价复查拦截"] += 1
                    return PASS
            if (name == EARLY_LOW_RISK_FIRST and view.timer_seconds > LIVE_FINAL_WINDOW
                    and not low_risk_early_first(view, values, cost)):
                return PASS
            prior_bid = any(event.action >= FINAL for event in view.own_actions)
            calibrating_first = name == CALIBRATED_FIRST_RISK_LIMIT and not prior_bid
            if calibrating_first:
                rush_checks["首笔风控检查次数"] += 1
            if use_calibrated_tail:
                if cost-worst_decile(risk_values) > terminal_tail_guard[1]*step:
                    return PASS
            elif not passes_tail_guard(view, guard_values, cost, use_calibrated_width=use_calibrated_width):
                if calibrating_first:
                    rush_checks["先被现用尾损保护挡住"] += 1
                return PASS
            if name in (ROYAL_WIDE_AT_CAP, ROYAL_STAY_AT_CAP) and price == cap:
                wide = terminal_values(view, width*1.5)
                if name == ROYAL_WIDE_AT_CAP and fmean(value < price+view.spent+decision_entry for value in wide) > .225:
                    return PASS
                if name == ROYAL_STAY_AT_CAP and view.cash-view.spent-price+worst_decile(wide) < royal_stay_check:
                    return PASS
            if (name in execution_profiles or name in alternate_roles or name in hazards or name in EARLY_FINAL_WINDOWS
                    or name in clue_withdrawal_models
                    or name in rush_confident_rounds or name in rush_probe_rounds
                    or name in ROYAL_STAY_VARIANTS or name in ROYAL_EVIDENCE_EXPONENTS
                    or name in ROYAL_TAIL_CALIBRATION_OPTIONS or name in (
                                                    CURRENT, TRAINED, TRAINED_WITHOUT_CLUE_HEAD,
                                                    CURRENT_WITH_TRAINED_CLUE_HEAD, TRAINED_PURCHASE, TRAINED_CLUE_AUCTION,
                                                    TRAINED_PAID_PURCHASE, TRAINED_PAID_CLUES,
                                                    TRAINED_FREE_ORDER, VALUE_FREE_ORDER, TRAINED_FREE_DECISION,
                                                    FREE_DECISION_WITHOUT_PAID_OUTLINES,
                                                    TRAINED_HALF_MARGIN, TRAINED_FULL_MARGIN, TRAINED_CONTESTED_MARGIN,
                                                    TRAINED_CONTESTED_HALF_MARGIN,
                                                    OLD_CLUE_AUCTION_LIMIT, NO_CLUE_PURCHASE_LIMIT,
                                                    NO_FIRST_RISK_LIMIT, CALIBRATED_FIRST_RISK_LIMIT,
                                                    SKIP_OUTLINE_PURCHASE, SKIP_OUTLINE_AUCTION,
                                                    TRAINED_VALUE_AUCTION, OUTLINE_AND_VALUE_AUCTION,
                                                    CALIBRATED, FIRST_GUARD, COMBINED, BUY_ONLY,
                                                    AUCTION_ONLY, FREE_ONLY, HALF_COST_HURDLE, COST_HURDLE,
                                                    WIDE_VALUES, WIDE_FIRST_GUARD, TAIL_ONE, TAIL_TWO,
                                                    REBID_TAIL_ONE, THIRD_BID_TAIL_ONE,
                                                    WAIT_FOR_RUSH, FINAL_FREE_CLUES, FINAL_TARGETED_CLUES,
                                                    RUSH_LEARNED,
                                                    FIRST_RISK_275, ALL_RISK_275, RISK_275_WITH_TAIL,
                                                    REBID_RISK_275, REBID_RISK_275_ONE_STEP, ROYAL_INHERITED,
                                                    VISIBLE_RIVAL_FEES, FITTED_RIVAL_FEES, ARCHIVED_FORECAST, ARCHIVED_REFERENCE,
                                                    REACTIVE_PEERS, ARCHIVED_REACTIVE, RECORDED_AUCTION_PANELS, RECOMBINED_AUCTION_PANELS,
                                                    ROYAL_LAYOUT_TAIL, ROYAL_LAYOUT_FORECAST, ROYAL_ZERO_RISK_TAIL,
                                                    CONDITIONAL_WIN_RISK, CONDITIONAL_AUCTION_RETURN,
                                                    CONDITIONAL_AUCTION_AMOUNT)):
                if name in (TAIL_ONE, TAIL_TWO):
                    limit = step if name == TAIL_ONE else 2 * step
                    if price + view.spent + decision_entry - worst_decile(values) > limit:
                        return PASS
                relaxed_bid = False
                if restrict_final_bid and (guard_first_bid and name not in (ROYAL_INHERITED, NO_FIRST_RISK_LIMIT)
                        or risk_level_check or prior_bid or name in (FIRST_GUARD, COMBINED, WIDE_FIRST_GUARD)):
                    cost = price + view.spent + decision_entry
                    evaluated_risk = (risk_values if (grade_return is not None or name in ROYAL_TAIL_CALIBRATION_OPTIONS
                                      or calibrate_first_risk or calibrate_first_return) else values)
                    risk = fmean(value < cost for value in evaluated_risk)
                    if name == CONDITIONAL_WIN_RISK and view.leader is not None:
                        clock = max(5, round(view.timer_seconds))
                        bidders = len({view.seat} | {event.seat for event in view.public_actions if event.action >= FINAL})
                        conditioned_risk = conditional_win_risk(values, cost, lambda value: quiet_probability(
                            match_key, round(1_000_000*price/max(1,value)), clock, bidders))
                        if (conditioned_risk <= .225) != (risk <= .225):
                            disposition = "放行" if conditioned_risk <= .225 else "拦截"
                            rush_checks[f"跟价条件新增{disposition}的决策"] += 1
                        risk = conditioned_risk
                    relaxed = (name in (ALL_RISK_275, RISK_275_WITH_TAIL)
                               or name == FIRST_RISK_275 and not prior_bid
                               or name in (REBID_RISK_275, REBID_RISK_275_ONE_STEP) and prior_bid)
                    loss_limit = .275 if relaxed else .225
                    if calibrating_first:
                        loss_limit = first_risk_limit
                        if (risk <= .225) != (risk <= loss_limit):
                            rush_checks["校准改变首笔风险放行"] += 1
                    if name == tighter_free_role and prior_bid:
                        loss_limit = role_free_rebid_limit
                    if risk > loss_limit:
                        return PASS
                    relaxed_bid = risk > .225
                    if relaxed_bid:
                        tail_limit = {RISK_275_WITH_TAIL: 2*step, REBID_RISK_275_ONE_STEP: step}.get(name)
                        if tail_limit is not None and cost - worst_decile(values) > tail_limit:
                            return PASS
                spending = RivalSpending()
                if name in (VISIBLE_RIVAL_FEES, FITTED_RIVAL_FEES):
                    spending = simulated_rival_spending(view, fitted_fee if name == FITTED_RIVAL_FEES else 0)
                if name in (CONDITIONAL_AUCTION_RETURN, CONDITIONAL_AUCTION_AMOUNT) and view.leader is not None:
                    current = price-step
                    active = {event.seat for event in view.public_actions if event.action >= FINAL}
                    clock = max(5, round(view.timer_seconds))
                    elapsed = view.seconds_since_offer or 0.
                    offered_before = round(view.timer_seconds+elapsed)
                    bidder_count = len(active | {view.seat})

                    def returns(offer):
                        return conditional_auction_returns(values, offer, current, rebate=rebate, rival_entry_fee=decision_entry,
                            quiet_bid=lambda value:quiet_probability(match_key, round(1_000_000*offer/max(1,value)),
                                                                     clock, bidder_count),
                            quiet_wait=lambda value:quiet_probability(match_key, round(1_000_000*current/max(1,value)),
                                                                      offered_before, len(active), elapsed, view.timer_seconds),
                            after_reply=lambda amount,value:rebate_after_reply(match_key, amount, value))

                    bid, wait = returns(price)
                    action, best = (FINAL, bid) if bid > wait else (PASS, wait)
                    rush_checks["联合收益终拍比较次数"] += 1
                    if name == CONDITIONAL_AUCTION_AMOUNT and view.timer_seconds >= 3:
                        for button in (FINAL+1, FINAL+2):
                            amount = view.legal_prices.get(button)
                            if amount is None or fmean(value < amount+view.spent+decision_entry for value in values) > .225:
                                continue
                            proposed, _ = returns(amount)
                            if proposed > best:
                                action, best = button, proposed
                        if action > FINAL:
                            label = "多加一档" if action == FINAL+1 else "大档加价"
                            rush_checks[f"联合收益建议{label}次数"] += 1
                else:
                    action = expected_policy(view, totals, rival_prices, step, rebate, decision_unsold, delays,
                                           entry_fee=decision_entry, window_seconds=window,
                                           reply_profiles=reply_profiles if name in (CALIBRATED, COMBINED) or name in hazards else None,
                                           price_forecast=values, own_reply_hazard=hazards.get(name), rival_spending=spending)
                tail_start = REBID_TAIL_STARTS.get(name)
                if (tail_start is not None and action >= FINAL
                        and sum(event.action >= FINAL for event in view.own_actions) >= tail_start):
                    cost = view.legal_prices[action] + view.spent + decision_entry
                    if cost - worst_decile(values) > step:
                        rush_checks["最差一成亏损超一档而未跟价"] += 1
                        return PASS
                if quote_forecasts is not None and action == FINAL:
                    all_in = price + view.spent + decision_entry
                    quote_forecasts.append({"报价":price, "报价前剩余秒":view.timer_seconds, "总费用":all_in,
                                            "报价前估值":forecast_quantiles(values),
                                            "中标亏损概率":round(fmean(value < all_in for value in values),4),
                                            "可见藏品":len(view.board)})
                if relaxed_bid and action == FINAL and risk_level_check:
                    rush_checks["放宽后实际提交跟价" if prior_bid else "放宽后实际提交首笔"] += 1
                return action
            if bid_size_check:
                state = planner_state(view, step)
                offers = {amount: action for action, amount in view.legal_prices.items() if action >= FINAL}
                allowed = tuple(offset for offset in planned_offsets[name] if price + offset in offers)
                replies = (lambda state:opponent(state, pooled=True)) if name == PLAN_POOLED_MINIMUM else opponent
                planner = AuctionPlanner(values, replies, opening=view.opening_price, step=step, wallet=view.cash,
                                         spent=view.spent, entry=decision_entry, rebate=rebate, unsold=decision_unsold,
                                         aggression=LIVE_PROFIT_AGGRESSION, depth=1, exposure_limit=.225,
                                         bid_offsets=allowed)
                plan = planner.plan(state)
                return offers[plan.bid_amount] if plan.submit else PASS
            plan = AuctionPlanner(values, lambda state:opponent(state, pooled=name == POOLED),
                                  opening=view.opening_price, step=step, wallet=view.cash, spent=view.spent,
                                  entry=entry, rebate=rebate, unsold=unsold, aggression=LIVE_PROFIT_AGGRESSION,
                                  exposure_limit=.225 if name == GUARDED else None)
            return FINAL if plan.plan(planner_state(view, step)).submit else PASS

        if name in (ANIMATED_QUOTE, ANIMATED_LEAD_PREFILL):
            def lead_safe(view, offer):
                if offer > min(royal_cap, view.cash):
                    return False
                view = replace(view, evidence=view.evidence + 1)
                samples = terminal_values(view, release_forecast_width)
                cost = offer + view.spent + decision_entry
                return fmean(value < cost for value in samples) <= .225 and passes_tail_guard(view, samples, cost)

            return animated_quote(choose, step, info["大额加价"], rush_checks, increment_seconds=animated_increment,
                                  lead_safe=lead_safe if name == ANIMATED_LEAD_PREFILL else None)
        if name in execution_profiles:
            return delay_bid(choose, execution_profiles[name], seed, rush_checks, quote_interval=quote_interval)
        return choose

    report = {}
    variants = (CURRENT, GUARDED) if iterative else (CURRENT, TRAINED, POOLED, PLANNER, JOINT, GUARDED)
    if reply_profiles is not None:
        variants = (CURRENT, CALIBRATED, FIRST_GUARD, COMBINED, GUARDED)
    if release_check:
        variants = (CURRENT, TRAINED)
        if execution_profiles:
            variants = (CURRENT, *execution_profiles)
        if archived_forecasts is not None:
            variants = (CURRENT, ARCHIVED_REFERENCE, ARCHIVED_FORECAST)
        if royal_opening_baseline:
            variants += (ROYAL_INHERITED,)
        if compare_clue_networks and weights[1][1] is not None:
            variants += (TRAINED_WITHOUT_CLUE_HEAD, CURRENT_WITH_TRAINED_CLUE_HEAD)
        if compare_clue_phases:
            variants += (TRAINED_PURCHASE, TRAINED_CLUE_AUCTION)
        if compare_paid_clues:
            variants += (TRAINED_PAID_PURCHASE, TRAINED_PAID_CLUES)
        if compare_free_clues:
            variants += (TRAINED_FREE_ORDER, VALUE_FREE_ORDER, TRAINED_FREE_DECISION)
            if compare_clue_content:
                variants += (FREE_DECISION_WITHOUT_PAID_OUTLINES,)
        if compare_clue_content:
            variants += (SKIP_OUTLINE_PURCHASE, SKIP_OUTLINE_AUCTION, TRAINED_VALUE_AUCTION, OUTLINE_AND_VALUE_AUCTION)
        if compare_candidate_cost:
            variants += (TRAINED_HALF_MARGIN, TRAINED_FULL_MARGIN)
            if compare_contested_clue_margin:
                variants += (TRAINED_CONTESTED_HALF_MARGIN, TRAINED_CONTESTED_MARGIN)
        if compare_constraints:
            variants = (CURRENT, OLD_CLUE_AUCTION_LIMIT, NO_CLUE_PURCHASE_LIMIT, EARLIER_FINAL_QUOTES, NO_FIRST_RISK_LIMIT)
        if early_peer_market is not None:
            variants = (CURRENT, *EARLY_FINAL_WINDOWS)
        if compare_auction_panels:
            variants = (CURRENT, RECORDED_AUCTION_PANELS, RECOMBINED_AUCTION_PANELS)
        if compare_rebid_tail:
            variants = (CURRENT, REBID_TAIL_ONE, THIRD_BID_TAIL_ONE)
        if clue_withdrawal_models:
            variants = (CURRENT, *clue_withdrawal_models)
        if compare_royal_reply_decision:
            variants = (CURRENT, CALIBRATED)
    if spending_check:
        variants = (CURRENT, BUY_ONLY, AUCTION_ONLY, FREE_ONLY)
        if weights[0][1] is not None:
            variants += (HALF_COST_HURDLE, COST_HURDLE)
    if role_comparison:
        variants = (CURRENT, *((FREE_ONLY,) if role_spending else ()), *alternate_roles)
    if calibrated_width is not None:
        variants = (CURRENT, TRAINED, FIRST_GUARD, WIDE_VALUES, WIDE_FIRST_GUARD, ZERO_SPEND)
    if bid_size_check:
        variants = (CURRENT, PLAN_MINIMUM, PLAN_POOLED_MINIMUM, PLAN_SMALL_RAISE, PLAN_LARGE_RAISE, ZERO_SPEND)
    if tail_check:
        variants = (CURRENT, TAIL_ONE, TAIL_TWO, ZERO_SPEND)
        if royal_stay_check is not None:
            variants = (CURRENT, *ROYAL_STAY_VARIANTS)
    if pace_profiles is not None:
        variants = (CURRENT, CALIBRATED, HAZARD_CLOCK, HAZARD_PACE, ZERO_SPEND)
    if low_spend_roles:
        variants = (CURRENT, FREE_ONLY, PELOIS_NORMAL, PELOIS_FREE_ONLY, ZERO_SPEND)
    if rush_wait_width is not None:
        variants = (CURRENT, WAIT_FOR_RUSH, FINAL_FREE_CLUES, FINAL_TARGETED_CLUES)
    if own_rush_width is not None:
        variants = (CURRENT, RUSH_LEARNED, RUSH_SECOND_CONFIDENT, RUSH_CONFIDENT, RUSH_PROBE,
                    RUSH_LATE_CONFIDENT, RUSH_LATE_PROBE)
        if rush_information_check:
            variants += (RUSH_SECOND_PROBE,)
    if risk_level_check:
        variants = (CURRENT, FIRST_RISK_275, ALL_RISK_275, RISK_275_WITH_TAIL, REBID_RISK_275, REBID_RISK_275_ONE_STEP)
    if rival_cost_check:
        variants = (CURRENT,) if DIRECT_EXECUTION in execution_profiles else (CURRENT, VISIBLE_RIVAL_FEES, FITTED_RIVAL_FEES)
        variants += tuple(execution_profiles)
        if archived_forecasts is not None:
            variants = (CURRENT, ARCHIVED_FORECAST)
        if focal_replies is not None:
            variants = (CURRENT, REACTIVE_PEERS)
        if archived_forecasts is not None and focal_replies is not None:
            variants += (ARCHIVED_FORECAST, ARCHIVED_REACTIVE)
    if quiet_risk_check:
        variants += (CONDITIONAL_WIN_RISK,)
    if conditional_return_check:
        variants += (CONDITIONAL_AUCTION_RETURN, CONDITIONAL_AUCTION_AMOUNT)
    if compare_evidence_width:
        variants = (CURRENT, *ROYAL_EVIDENCE_EXPONENTS)
    if royal_layout_history:
        variants = (CURRENT, ROYAL_LAYOUT_TAIL, ROYAL_LAYOUT_FORECAST, ROYAL_ZERO_RISK_TAIL)
    if royal_tail_offset is not None:
        variants = (CURRENT, *ROYAL_TAIL_CALIBRATION_OPTIONS)
    if wait_final_check:
        variants = (CURRENT, WAIT_FINAL)
    if first_risk_limit is not None:
        variants = (CURRENT, CALIBRATED_FIRST_RISK_LIMIT)
    if purchase_clock is not None:
        variants = (CURRENT, RECORDED_PURCHASE_CLOCK)
    if purchase_timings is not None:
        variants = (CURRENT, TIMED_PURCHASE, TIMED_PURCHASE_RECHECK)
    if paid_purchase_support is not None and TRAINED_PAID_PURCHASE not in variants:
        variants += (TRAINED_PAID_PURCHASE,)
    variants += tuple(stress_models)
    scenarios = [("常规对手" if not count else f"{count}名激进对手", count) for count in range(SEATS)]
    role_odds_by_scenario = {f"{role_spending}领先时·跟价赔率×{factor}":factor for factor in role_reply_odds}
    late_odds_by_scenario = {f"录像对手·五秒后跟价赔率×{factor:g}":factor for factor in late_reply_odds}
    reactive_scenarios = {REACTIVE_RECORDED_OPPONENTS, *role_odds_by_scenario, *late_odds_by_scenario}
    if recorded_market_traces:
        scenarios.insert(0, (ROYAL_RECORDED_OPPONENTS, 0))
        if (release_check or spending_check or bid_size_check or role_comparison or risk_level_check
                or own_rush_width is not None) and focal_replies is not None:
            scenarios[1:1] = [(name, 0) for name in (REACTIVE_RECORDED_OPPONENTS, *role_odds_by_scenario, *late_odds_by_scenario)]
        if early_peer_market is not None:
            scenarios.insert(2, (EARLY_RECORDED_OPPONENTS, 0))
            reactive_scenarios.add(EARLY_RECORDED_OPPONENTS)
        if value_replies is not None:
            scenarios.insert(1, (ROYAL_VALUE_REPLY_OPPONENTS, 0))
            reactive_scenarios.add(ROYAL_VALUE_REPLY_OPPONENTS)
        if recent_price_replies is not None:
            scenarios.insert(1, (RECENT_PRICE_REPLY_OPPONENTS, 0))
            reactive_scenarios.add(RECENT_PRICE_REPLY_OPPONENTS)
    if audit_recorded_clock:
        if not recorded_market_traces or focal_replies is None:
            raise ValueError("终拍录像时点复核需要实录报价和我方领先后的跟价模型")
        variants = (CURRENT,)
        scenarios = [(label, 0) for label in (ROYAL_RECORDED_OPPONENTS, REACTIVE_RECORDED_OPPONENTS,
                                               ALIGNED_RECORDED_OPPONENTS, ALIGNED_REACTIVE_OPPONENTS, "常规对手")]
        reactive_scenarios.add(ALIGNED_REACTIVE_OPPONENTS)
    if focal_ratio_replies is not None:
        variants = (CURRENT,)
        scenarios = [(label, 0) for label in (REACTIVE_RECORDED_OPPONENTS, FOCAL_RATIO_REPLY_OPPONENTS,
                                               FOCAL_BLENDED_REPLY_OPPONENTS)]
        reactive_scenarios.update((FOCAL_RATIO_REPLY_OPPONENTS, FOCAL_BLENDED_REPLY_OPPONENTS))
    rank_history = defaultdict(list)
    if rush_market_plans is not None:
        if not recorded_market_traces or focal_replies is None or not rush_market_plans:
            raise ValueError("抢拍与终拍须有同一录像的席位、抢拍阶段和可核实报价")
        for tape, (pattern, rusher) in rush_market_plans.items():
            if rusher is not None:
                rank = rival_price_order(tape).index(rusher)
                rank_history[pattern].append(rank)
                rank_history[None].append(rank)
        if not rank_history[None]:
            raise ValueError("没有可核实的抢拍者终拍排名")
        variants = (CURRENT,)
        scenarios = [(label, 0) for label in (REACTIVE_RECORDED_OPPONENTS, LINKED_RUSH_OPPONENTS, RANKED_RUSH_OPPONENTS)]
        reactive_scenarios.update((LINKED_RUSH_OPPONENTS, RANKED_RUSH_OPPONENTS))
    if (purchase_slot_ablation or purchase_rankers or evidence_alignment or first_quote_residual is not None
            or grade_conditioned_final or animated_increment is not None or elite_grade_prior is not None):
        slot_variants = tuple(PURCHASE_ORDER_MODES) if purchase_slot_ablation else ()
        evidence_variants = tuple(EVIDENCE_ALIGNMENT_PHASES) if evidence_alignment else ()
        residual_variants = tuple(FIRST_QUOTE_RESIDUAL_USES) if first_quote_residual is not None else ()
        grade_variants = GRADE_CONDITIONED_VARIANTS if grade_conditioned_final else ()
        elite_variants = tuple(ELITE_GRADE_COUNTS) if elite_grade_prior is not None else ()
        joint_variants = tuple(JOINT_ELITE_MODES) if elite_variants and purchase_slot_ablation else ()
        execution_variants = (ANIMATED_QUOTE, ANIMATED_LEAD_PREFILL) if animated_increment is not None else ()
        variants = (CURRENT, *slot_variants, *purchase_rankers, *evidence_variants, *residual_variants,
                    *grade_variants, *execution_variants, *elite_variants, *joint_variants)
        if purchase_recorded_only:
            scenarios = [(label,count) for label,count in scenarios if label == ROYAL_RECORDED_OPPONENTS
                         or label in reactive_scenarios]
            if not scenarios:
                raise ValueError("选购隔离验收需要可核实的录像对手")
    market_audit = defaultdict(list)
    for scenario, count in scenarios:
        uses_recorded_tape = scenario in (ROYAL_RECORDED_OPPONENTS, ALIGNED_RECORDED_OPPONENTS) or scenario in reactive_scenarios
        align_reply_clock = uses_recorded_tape and (replay_observed_clock or scenario in (
            ALIGNED_RECORDED_OPPONENTS, ALIGNED_REACTIVE_OPPONENTS))
        all_results = defaultdict(list)
        paired = defaultdict(list)
        paired_pace = []
        phase_interactions = []
        paired_tail = defaultdict(list)
        release_tail_by_box = defaultdict(list)
        release_cash_by_policy = defaultdict(Counter)
        paired_exit = defaultdict(list)
        spending_by_box = defaultdict(list)
        auction_contents = defaultdict(lambda: defaultdict(Counter))
        paired_against_zero = defaultdict(list)
        paired_against_free = defaultdict(list)
        paired_low_spend = []
        paired_final_free = defaultdict(list)
        paired_bid_amount = defaultdict(list)
        paired_roles = defaultdict(list)
        paired_role_tails = defaultdict(list)
        worst_role_round = {}
        counts = defaultdict(Counter)
        own_rush_results = defaultdict(list)
        rush_information_rows = defaultdict(list)
        if rush_wait_width is not None:
            for name in variants:
                counts[name].update(dict.fromkeys(("对手在选购阶段抢拍的局", "对手抢拍后获取的免费线索",
                                                  "对手抢拍后付费购买次数", "第四轮获取的免费线索"), 0))
        for index, profile in enumerate(test):
            if archived_forecasts is not None and profile.id not in archived_forecasts:
                continue
            same_box = defaultdict(list)
            release_accounts = defaultdict(list)
            same_exit = defaultdict(list)
            recorded_panels = (held_auction_panels or {}).get(profile.id, {})
            actual_menu = (held_purchase_panels or {}).get(profile.id, {})
            applicable_patterns = patterns if own_rush_profiles is None else own_rush_profiles[profile.id]
            nearby_traces = (markets_near_value(profile.value, recorded_market_values, recorded_market_traces)
                             if recorded_market_values and uses_recorded_tape
                             else recorded_market_traces)
            if recent_peer_markets is not None and uses_recorded_tape:
                recent = recent_peer_markets[profile.id]
                nearby_traces = markets_near_value(profile.value, tuple(item[1] for item in recent), tuple(item[2] for item in recent))
            for replay in range(repeat):
                focus = replay % SEATS
                seed = 22041+index*52673+replay
                world = make(profile, seed, recorded=True)
                if world is None:
                    continue
                if recorded_panels:
                    world.use_observed_auction_panels(recorded_panels)
                if actual_menu:
                    world.use_observed_purchase_panels(focus, actual_menu)
                world.clue_auction_seconds = observed_clue_auction_clock
                world.clue_auction_wait_until_deadline = clue_auction_replay is not None
                if ZERO_SPEND in variants and info["场次"] == "大众场":
                    world.entry_fee = decision_entry
                    world.rules = replace(world.rules, unsold_penalty=decision_unsold)
                # Royal opponents' observed offers can exceed the focal bankroll; keep the room prior for them.
                wallet_rng = Random(seed ^ 782030)
                world.wallets = tuple((royal_focal_wallet or profile.own_opening_wallet or wallet) if seat == focus else
                                      wallet_rng.choice(recorded_wallets) if recorded_wallets and royal_cap is None else wallet
                                      for seat, wallet in enumerate(world.wallets))
                traces = nearby_traces if uses_recorded_tape else ordinary_market_traces
                market_rng = Random(seed ^ 41609)
                recorded_rusher = None
                if scenario == LINKED_RUSH_OPPONENTS and traces:
                    planned_rush = draw_rush_pattern(applicable_patterns, Random(seed ^ 27))
                    target_market, recorded_rusher, matched_rush = choose_rush_market(
                        traces, rush_market_plans, planned_rush, market_rng)
                    counts[CURRENT]["配到同类抢拍录像"] += matched_rush
                else:
                    captured_market = (held_peer_markets or {}).get(profile.id) if uses_recorded_tape else None
                    target_market = captured_market or (market_rng.choice(traces) if count == 0 and traces else None)
                    if scenario == RANKED_RUSH_OPPONENTS and target_market is not None:
                        planned_rush = draw_rush_pattern(applicable_patterns, Random(seed ^ 27))
                        recorded_rusher = rank_rush_seat(target_market, planned_rush, rush_market_plans,
                                                         rank_history, Random(seed ^ 62023))
                tick = .125 if animated_increment is not None else (.25 if target_market is not None else .75)
                world.final_timing = (30., 5., tick)
                rivals_for_clues = prepare_clue_competition(world, clue_windows, focus, seed,
                                                           highest_cap_multiplier=clue_pressure,
                                                           content_windows=content_clue_windows)
                rivals, assigned = opponents(seed, focus, applicable_patterns, limit, encoder.coin_scale, extreme_count=count,
                                             step=step, jump_rate=jump_rate, starts=rival_start_times,
                                             delays=rival_reply_times, market_trace=target_market,
                                             preserve_market_reply=target_market is not None, clue_competition=rivals_for_clues,
                                             preserve_market_prices=preserve_market_prices,
                                             market_rotation_slack=world.final_timing[2]*SEATS if align_reply_clock else None,
                                             recorded_rusher=recorded_rusher)
                observed_roles = (rosters or {}).get(profile.id, (None,)*SEATS)
                role_by_seat = iter(observed_roles[1:])
                roles = tuple(skills if seat == focus else ROLES.get(next(role_by_seat), RoleSkills())
                              for seat in range(SEATS))
                quote_paths = {}
                clue_fees = {}
                rush_results = {}
                before_final = None
                purchase_baseline = None
                for name in variants:
                    marks = counts[name]
                    choices_before = marks["同价卡内容模型改选"] + marks["消除卡位后改选"]
                    quote_forecasts = [] if scenario in role_odds_by_scenario and name in alternate_roles else None
                    reacts = count == 0 and (name in (REACTIVE_PEERS, ARCHIVED_REACTIVE) or scenario in reactive_scenarios)
                    reply_odds = role_odds_by_scenario.get(scenario, 1.) if name in alternate_roles else 1.
                    early_market = early_peer_market if scenario == EARLY_RECORDED_OPPONENTS else None
                    conditioned = scenario in (ROYAL_VALUE_REPLY_OPPONENTS, FOCAL_RATIO_REPLY_OPPONENTS)
                    if scenario == FOCAL_RATIO_REPLY_OPPONENTS:
                        reply_model = focal_ratio_replies
                    elif scenario == FOCAL_BLENDED_REPLY_OPPONENTS:
                        reply_model = (BlendedReplyProfile(focal_replies[0], focal_ratio_replies[0], profile.value),
                                       focal_replies[1])
                    elif scenario == ROYAL_VALUE_REPLY_OPPONENTS:
                        reply_model = value_replies[profile.id]
                    elif scenario == RECENT_PRICE_REPLY_OPPONENTS:
                        reply_model = recent_price_replies[profile.id]
                    else:
                        reply_model = focal_replies

                    @lru_cache(maxsize=SEATS)
                    def grade_estimate(seat):
                        return branch.players[seat].book.estimate(branch.mean, branch.prior, item_baseline_by_grade=True)[0]

                    def build_team(team_counts, forecasts=None):
                        focal = build(name, seed, team_counts, SEATS*world.final_timing[2], profile.id, forecasts,
                                      grade_estimate=grade_estimate)
                        peers = (react_to_focal_quotes(rivals, focus, *reply_model, seed, team_counts,
                                                      reply_odds=reply_odds, late_reply_odds=late_odds_by_scenario.get(scenario, 1.),
                                                      bid_step=step if preserve_market_prices else None, early_market=early_market,
                                                      reference_box_value=profile.value if conditioned else None)
                                 if reacts else rivals)
                        return tuple(focal if seat == focus else peers[seat] for seat in range(SEATS))

                    match_roles = roles
                    if name in alternate_roles:
                        match_roles = (*roles[:focus], alternate_roles[name], *roles[focus+1:])
                    wait = (name in (WAIT_FOR_RUSH, FINAL_FREE_CLUES, FINAL_TARGETED_CLUES)
                            or (release_check or bid_size_check or spending_check or role_comparison or tail_check or own_rush_width is not None
                                or risk_level_check or rival_cost_check)
                            and info["场次"] in ("新贵场", "富豪场"))
                    branch = world.replay(roles=match_roles, purchase_waiters=frozenset((focus,)) if wait else None,
                                          recorded_auction_panels=name == RECORDED_AUCTION_PANELS,
                                          recombine_auction_panels=name == RECOMBINED_AUCTION_PANELS)
                    if name in (TIMED_PURCHASE, TIMED_PURCHASE_RECHECK):
                        branch.purchase_timing = {(focus, turn): Random(seed ^ (81319 + turn)).choice(samples)
                                                  for turn, samples in purchase_timings.items()}
                        branch.purchase_rechecks = name == TIMED_PURCHASE_RECHECK
                    policies = build_team(counts[name], quote_forecasts)
                    audit_round = (audit_recorded_clock or rush_market_plans is not None or focal_ratio_replies is not None
                                   or (release_check and archived_forecasts is not None)
                                   or rival_cost_check and (name in execution_profiles or name in
                                   (CURRENT, ARCHIVED_FORECAST, REACTIVE_PEERS, ARCHIVED_REACTIVE)))
                    visible_quotes = {}
                    first_offer_window = None

                    def save_quote(view, turn):
                        nonlocal first_offer_window
                        if view.seat == focus and FINAL in view.legal_prices:
                            visible_quotes[turn.elapsed] = (view.estimate, view.evidence)
                            if (first_offer_window is None and 3 <= view.timer_seconds <= 10
                                    and not any(event.action >= FINAL for event in view.own_actions)):
                                reference = archived_forecasts[profile.id] if name == ARCHIVED_REFERENCE else None
                                samples = (archived_forecasts[profile.id]["forecast"]
                                           if name in (ARCHIVED_FORECAST, ARCHIVED_REACTIVE)
                                           else price_forecast(view, release_forecast_width, reference=reference))
                                cost = view.legal_prices[FINAL]+view.spent+decision_entry
                                first_offer_window = {"总费用":cost, "估值":forecast_quantiles(samples),
                                                      "估值均值":round(fmean(samples)), "剩余秒":round(view.timer_seconds,3),
                                                      "亏损概率":round(fmean(value < cost for value in samples),4)}

                    if rush_information_check and name in rush_information_names:
                        round_, order = branch.play_clue_rounds(policies)
                        early = branch.branch_final() if branch.rush_seat == focus else None
                        branch.final(round_, order, policies)
                        result = branch.settle(round_, order)
                        if early is not None:
                            effects = information_effects(early, rush_results[CURRENT][0], result, round_, order, focus,
                                                          lambda: build_team(Counter()))
                            rush_information_rows[name].append({"盘面": profile.id, **effects})
                    else:
                        result = branch.run(policies, observe_final=save_quote if audit_round else None)
                    if purchase_slot_ablation or purchase_rankers:
                        if name == CURRENT:
                            purchase_baseline = result
                        elif (name not in EVIDENCE_ALIGNMENT_PHASES and name not in ELITE_GRADE_COUNTS and name not in JOINT_ELITE_MODES
                              and choices_before == marks["同价卡内容模型改选"] + marks["消除卡位后改选"]):
                            if result != purchase_baseline:
                                raise RuntimeError(f"未改变选购动作却改变了整局：{profile.id}，{seed}，{name}")
                            marks["未改选且整局完全一致"] += 1
                    if own_rush_width is not None:
                        rush_results[name] = branch, result
                    if risk_level_check or rush_wait_width is not None or rival_cost_check:
                        quote_paths[name] = tuple(event.price for event in result.actions if event.seat == focus and event.action >= FINAL)
                    net = result.profit[focus]
                    same_box[name].append(net)
                    all_results[name].append(net)
                    if profit_samples is not None:
                        profit_samples[scenario].append((profile.id, seed, name, net))
                    if ((evidence_alignment or first_quote_residual is not None or grade_conditioned_final
                         or animated_increment is not None or elite_grade_prior is not None)
                            and (name == CURRENT or name in FIRST_QUOTE_RESIDUAL_USES or name in GRADE_CONDITIONED_VARIANTS
                                 or name in (ANIMATED_QUOTE, ANIMATED_LEAD_PREFILL)
                                 or name in ELITE_GRADE_COUNTS or EVIDENCE_ALIGNMENT_PHASES.get(name) == (3,))):
                        before = tuple(event for event in result.actions if event.phase != 3)
                        if name == CURRENT:
                            before_final = before
                        elif before != before_final:
                            raise RuntimeError("仅调整终拍证据的对照改变了终拍前的动作")
                        else:
                            counts[name]["终拍前操作完全一致"] += 1
                    if wait_final_check or first_risk_limit is not None or compare_royal_reply_decision or (
                            release_check and (execution_profiles or archived_forecasts is not None)):
                        preauction = tuple(event for event in result.actions if event.phase != 3)
                        if name == CURRENT:
                            before_final = preauction
                        elif preauction != before_final:
                            raise RuntimeError("终拍策略对照改变了终拍以前的操作")
                    if wait_final_check:
                        gross, refund, unsold_fee = final_cashflow(branch, result, focus)
                        cashflow = counts[name]
                        cashflow["中标毛差合计"] += gross
                        cashflow["对手成交补偿合计"] += refund
                        cashflow["流拍罚金合计"] += unsold_fee
                        cashflow["我方终拍出价局"] += any(event.seat == focus and event.action >= FINAL
                                                          for event in result.actions)
                    if royal_stay_check is not None:
                        leaves = branch.wallets[focus]+net < royal_stay_check
                        same_exit[name].append(leaves)
                        counts[name]["跌破留场余额局数"] += leaves
                        counts[name]["中标且跌破留场余额局数"] += leaves and result.leader == focus
                        counts[name]["我方报到原上限局数"] += any(event.seat == focus and event.action >= FINAL
                            and event.price == royal_cap for event in result.actions)
                        charges = result.fees[focus]+branch.entry_fee
                        counts[name]["入场及实付合计"] += charges
                        if result.leader == focus:
                            counts[name]["中标价差合计"] += branch.board.total-result.final_price
                        elif result.leader is not None:
                            counts[name]["他席补偿合计"] += net+charges
                        else:
                            counts[name]["流拍罚金合计"] -= net+charges
                    if quote_forecasts is not None and (name not in worst_role_round or net < worst_role_round[name]["净收益"]):
                        worst_role_round[name] = {
                            "盘面":profile.id, "随机种子":seed, "我方席位":focus+1,
                            "净收益":net, "同局现用策略净收益":same_box[CURRENT][-1],
                            "盘面结算价值":branch.board.total, "是否中标":result.leader == focus,
                            "成交价":result.final_price, "我方入场费用":branch.entry_fee, "其余付费":result.fees[focus],
                            "我方逐笔估值":quote_forecasts,
                            "终拍实报":[{"席位":event.seat+1, "报价":event.price, "用时秒":event.final_seconds}
                                      for event in result.actions if event.action >= FINAL]}
                    if rival_cost_check:
                        counts[name]["最高报价合计"] += result.final_price
                        counts[name]["最高报价高于箱价"] += result.final_price > branch.board.total
                        if result.leader is not None and result.leader != focus:
                            counts[name]["未中标补偿合计"] += net+result.fees[focus]+branch.entry_fee
                    if audit_round:
                        final_quotes = [event for event in result.actions if event.action >= FINAL]
                        own_quotes = [event for event in final_quotes if event.seat == focus]
                        first_bid = own_quotes[0] if own_quotes else None
                        valuation = visible_quotes.get(first_bid.final_seconds) if first_bid else None
                        gross, refund, no_sale_fee = final_cashflow(branch, result, focus)
                        reconciled = gross+refund-result.fees[focus]-branch.entry_fee-no_sale_fee
                        if net != reconciled:
                            raise RuntimeError("终拍收支分解与模拟结算不符")
                        market_audit[scenario].append({"盘面":profile.id, "随机种子":seed, "策略":name,
                            "箱价":branch.board.total, "成交价":result.final_price, "本席中标":result.leader == focus,
                            "首次出价":first_bid.price if first_bid else None,
                            "终拍报价数":len(final_quotes), "本人报价数":len(own_quotes),
                            "终拍参与人数":len({event.seat for event in final_quotes}),
                            "大跳价":has_large_bid_jump(final_quotes, opening, step, branch.rules.jump),
                            "首次出价前估值":round(valuation[0]) if valuation is not None else None,
                            "首次出价前信息量":round(valuation[1],3) if valuation is not None else None,
                            "首次可报价窗口":first_offer_window,
                            "中标毛差":gross, "入场费":branch.entry_fee, "线索与抢拍实付":result.fees[focus],
                            "未中标补偿":refund, "流拍罚金":no_sale_fee, "净收益":net})
                        if focal_ratio_replies is not None:
                            market_audit[scenario][-1]["本人领先报价轨迹"] = [
                                {"报价":offer.price, "提交时点":offer.final_seconds,
                                 "跟价用时":round(next_offer.final_seconds-offer.final_seconds, 3) if next_offer else None}
                                for offer, next_offer in zip(final_quotes, final_quotes[1:]+[None], strict=True)
                                if offer.seat == focus]
                        if rush_market_plans is not None:
                            opponent_rush = branch.rush_seat not in (None, focus)
                            item = market_audit[scenario][-1]
                            item["对手提前竞拍"] = opponent_rush
                            if opponent_rush:
                                active_seats = {event.seat for event in final_quotes}
                                other_rivals = {seat for seat in range(SEATS) if seat not in (branch.rush_seat, focus)}
                                item.update({"抢拍者终拍报价":branch.rush_seat in active_seats,
                                             "抢拍者中标":result.leader == branch.rush_seat,
                                             "同桌其余两位对手终拍报价率":len(other_rivals & active_seats)/len(other_rivals),
                                             "同桌其余两位对手中标率":(result.leader in other_rivals)/len(other_rivals)})
                    counts[name]["提前竞拍局"] += any(event.action == RUSH for event in result.actions)
                    if rush_wait_width is not None:
                        counts[name]["第四轮获取的免费线索"] += sum(event.seat == focus and event.phase == 0
                                and event.round == 4 and 1 <= event.action <= 3 and event.price == 0 for event in result.actions)
                        rush_index = next((i for i,event in enumerate(result.actions)
                                           if event.action == RUSH and event.phase == 0 and event.seat != focus), None)
                        if rush_index is not None:
                            counts[name]["对手在选购阶段抢拍的局"] += 1
                            purchased = [event for event in result.actions[rush_index+1:]
                                         if event.seat == focus and event.phase == 0 and 1 <= event.action <= 3]
                            counts[name]["对手抢拍后获取的免费线索"] += sum(event.price == 0 for event in purchased)
                            counts[name]["对手抢拍后付费购买次数"] += sum(event.price > 0 for event in purchased)
                    counts[name]["终拍跳价局"] += has_large_bid_jump(result.actions, opening, step, branch.rules.jump)
                    if observed_clue_competition or release_check:
                        expensive = [event for event in result.actions if event.phase == 2 and 4 <= event.action <= 6
                                     and event.price > 5*branch.auction[event.round-1][event.action-4][0].price]
                        counts[name]["竞价线索出现超过五倍报价的局"] += bool(expensive)
                        counts[name]["我方实际提交超过五倍线索竞价的局"] += any(event.seat == focus for event in expensive)
                    if bid_size_check:
                        own_quotes = [event for event in result.actions if event.seat == focus and event.action >= FINAL]
                        for action, key in ((FINAL, "本方最低报价次数"), (FINAL+1, "本方多加一档次数"),
                                            (FINAL+2, "本方大档加价次数")):
                            counts[name][key] += sum(offer.action == action for offer in own_quotes)
                    if spending_check or low_spend_roles or release_check or role_comparison:
                        personal = [event for event in result.actions if event.seat == focus]
                        if early_peer_market is not None:
                            first = next((event for event in personal if event.action >= FINAL), None)
                            counts[name]["到常规时段之前提交首笔的局数"] += (
                                first is not None and first.final_seconds is not None
                                and first.final_seconds < FINAL_SECONDS - LIVE_FINAL_WINDOW)
                        direct = sum(event.price for event in personal if event.phase == 0 and 1 <= event.action <= 3)
                        rushed = sum(event.price for event in personal if event.action == RUSH)
                        counts[name]["购买线索扣款"] += direct
                        counts[name]["竞价线索扣款"] += result.fees[focus]-direct-rushed
                        if spending_check or release_check or role_comparison:
                            counts[name]["线索实际付费局"] += result.fees[focus] > rushed
                        if spending_check or release_check:
                            quote_paths[name] = tuple(event.price for event in personal if event.action >= FINAL)
                        if release_check or role_comparison:
                            counts[name]["确认免费线索次数"] += sum(
                                event.phase == 0 and 1 <= event.action <= 3 and event.price == 0 for event in personal)
                        if release_check:
                            clue_fees[name] = result.fees[focus]-rushed
                            cash = release_cashflow(branch, result, focus, direct, rushed)
                            release_accounts[name].append(cash)
                            release_cash_by_policy[name].update(cash)
                            counts[name]["箱价合计"] += branch.board.total
                            if result.leader is not None:
                                counts[name]["成交总成本合计"] += (
                                    result.final_price + result.fees[result.leader] + branch.entry_fee)
                            auction_spend = record_clue_auction_content(branch, result, focus, auction_contents[name])
                            if auction_spend != result.fees[focus]-direct-rushed:
                                raise RuntimeError("线索竞价分项与模拟成交扣款不符")
                            if compare_clue_paths:
                                counts[name]["付费选购线索次数"] += sum(event.phase == 0 and 1 <= event.action <= 3
                                                                      and event.price > 0 for event in personal)
                                counts[name]["提交线索竞价次数"] += sum(event.phase == 2 and 4 <= event.action <= 6
                                                                      for event in personal)
                    for seat, style in assigned.items():
                        counts[name][f"设置{style}席次"] += 1
                        if style == "抢拍后停手":
                            counts[name]["实际抢拍后未再报价"] += any(event.seat == seat and event.action == RUSH
                                 for event in result.actions) and not any(event.seat == seat and event.action >= FINAL
                                                                         for event in result.actions)
                    counts[name]["中标"] += result.leader == focus
                if spending_check:
                    baseline_quotes = quote_paths[FREE_ONLY]
                    for name, quotes in quote_paths.items():
                        counts[name]["相对只免费终拍报价不同"] += quotes != baseline_quotes
                        counts[name]["相对只免费首笔报价不同"] += quotes[:1] != baseline_quotes[:1]
                        counts[name]["只免费时放弃而本策略报价"] += bool(quotes and not baseline_quotes)
                        counts[name]["只免费时报价而本策略放弃"] += bool(baseline_quotes and not quotes)
                if risk_level_check or rival_cost_check:
                    for name, quotes in quote_paths.items():
                        counts[name]["出现不同的实际报价序列"] += quotes != quote_paths[CURRENT]
                if rush_wait_width is not None:
                    for name, quotes in quote_paths.items():
                        base_quotes = quote_paths[WAIT_FOR_RUSH]
                        counts[name]["相对仅等待抢拍首笔报价不同"] += quotes[:1] != base_quotes[:1]
                        counts[name]["相对仅等待抢拍终拍报价不同"] += quotes != base_quotes
                if release_check:
                    for name, quotes in quote_paths.items():
                        counts[name]["出现不同的实际报价序列"] += quotes != quote_paths[CURRENT]
                        counts[name]["相对现用线索费用变化"] += clue_fees[name]-clue_fees[CURRENT]
                        if compare_clue_paths:
                            counts[name]["出现不同的首笔报价"] += quotes[:1] != quote_paths[CURRENT][:1]
                            counts[name]["现用报价、本策略等候"] += bool(quote_paths[CURRENT] and not quotes)
                            counts[name]["现用等候、本策略报价"] += bool(quotes and not quote_paths[CURRENT])
                if own_rush_width is not None:
                    original, baseline = rush_results[CURRENT]
                    for name, (branch, outcome) in rush_results.items():
                        early = next((e for e in outcome.actions if e.seat == focus and e.action == RUSH), None)
                        if early is None:
                            if outcome.profit[focus] != baseline.profit[focus]:
                                raise RuntimeError("未发起抢拍的分支与原策略走出不同结算")
                            continue
                        denied = [len(before.private)-len(after.private)
                                  for before, after in zip(original.players, branch.players, strict=True)]
                        gross, refund, no_sale_fee = final_cashflow(branch, outcome, focus)
                        base_gross, base_refund, base_no_sale_fee = final_cashflow(original, baseline, focus)
                        own_rush_results[name].append({"净增量":outcome.profit[focus]-baseline.profit[focus],
                                                       "抢拍时点":f"第{early.round}轮{STAGES[early.phase]}", "抢拍费":early.price,
                                                       "中标价差增量":gross-base_gross, "未中标补偿增量":refund-base_refund,
                                                       "线索费节省":baseline.fees[focus]-outcome.fees[focus]+early.price,
                                                       "流拍扣款节省":base_no_sale_fee-no_sale_fee,
                                                       "对手少获私有线索":sum(denied)-denied[focus],
                                                       "自身少获私有线索":denied[focus],
                                                       "少获公共线索":len(original.public_clues)-len(branch.public_clues),
                                                       "抢拍后中标":outcome.leader == focus})
            for name in variants:
                if same_box[name]:
                    paired[name].append(fmean(a-b for a,b in zip(same_box[name], same_box[CURRENT], strict=True)))
                    paired_tail[name].append(worst_decile(same_box[name]) - worst_decile(same_box[CURRENT]))
                    if release_check:
                        release_tail_by_box[name].append(release_tail_cashflows(release_accounts[CURRENT], release_accounts[name]))
                    if royal_stay_check is not None:
                        paired_exit[name].append(100*fmean(a-b for a,b in zip(same_exit[name],same_exit[CURRENT],strict=True)))
                    if ZERO_SPEND in variants:
                        paired_against_zero[name].append(fmean(
                            a-b for a,b in zip(same_box[name], same_box[ZERO_SPEND], strict=True)))
                    if spending_check:
                        paired_against_free[name].append(fmean(
                            a-b for a,b in zip(same_box[name], same_box[FREE_ONLY], strict=True)))
                        spending_by_box[name].append(
                            {"盘面": profile.id, "配对局": len(same_box[name]), "每局净收益": round(fmean(same_box[name])),
                             "相对现用每局净增量": round(paired[name][-1]),
                             "相对只免费每局净增量": round(paired_against_free[name][-1])})
                    if bid_size_check:
                        paired_bid_amount[name].append(fmean(
                            a-b for a,b in zip(same_box[name], same_box[PLAN_MINIMUM], strict=True)))
            for comparison, (variant, control) in role_pairings.items():
                if same_box[variant] and same_box[control]:
                    paired_roles[comparison].append(fmean(
                        a-b for a,b in zip(same_box[variant], same_box[control], strict=True)))
                    paired_role_tails[comparison].append(worst_decile(same_box[variant])-worst_decile(same_box[control]))
            if pace_profiles is not None and same_box[HAZARD_PACE]:
                paired_pace.append(fmean(a-b for a,b in zip(same_box[HAZARD_PACE], same_box[HAZARD_CLOCK], strict=True)))
            if low_spend_roles and same_box[PELOIS_FREE_ONLY]:
                paired_low_spend.append(fmean(a-b for a,b in zip(same_box[PELOIS_FREE_ONLY], same_box[FREE_ONLY], strict=True)))
            if compare_clue_phases and same_box[TRAINED]:
                phase_interactions.append(fmean(all_new + base - buy - auction for all_new, base, buy, auction in zip(
                    same_box[TRAINED], same_box[CURRENT], same_box[TRAINED_PURCHASE], same_box[TRAINED_CLUE_AUCTION], strict=True)))
            if rush_wait_width is not None:
                for name in (FINAL_FREE_CLUES, FINAL_TARGETED_CLUES):
                    if same_box[name]:
                        delta = fmean(a-b for a,b in zip(same_box[name], same_box[WAIT_FOR_RUSH], strict=True))
                        paired_final_free[name].append((profile.id, delta))
        report[scenario] = {}
        for name in variants:
            values = all_results[name]
            if not values:
                continue
            report[scenario][name] = {"配对局":len(values), "独立盘面":len(paired[name]), "每局净收益":round(fmean(values)),
                                      "相对现用每局净增量":round(fmean(paired[name])),
                                      "按独立盘面重采样95%区间":paired_interval(paired[name]),
                                      "亏损率":round(fmean(value < 0 for value in values),4),
                                      "最大单局净收益":round(max(values)),
                                      "最大单局亏损":round(max(0, -min(values))),
                                      "最差10%平均净收益":round(worst_decile(values)),
                                      "相对现用逐盘最差一成差额":round(fmean(paired_tail[name])),
                                      "逐盘最差一成差额95%区间":paired_interval(paired_tail[name]),
                                      **counts[name]}
            if name in worst_role_round:
                report[scenario][name]["最差单局复盘"] = worst_role_round[name]
            if name == TIMED_PURCHASE_RECHECK:
                differences = [a-b for a,b in zip(paired[name], paired[TIMED_PURCHASE], strict=True)]
                report[scenario][name]["相对只校准选购时钟的每局净增量"] = round(fmean(differences), 2)
                report[scenario][name]["相对只校准选购时钟的配对95%区间"] = paired_interval(differences)
            if royal_stay_check is not None:
                report[scenario][name]["跌破留场余额概率"] = round(counts[name]["跌破留场余额局数"]/len(values), 4)
                report[scenario][name]["相对现用跌破留场余额的百分点差95%区间"] = paired_interval(paired_exit[name])
                report[scenario][name]["每局账目"] = {key.removesuffix("合计"):round(counts[name][key]/len(values),2)
                    for key in ("中标价差合计", "他席补偿合计", "入场及实付合计", "流拍罚金合计")}
            if paired_values := paired_against_zero[name]:
                report[scenario][name]["相对零投入每局净增量"] = round(fmean(paired_values))
                report[scenario][name]["相对零投入95%区间"] = paired_interval(paired_values)
            if spending_check or low_spend_roles or release_check or role_comparison:
                report[scenario][name]["每局购买线索扣款"] = round(counts[name]["购买线索扣款"]/len(values), 2)
                report[scenario][name]["每局竞价线索扣款"] = round(counts[name]["竞价线索扣款"]/len(values), 2)
            if release_check:
                cost_change = counts[name]["相对现用线索费用变化"]/len(values)
                report[scenario][name]["每局收支"] = {
                    field:round(total/len(values), 2) for field,total in release_cash_by_policy[name].items()}
                report[scenario][name]["相对现用每局线索费用变化"] = round(cost_change, 2)
                report[scenario][name]["相对现用不计线索扣款的每局净收益差"] = round(fmean(paired[name])+cost_change, 2)
                report[scenario][name]["竞价线索按内容"] = dict(auction_contents[name])
                breakdowns = release_tail_by_box[name]
                report[scenario][name]["尾部净收益差来源"] = {
                    label:{field:round(fmean(board[label][field] for board in breakdowns), 2) for field in amounts}
                    for label,amounts in breakdowns[0].items()}
            if spending_check:
                report[scenario][name]["相对只免费每局净增量"] = round(fmean(paired_against_free[name]))
                report[scenario][name]["相对只免费净增量95%区间"] = paired_interval(paired_against_free[name])
                report[scenario][name]["逐盘净收益"] = spending_by_box[name]
            for comparison, (variant, control) in role_pairings.items():
                if name == variant:
                    gains, tails = paired_roles[comparison], paired_role_tails[comparison]
                    paid_gain = sum(counts[variant][key]-counts[control][key] for key in
                                    ("购买线索扣款", "竞价线索扣款")) / len(values)
                    report[scenario][name][comparison] = {
                        "每局净增量":round(fmean(gains)), "按独立盘面重采样95%区间":paired_interval(gains),
                        "逐盘最差一成差额":round(fmean(tails)), "逐盘最差一成差额95%区间":paired_interval(tails),
                        "每局线索扣款增量":round(paid_gain,2),
                        "不计线索扣款的每局净增量":round(fmean(gains)+paid_gain,2)}
            if bid_size_check:
                report[scenario][name]["相对仅最低价的每局净增量"] = round(fmean(paired_bid_amount[name]))
                report[scenario][name]["相对仅最低价的95%区间"] = paired_interval(paired_bid_amount[name])
            if risk_level_check:
                report[scenario][name]["放宽后实际提交首笔"] = counts[name]["放宽后实际提交首笔"]
                report[scenario][name]["放宽后实际提交跟价"] = counts[name]["放宽后实际提交跟价"]
            if rival_cost_check:
                report[scenario][name]["每局平均最高报价"] = round(counts[name]["最高报价合计"]/len(values))
                report[scenario][name]["每局平均未中标补偿"] = round(counts[name]["未中标补偿合计"]/len(values))
            if own_rush_width is not None:
                acted = own_rush_results[name]
                report[scenario][name]["本人抢拍效果"] = {
                    "本人抢拍局":len(acted), "时点":dict(Counter(row["抢拍时点"] for row in acted)),
                    "触发后收益改善":sum(row["净增量"] > 0 for row in acted),
                    "触发后收益变差":sum(row["净增量"] < 0 for row in acted),
                    "本人抢拍后中标局":sum(row["抢拍后中标"] for row in acted),
                    **{f"每次{key}":round(fmean(row[key] for row in acted),2) if acted else None
                       for key in ("净增量", "抢拍费", "中标价差增量", "未中标补偿增量", "线索费节省", "流拍扣款节省",
                                   "对手少获私有线索", "自身少获私有线索", "少获公共线索")}}
            if rush_information_check and name in rush_information_names:
                report[scenario][name]["终拍线索恢复对照"] = summarize_information(rush_information_rows[name])
        if paired_pace:
            report[scenario][HAZARD_PACE]["相对只看报价和时钟每局净增量"] = round(fmean(paired_pace))
            report[scenario][HAZARD_PACE]["相对只看报价和时钟95%区间"] = paired_interval(paired_pace)
        if phase_interactions:
            report[scenario][TRAINED]["同时替换两阶段的额外每局净增量"] = round(fmean(phase_interactions))
            report[scenario][TRAINED]["同时替换两阶段的额外增量95%区间"] = paired_interval(phase_interactions)
        if paired_low_spend:
            report[scenario][PELOIS_FREE_ONLY]["相对基准角色同为免费线索的每局净增量"] = round(fmean(paired_low_spend))
            report[scenario][PELOIS_FREE_ONLY]["两角色都只用免费线索时的95%区间"] = paired_interval(paired_low_spend)
        for name, pairings in paired_final_free.items():
            differences = [delta for _, delta in pairings]
            report[scenario][name]["相对仅等待抢拍的每局净增量"] = round(fmean(differences))
            report[scenario][name]["相对仅等待抢拍的95%区间"] = paired_interval(differences)
            report[scenario][name]["逐盘相对仅等待抢拍的净增量"] = [
                {"盘面": key, "每局净增量": round(delta)} for key, delta in pairings]
        print(f"已完成 {scenario} 配对复核", flush=True)
    rush_counts = Counter("不抢拍" if pattern is None else f"第{pattern[0]}轮{STAGES[pattern[1]]}" for pattern in patterns)
    return report, rush_counts, market_audit


def spending_reaction_effect(results):
    """Compare each paid policy's gain over the free policy on the same boxes."""
    fixed = results[ROYAL_RECORDED_OPPONENTS]
    reactive = results[REACTIVE_RECORDED_OPPONENTS]
    comparison = {}
    for name, row in fixed.items():
        before = {item["盘面"]: item["相对只免费每局净增量"] for item in row["逐盘净收益"]}
        after = {item["盘面"]: item["相对只免费每局净增量"] for item in reactive[name]["逐盘净收益"]}
        if not before or before.keys() != after.keys():
            raise ValueError("对手环境必须使用同一组独立盘面")
        changes = [after[box]-delta for box, delta in before.items()]
        comparison[name] = {"独立盘面":len(changes),
                            "跟价反应使付费增量改变":round(fmean(changes), 2),
                            "同盘重采样95%区间":paired_interval(changes)}
    return comparison


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("room-prices", "audit", "current", "candidate", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--stress-candidate", type=Path, action="append", default=[])
    parser.add_argument("--iteration-check", action="store_true", help="仅比较当前策略、风险规划和各续训检查点")
    parser.add_argument("--risk-check", action="store_true", help="逐项比较跟价概率校准和首笔中标风险门槛")
    parser.add_argument("--release-check", action="store_true", help="冻结线上终拍，单独比较实盘线索规则下的两版权重")
    parser.add_argument("--current-avoids-paid-outlines", action="store_true", help="对照双方均沿用实盘的付费轮廓过滤")
    parser.add_argument("--compare-clue-networks", "--compare-candidate-without-clue-head", action="store_true",
                        help="关闭候选线索收益网络，另与现用主网络组合，分开核对两部分")
    parser.add_argument("--compare-clue-phases", action="store_true", help="分别替换选购和竞价阶段的决策权重")
    parser.add_argument("--compare-paid-clues", action="store_true", help="固定免费线索决策，只替换付费动作")
    parser.add_argument("--purchase-slot-ablation", action="store_true", help="固定权重及终拍，对照购买阶段六种卡片顺序的平均评分")
    parser.add_argument("--purchase-ranking-models", type=Path, help="固定选购意愿和花费，只比较不同的同价选购排序模型")
    parser.add_argument("--purchase-rank-base-order", choices=("averaged", "canonical", "vote"),
                        help="同价排序前，用指定的不依赖卡位的办法决定买不买")
    parser.add_argument("--held-purchase-menus", action="store_true",
                        help="用留出录像中核实的本人选购卡组和时钟，报价尽量使用同局对手录像")
    parser.add_argument("--purchase-recorded-only", action="store_true", help="本次选购对照只使用录像对手")
    parser.add_argument("--evidence-alignment", action="store_true", help="分别核对线索阶段与终拍向证据输入加上实盘先验的一单位")
    parser.add_argument("--first-quote-residual", type=Path, help="只比较富豪场首笔出价的历史误差估值校准")
    parser.add_argument("--compare-first-risk-limit", type=float, help="固定现用权重，只对照首笔亏损概率门槛")
    parser.add_argument("--compare-purchase-clock", type=int, help="固定现用权重，只对照选购模型的倒计时输入")
    parser.add_argument("--compare-purchase-rechecks", action="store_true", help="用较早录像拟合选购窗口，对照等待后重算")
    parser.add_argument("--grade-conditioned-final", action="store_true", help="只比较富豪场终拍的同品质估值参照")
    parser.add_argument("--elite-grade-counts", action="store_true", help="用较早的新贵场结算拟合已确认S和Z件数的估值")
    parser.add_argument("--animated-final-quotes", type=float, metavar="SECONDS", help="用实测的逐档调价动画模拟终拍提交")
    parser.add_argument("--paid-purchase-support", type=Path, metavar="COVERAGE",
                        help="回放中仅对训练录像有至少五局购买、五局跳过的同角色同轮同价选购使用候选")
    parser.add_argument("--compare-free-clues", action="store_true", help="现用策略已选免费时，比较改选其他免费线索")
    parser.add_argument("--compare-auction-panels", action="store_true", help="固定策略，配对比较整组发牌、按频率重组与旧抽牌")
    parser.add_argument("--compare-evidence-width", action="store_true", help="固定富豪场策略与权重，只改变线索收窄估值的程度")
    parser.add_argument("--compare-royal-layout", action="store_true", help="富豪场比较相似历史盘面参与尾损或终拍估值的整局收益")
    parser.add_argument("--royal-tail-calibration", type=Path, help="用较早报价录像拟合的低端修正，复核富豪场整局收益")
    parser.add_argument("--recombine-auction-panels", action="store_true", help="对照中的所有策略均使用按实录频数重组的牌")
    parser.add_argument("--use-held-auction-panels", action="store_true", help="各策略用留出录像确认的三张竞价卡，未核对的回合仍按训练池抽卡")
    parser.add_argument("--observed-clue-auction-clock", type=int, help="按录像首次可读的竞价秒数折算模型输入")
    parser.add_argument("--clue-auction-replay", choices=("deadline", "timed"),
                        help="线索竞价保持至倒计时结束，或同时按实录时间逐档释放对手报价额度")
    parser.add_argument("--clue-opening-visibility", choices=("direct", "inferred"),
                        help="按实录确认起拍价的时刻开放我方竞价控件，另可从两项不同最高报价推算")
    parser.add_argument("--observed-clue-own-actions", action="store_true",
                        help="线索策略沿用实盘只记录实际提交动作的历史")
    parser.add_argument("--compare-clue-content", action="store_true", help="比较付费轮廓过滤和金额线索竞价")
    parser.add_argument("--compare-candidate-cost", action="store_true", help="复核续训模型付费前需多覆盖半份或一份报价")
    parser.add_argument("--compare-contested-clue-margin", action="store_true", help="加入只对已确认有对手争价的线索提高门槛的对照")
    parser.add_argument("--clue-competition-pressure", type=float, default=1., help="仅提高抽样窗口内最高的一项对手线索竞价预算")
    parser.add_argument("--contested-clue-margin", type=float, default=0., help="发布验收双方沿用实盘的争价线索额外收益门槛")
    parser.add_argument("--recorded-clue-competition", action="store_true", help="用训练录像估计对手的线索竞价预算")
    parser.add_argument("--clue-content-competition", action="store_true", help="有同类三卡组合的历史回合时，按卡内容映射对手竞价档位")
    parser.add_argument("--compare-constraints", action="store_true", help="固定现用权重，逐项比较线索倍数、终拍时间及首笔风控")
    parser.add_argument("--compare-final-timing", action="store_true", help="用对手早段实录校准并比较终拍出价时间")
    parser.add_argument("--release-forecast-width", type=float, default=1., help="发布、付费线索或尾部风险复核的实盘估值区间倍率")
    parser.add_argument("--spending-check", action="store_true", help="冻结线上终拍，逐项禁用付费购买与竞价线索")
    parser.add_argument("--role-comparison", action="store_true", help="固定模型与终拍，逐个替换我方实际角色")
    parser.add_argument("--role-candidate", action="append", default=[], choices=tuple(ROLES),
                        help="追加要与当前角色对照的候选。省略时比较所有有技能模型的角色")
    parser.add_argument("--role-spending", choices=tuple(name for name in ROLES if name != "通用角色"),
                        help="仅比较当前角色和指定角色各自可付费或只使用免费信息的四个版本")
    parser.add_argument("--value-width-check", type=float, help="固定对手，比较现用、续训及估值区间校准")
    parser.add_argument("--bid-size-check", action="store_true", help="配对比较最低价、多一档与大档报价")
    parser.add_argument("--bid-size-forecast-width", type=float, default=1., help="报价幅度对照使用的估值区间倍率")
    parser.add_argument("--tail-check", action="store_true", help="配对比较中标净亏尾部保护和零投入")
    parser.add_argument("--compare-rebid-tail", action="store_true", help="现用终拍只为已经出过价的席位增加一档尾损保护")
    parser.add_argument("--clue-withdrawal-models", type=Path, help="比较现用线索策略和按预计净收益退出线索竞价的候选")
    parser.add_argument("--wait-final-check", action="store_true", help="保留线索策略，只对比现行终拍与从不出价")
    parser.add_argument("--late-reply-odds", type=float, action="append", default=[],
                        help="终拍等待对照中提高五秒以后有跟价的赔率，保持头五秒不变")
    parser.add_argument("--risk-level-check", action="store_true", help="对比提高首笔或跟价的中标亏损概率门槛")
    parser.add_argument("--rival-cost-check", action="store_true", help="固定线索和风险规则，比较加入对手费用后终拍收益")
    parser.add_argument("--value-matched-opponents", action="store_true", help="录像节奏对手从相近箱价的早期盘面采样")
    parser.add_argument("--preserve-observed-bid-amounts", action="store_true", help="按合法档位保留录像里对手实际准备的报价金额")
    parser.add_argument("--execution-samples", type=Path, help="用训练录像中实测的决策到确认耗时复核终拍")
    parser.add_argument("--compare-execution-routes", action="store_true", help="用训练录像对比直接提交和预填后提交的耗时")
    parser.add_argument("--held-live-forecasts", type=Path, help="读取新贵场实盘配置，只替换留出盘面的报价前估值")
    parser.add_argument("--joint-forecast-replies", action="store_true", help="配对核对原始实盘估值和真人跟价模型各自及合用的影响")
    parser.add_argument("--reactive-peer-check", action="store_true", help="只校准我方报价后他席的跟价时间与报价档位")
    parser.add_argument("--audit-recorded-clock", action="store_true",
                        help="固定现用策略，用独立录像盘面比较对手跟价时点并记录每次回放的收支")
    parser.add_argument("--replay-observed-clock", action="store_true",
                        help="独立验收用真人跟价回放作为主要对照，并保留吻合的录像跟价时点")
    parser.add_argument("--audit-rush-market", action="store_true",
                        help="保持抢拍各轮次频率，同盘比较是否用同一录像模拟抢拍席位和终拍行为")
    parser.add_argument("--role-reply-odds", type=float, action="append", default=[],
                        help="额外复核仅候选角色领先时的跟价赔率倍率，例如0.5或2")
    parser.add_argument("--role-free-rebid-limit", type=float,
                        help="另测候选角色只用免费信息时更严格的跟价亏损概率上限")
    parser.add_argument("--reactive-peer-profile", choices=("global", "price_clock", "price_clock_bidders"),
                        help="比较不同跟价预测输入，默认使用报价、时钟和参与人数")
    parser.add_argument("--pace-check", action="store_true", help="固定线索策略，比较计入报价节奏前后的收益")
    parser.add_argument("--low-spend-roles", action="store_true", help="对照挽昼和佩洛伊斯允许付费及只用免费线索的收益")
    parser.add_argument("--recorded-ordinary", action="store_true", help="常规对手使用早期零投入录像的报价节奏")
    parser.add_argument("--rush-buy-wait-check", type=float, metavar="估值区间倍率",
                        help="配对比较结束选购与等待抢拍的收益")
    parser.add_argument("--own-rush-check", type=float, metavar="估值区间倍率",
                        help="在相同终拍和对手下对比主动抢拍与继续收集线索")
    parser.add_argument("--rush-information-check", action="store_true", help="恢复抢拍跳过的线索，分别测量我方和对手拿到线索的影响")
    parser.add_argument("--terminal-tail-guard", nargs=2, type=float, metavar=("估值倍率", "最多亏损档数"),
                        help="在所有角色或提前竞拍分支上使用同一终拍尾损保护")
    parser.add_argument("--recent-opponent-rushes", "--own-rush-recent-opponents", action="store_true",
                        help="用每个留出盘面之前最新的24局拟合对手抢拍频率")
    parser.add_argument("--training-snapshot", type=Path)
    parser.add_argument("--validation-snapshot", type=Path)
    parser.add_argument("--guard-first-bid", action="store_true")
    parser.add_argument("--remove-final-risk-and-window", action="store_true",
                        help="保留可核实的报价和指定金额上限，取消胜出亏损门槛和确认出价窗口")
    parser.add_argument("--clue-buy-limit", type=float, default=LIVE_BUY_MULTIPLIER,
                        help="对照旧版选购价格须严格低于原价的倍数")
    parser.add_argument("--profit-samples", type=Path, help="另存同盘面同随机种子的逐局净收益")
    parser.add_argument("--royal-cap", type=int, help="富豪场发布或线索投入复核的实际阶段报价上限")
    parser.add_argument("--royal-focal-wallet", type=int, help="富豪场策略复核时设定我方开局余额")
    parser.add_argument("--royal-stay-check", type=int, help="在富豪场尾部风险复核中只比较上限附近的报价保护")
    parser.add_argument("--royal-recent-market", type=int, help="以每个富豪场留出盘面之前最新的真实报价录像对照")
    parser.add_argument("--royal-value-replies", action="store_true", help="富豪场另模拟对手按报价占潜在盒值比例跟价")
    parser.add_argument("--elite-value-replies", action="store_true", help="新贵场用同一批近期对手实录比较两种跟价模型")
    parser.add_argument("--compare-focal-ratio", action="store_true", help="用同一批本人领先录像对比绝对报价、报价占箱价比例及混合跟价")
    parser.add_argument("--elite-quiet-risk-check", action="store_true", help="新贵场另比较对手不跟价条件下的中标亏损保护")
    parser.add_argument("--elite-conditional-return-check", action="store_true", help="新贵场按盒值与跟价联合比较终拍收益")
    parser.add_argument("--royal-reply-decision", action="store_true", help="只替换富豪场终拍收益计算所用的跟价预测")
    parser.add_argument("--royal-current-cap", type=int, help="富豪场已经验收的现用版本报价上限")
    parser.add_argument("--royal-opening-baseline", action="store_true", help="与启用前的无人报价时试报起拍价对照")
    parser.add_argument("--seat-roles", type=Path, help="用录像头像识别到的公开角色还原留出盘面")
    parser.add_argument("--data", action="append", required=True, type=Path)
    parser.add_argument("--role", default="挽昼", choices=tuple(ROLES))
    parser.add_argument("--repeat", type=int, default=24)
    args = parser.parse_args()
    if args.remove_final_risk_and_window and (args.guard_first_bid or args.terminal_tail_guard is not None):
        parser.error("解绑终拍风险和时间限制时请关闭首笔风险和额外尾损选项")
    if args.clue_buy_limit is not None and not 1 < args.clue_buy_limit < float("inf"):
        parser.error("选购限价倍数必须大于1且为有限值")
    if args.compare_purchase_rechecks and (not args.release_check or not args.observed_clue_own_actions
            or args.current.resolve() != args.candidate.resolve() or args.compare_purchase_clock is not None
            or args.compare_first_risk_limit is not None or args.first_quote_residual or args.evidence_alignment
            or args.purchase_slot_ablation or args.purchase_ranking_models or args.animated_final_quotes is not None
            or args.grade_conditioned_final):
        parser.error("选购重算须固定现用权重及已提交动作口径，单独运行")
    if args.compare_purchase_clock is not None and (
            not 3 <= args.compare_purchase_clock <= 30 or not args.release_check
            or args.current.resolve() != args.candidate.resolve() or args.compare_first_risk_limit is not None
            or args.first_quote_residual or args.evidence_alignment or args.grade_conditioned_final
            or args.animated_final_quotes is not None or args.purchase_ranking_models or args.purchase_slot_ablation):
        parser.error("选购倒计时对照须独立运行，固定现用权重并使用3至30秒的录像读数")
    if args.compare_first_risk_limit is not None and (
            not 0 < args.compare_first_risk_limit < 1 or not args.release_check or not args.guard_first_bid
            or args.current.resolve() != args.candidate.resolve() or args.royal_current_cap is not None
            or args.first_quote_residual or args.evidence_alignment or args.grade_conditioned_final
            or args.animated_final_quotes is not None or args.purchase_ranking_models or args.purchase_slot_ablation):
        parser.error("首笔风险门槛对照须独立运行并固定现用权重、出价规则与报价上限")
    if args.purchase_slot_ablation and (not args.release_check or args.current.resolve() != args.candidate.resolve()):
        parser.error("卡位消融须固定现用模型和发布验收规则")
    if args.purchase_ranking_models and (not args.release_check or args.current.resolve() != args.candidate.resolve()):
        parser.error("同价选购候选须固定现用模型和发布验收规则")
    if args.purchase_rank_base_order is not None and not args.purchase_ranking_models:
        parser.error("选购前重排需要同价卡评分模型")
    if args.held_purchase_menus and (not args.release_check or not args.purchase_recorded_only
                                    or not args.replay_observed_clock or args.compare_purchase_rechecks):
        parser.error("实盘选购卡组核对须使用录像对手及实际报价时钟")
    if args.evidence_alignment and (not args.release_check or args.current.resolve() != args.candidate.resolve()):
        parser.error("估值证据对照须固定现用模型和发布验收规则")
    if args.first_quote_residual and (not args.release_check or args.royal_cap is None
            or args.current.resolve() != args.candidate.resolve() or args.evidence_alignment
            or args.purchase_slot_ablation or args.purchase_ranking_models or args.grade_conditioned_final):
        parser.error("富豪场首笔误差复核须单独比较，固定现用策略并指定报价上限")
    if args.grade_conditioned_final and (
        not args.release_check or not args.royal_cap or not args.guard_first_bid or args.terminal_tail_guard is None
        or args.current.resolve() != args.candidate.resolve() or args.evidence_alignment
        or args.purchase_slot_ablation or args.purchase_ranking_models
    ):
        parser.error("同品质估值复核需要固定现用策略和两道终拍风险门槛")
    if args.animated_final_quotes is not None and (
        not 0 < args.animated_final_quotes <= 2 or not args.release_check or not args.royal_cap
        or not args.guard_first_bid or args.terminal_tail_guard is None or not args.purchase_recorded_only
        or args.current.resolve() != args.candidate.resolve() or args.evidence_alignment or args.first_quote_residual
        or args.grade_conditioned_final or args.purchase_slot_ablation or args.purchase_ranking_models
    ):
        parser.error("模拟调价动画需要固定富豪场策略及两道风险门槛，并只用录像对手")
    if args.elite_grade_counts and (not args.release_check or args.royal_cap is not None
            or args.current.resolve() != args.candidate.resolve() or args.grade_conditioned_final
            or args.evidence_alignment or args.first_quote_residual or args.compare_first_risk_limit is not None):
        parser.error("品质件数估值复核须固定现用新贵线索权重和报价规则")
    if args.purchase_recorded_only and not (args.purchase_slot_ablation or args.purchase_ranking_models
                                            or args.evidence_alignment or args.first_quote_residual or args.grade_conditioned_final
                                            or args.animated_final_quotes is not None or args.elite_grade_counts):
        parser.error("仅录像对手用于隔离选购或估值证据的试验")
    royal_tail_review = args.compare_royal_layout or args.royal_tail_calibration is not None
    if args.compare_focal_ratio:
        if (not args.release_check or not args.replay_observed_clock or args.current.resolve() != args.candidate.resolve()
                or any((args.elite_value_replies, args.audit_rush_market, args.compare_final_timing,
                        args.held_live_forecasts, args.compare_execution_routes, args.compare_rebid_tail,
                        args.wait_final_check, args.stress_candidate))):
            parser.error("本方领先跟价对照须固定一个模型及终拍动作规则，沿用真人报价时点")
        args.value_matched_opponents = True
    if args.royal_reply_decision and (not (args.release_check and args.guard_first_bid and args.royal_cap
                                           and args.reactive_peer_check and args.terminal_tail_guard is not None)
                                     or args.royal_opening_baseline or args.royal_current_cap not in (None, args.royal_cap)
                                     or args.current.resolve() != args.candidate.resolve()):
        parser.error("富豪场跟价决策须固定现用权重、阶段报价上限和两道风险保护，并启用实录跟价对照")
    if args.rush_information_check and args.own_rush_check is None:
        parser.error("恢复抢拍线索须同时运行主动抢拍复核")
    if args.compare_rebid_tail and not (args.release_check and args.guard_first_bid and args.reactive_peer_check):
        parser.error("跟价尾损对照使用现行首笔门槛及真人跟价模拟")
    if args.clue_withdrawal_models and (not args.release_check or not args.guard_first_bid or not args.reactive_peer_check):
        parser.error("对照退出线索竞价须冻结现用终拍并保留真人跟价复核")
    if args.clue_withdrawal_models and args.royal_cap is not None and (
            args.royal_opening_baseline or args.royal_current_cap not in (None, args.royal_cap)):
        parser.error("富豪场线索退出对照须使用相同的终拍报价上限")
    if args.terminal_tail_guard is not None:
        width, steps = args.terminal_tail_guard
        if not (args.guard_first_bid and (args.role_comparison or args.own_rush_check is not None or args.release_check)
                and 1. <= width < float("inf") and 0. <= steps < float("inf")):
            parser.error("终拍尾损保护用于保留首笔风险规则的发布、角色或主动抢拍复核")
    if args.wait_final_check:
        separate_comparison = any((args.compare_clue_networks, args.compare_clue_phases, args.compare_paid_clues,
                                   args.compare_free_clues, args.compare_clue_content, args.compare_candidate_cost,
                                   args.compare_contested_clue_margin, args.compare_auction_panels, args.compare_evidence_width,
                                   args.compare_constraints, args.compare_final_timing, args.stress_candidate))
        if separate_comparison or not (args.release_check and args.guard_first_bid and args.reactive_peer_check):
            parser.error("终拍等待对照须单独复核终拍，并沿用首笔风险保护和真人跟价反应")
    if args.late_reply_odds and (not args.wait_final_check
            or any(not 1. < factor < float("inf") for factor in args.late_reply_odds)
            or len(set(args.late_reply_odds)) != len(args.late_reply_odds)):
        parser.error("延迟跟价倍率仅用于终拍等待对照，且须为互不相同的大于1的有限数")
    spending_with_replies = args.spending_check and args.reactive_peer_check
    bid_size_with_replies = args.bid_size_check and args.reactive_peer_check
    role_with_replies = args.role_comparison and args.reactive_peer_check
    paired_with_replies = spending_with_replies or bid_size_with_replies or role_with_replies or (
        (args.release_check or args.risk_level_check or args.own_rush_check is not None) and args.reactive_peer_check)
    execution_replay = args.release_check and args.compare_execution_routes
    if execution_replay and (not args.replay_observed_clock or args.current.resolve() != args.candidate.resolve()
            or any((args.wait_final_check, args.compare_final_timing, args.compare_constraints, args.compare_clue_networks,
                    args.compare_clue_phases, args.compare_paid_clues, args.compare_clue_content, args.compare_free_clues,
                    args.compare_candidate_cost, args.compare_auction_panels, args.compare_rebid_tail,
                    args.compare_evidence_width, args.audit_rush_market, args.stress_candidate))):
        parser.error("执行耗时对照须固定同一模型和线索策略，并使用真人报价时点")
    if execution_replay:
        args.value_matched_opponents = True
    forecast_replay = args.release_check and args.held_live_forecasts is not None
    if forecast_replay and (not args.replay_observed_clock or args.current.resolve() != args.candidate.resolve()
            or any((execution_replay, args.joint_forecast_replies, args.compare_final_timing, args.wait_final_check,
                    args.compare_constraints, args.compare_rebid_tail, args.compare_clue_networks,
                    args.compare_clue_phases, args.compare_paid_clues, args.compare_clue_content, args.compare_free_clues,
                    args.compare_candidate_cost, args.compare_auction_panels, args.compare_evidence_width,
                    args.audit_rush_market, args.stress_candidate))):
        parser.error("实盘估值对照须固定同一模型和线索策略，并使用真人报价时点")
    if forecast_replay:
        args.value_matched_opponents = True
    checks = (bool(args.execution_samples), args.compare_execution_routes and not execution_replay,
              bool(args.held_live_forecasts) and not forecast_replay, args.reactive_peer_check)
    if (args.execution_samples or args.compare_execution_routes and not execution_replay
            or args.held_live_forecasts and not forecast_replay) and not args.rival_cost_check:
        parser.error("报价耗时和实盘估值用于对手环境复核")
    royal_value_check = (args.royal_cap is not None
                         and (args.royal_stay_check is not None or args.spending_check or args.release_check or args.role_comparison
                              or args.own_rush_check is not None)
                         and args.value_matched_opponents and (not args.reactive_peer_check or royal_tail_review))
    if (args.value_matched_opponents or args.reactive_peer_check) and not (
            args.rival_cost_check or paired_with_replies or royal_value_check):
        parser.error("箱价匹配和跟价反应需要对手环境复核，或带跟价反应的发布、线索投入、报价幅度、角色或抢拍复核")
    if args.reactive_peer_profile is not None and not args.reactive_peer_check:
        parser.error("更换跟价预测输入时须启用跟价反应复核")
    if (args.audit_recorded_clock or args.replay_observed_clock) and not (
            args.release_check and args.reactive_peer_check and args.preserve_observed_bid_amounts
            and (args.guard_first_bid or args.remove_final_risk_and_window)):
        parser.error("终拍录像时点复核需要独立实盘验收、现用风险规则与真人报价")
    if args.audit_recorded_clock and args.replay_observed_clock:
        parser.error("单独比较录像时点时应保留旧跟价时点分支")
    if args.audit_rush_market and not args.replay_observed_clock:
        parser.error("抢拍者终拍对照需要同一套真人终拍时点与跟价反应")
    if args.compare_final_timing and (not args.release_check or not args.reactive_peer_check or args.compare_constraints):
        parser.error("终拍出价时间需要发布验收和跟价模拟，单独复核")
    if spending_with_replies and not args.guard_first_bid:
        parser.error("对照线索投入时，保留现行首笔风险门槛")
    if args.joint_forecast_replies:
        if (not args.held_live_forecasts or not args.reactive_peer_check
                or args.execution_samples or args.compare_execution_routes):
            parser.error("联合复核需要原始实盘估值与对手反应，执行耗时单独比较")
    elif sum(checks) > 1:
        parser.error("报价耗时、实盘估值和跟价反应分别复核")
    if args.rival_cost_check and (not args.guard_first_bid or any((
            args.iteration_check, args.risk_check, args.release_check, args.spending_check, args.role_comparison,
            args.value_width_check is not None, args.bid_size_check, args.tail_check, args.risk_level_check,
            args.pace_check, args.low_spend_roles, args.rush_buy_wait_check is not None, args.own_rush_check is not None,
            args.royal_cap is not None, args.stress_candidate))):
        parser.error("对手费用复核须单独运行并使用首笔风险保护")
    if ((args.royal_cap is not None and (args.royal_cap <= 0 or not (args.release_check or args.spending_check or args.tail_check
                                                                    or args.role_comparison
                                                                    or args.own_rush_check is not None)
                                         or not (args.guard_first_bid or args.remove_final_risk_and_window and args.release_check)))
            or (args.royal_opening_baseline and (args.royal_cap is None or not args.release_check))
            or (args.royal_current_cap is not None and (args.royal_cap is None or not args.release_check
                                                        or args.royal_opening_baseline))
            or (args.royal_focal_wallet is not None and (args.royal_cap is None or not (args.spending_check or args.tail_check
                                                        or args.role_comparison or royal_tail_review or args.own_rush_check is not None)
                                                        or args.royal_focal_wallet <= 0))):
        parser.error("富豪场阶段复核须指定正的报价上限及支持的复核模式，并明确启用或取消首笔风险保护")
    if args.compare_evidence_width and (not args.release_check or args.royal_cap is None or args.royal_opening_baseline
            or args.royal_current_cap not in (None, args.royal_cap) or args.current.resolve() != args.candidate.resolve()
            or args.stress_candidate):
        parser.error("估值收窄复核须使用同一富豪场权重和报价上限")
    if royal_tail_review and (not (args.release_check and args.royal_cap and args.terminal_tail_guard)
            or args.current.resolve() != args.candidate.resolve() or args.royal_current_cap not in (None, args.royal_cap)
            or any((args.royal_opening_baseline, args.compare_evidence_width, args.wait_final_check,
                    args.compare_focal_ratio, args.royal_reply_decision, args.stress_candidate))):
        parser.error("富豪场估值低端复核须固定权重、阶段报价上限和尾损保护")
    if args.compare_royal_layout and args.royal_tail_calibration is not None:
        parser.error("相似盘面与历史误差低端修正须分别复核")
    if args.royal_stay_check is not None and (not args.tail_check or not args.royal_cap or not args.royal_focal_wallet
                                             or not 0 < args.royal_stay_check <= args.royal_focal_wallet):
        parser.error("富豪场留场比较须指定尾部复核、阶段报价上限及不低于留场线的固定开局余额")
    if args.royal_recent_market is not None and (not royal_value_check or args.royal_recent_market < 8):
        parser.error("富豪场近期报价复核须按盒值匹配至少八段历史录像")
    if args.royal_value_replies and (args.royal_recent_market is None or not args.preserve_observed_bid_amounts):
        parser.error("箱价条件跟价需要富豪场近期报价和实录报价档位")
    if args.elite_value_replies and not (args.release_check and args.reactive_peer_check and args.preserve_observed_bid_amounts):
        parser.error("新贵场箱价条件跟价对照需要独立发布验收、实录报价档位和对手跟价复核")
    if args.elite_quiet_risk_check and not (args.elite_value_replies and args.guard_first_bid):
        parser.error("无人跟价的中标风险复核需要新贵场箱价条件跟价和首笔风险保护")
    if args.elite_conditional_return_check and not (args.elite_value_replies and args.guard_first_bid):
        parser.error("终拍条件收益复核需要新贵场箱价条件跟价和首笔风险保护")
    if args.compare_clue_networks and not args.release_check:
        parser.error("对照独立线索收益网络须指定发布验收模式")
    if args.compare_constraints and not args.release_check:
        parser.error("约束对照须指定发布验收模式")
    if (args.compare_clue_phases or args.compare_paid_clues or args.compare_free_clues or args.compare_clue_content) and not args.release_check:
        parser.error("分开比较选购、竞价、免费或付费线索须指定发布验收模式")
    if args.paid_purchase_support and (not args.release_check or args.stress_candidate):
        parser.error("有实录样本的付费选购对照须使用单个候选和独立验收录像")
    if args.compare_auction_panels and (not args.release_check or any((args.recombine_auction_panels, args.compare_clue_phases, args.compare_paid_clues,
            args.compare_free_clues, args.compare_clue_content, args.compare_candidate_cost, args.compare_clue_networks,
            args.compare_constraints, args.compare_final_timing, args.royal_opening_baseline))):
        parser.error("整组发牌只用固定策略单独复核")
    if args.use_held_auction_panels and (not args.release_check or args.recombine_auction_panels or args.compare_auction_panels):
        parser.error("使用留出竞价卡需要发布验收模式，且不能同时测试其他牌组来源")
    if args.observed_clue_auction_clock is not None and (not args.release_check or not 3 <= args.observed_clue_auction_clock <= 30):
        parser.error("线索竞价时钟复核需要发布验收模式及3到30秒的读数")
    if args.clue_auction_replay and (args.observed_clue_auction_clock is None or not args.recorded_clue_competition
            or args.clue_content_competition or args.clue_competition_pressure != 1.):
        parser.error("线索竞价时序需要录像时钟、原样抽取的对手报价及槽位")
    if args.clue_opening_visibility and not (args.use_held_auction_panels and args.clue_auction_replay == "timed"):
        parser.error("线索起拍价可见性需要实录牌组和按实录时钟开放的竞价")
    if args.observed_clue_own_actions and not args.release_check:
        parser.error("实盘线索动作历史需在发布验收的现用决策口径下复核")
    if args.clue_content_competition and not args.recorded_clue_competition:
        parser.error("按卡内容匹配对手需要使用已记录的竞价报价样本")
    if args.compare_candidate_cost and not args.release_check:
        parser.error("续训付费门槛复核须指定发布验收模式")
    if args.compare_contested_clue_margin and not args.compare_candidate_cost:
        parser.error("争价线索的门槛须和固定付费门槛一起比较")
    if not 1. <= args.clue_competition_pressure < float("inf") or (args.clue_competition_pressure != 1.
            and not (args.recorded_clue_competition and args.compare_contested_clue_margin)):
        parser.error("线索竞价压力倍率须为至少1的有限数，且用于有实录线索竞价的争价门槛对照")
    if not 0. <= args.contested_clue_margin < float("inf") or (args.contested_clue_margin and not (
            (args.release_check or args.role_comparison or args.own_rush_check is not None)
            and not args.compare_candidate_cost and args.recorded_clue_competition)):
        parser.error("实盘争价门槛须为非负有限数，且与实录线索竞价一起用于发布、角色或主动抢拍复核")
    if (args.recent_opponent_rushes and args.own_rush_check is None and args.rush_buy_wait_check is None
            and not args.rival_cost_check
            and not (args.release_check or args.risk_level_check or args.bid_size_check or args.role_comparison or spending_with_replies)):
        parser.error("近期真人抢拍频率用于主动抢拍、终拍门槛、报价幅度、角色或发布验收")
    if args.risk_level_check and (args.release_check or args.spending_check or args.risk_check or args.iteration_check
            or args.role_comparison or args.bid_size_check or args.tail_check or args.pace_check or args.low_spend_roles
            or args.own_rush_check is not None or args.rush_buy_wait_check is not None
            or args.value_width_check is not None or args.stress_candidate):
        parser.error("中标亏损概率门槛复核须独立运行")
    if args.own_rush_check is not None and (not 1 <= args.own_rush_check <= 3 or args.spending_check
            or args.release_check or args.role_comparison or args.risk_check or args.iteration_check or args.stress_candidate
            or args.value_width_check is not None or args.bid_size_check or args.tail_check or args.pace_check
            or args.low_spend_roles or args.rush_buy_wait_check is not None):
        parser.error("主动抢拍复核须独立运行，估值区间倍率须在1至3")
    if args.recorded_ordinary and not args.low_spend_roles:
        parser.error("实录常规对手当前用于低投入角色复核")
    if (not 0 < args.release_forecast_width < float("inf")
            or args.release_forecast_width != 1. and not (args.release_check or args.spending_check or args.role_comparison or args.tail_check
                                                           or args.rival_cost_check
                                                           or args.risk_level_check)):
        parser.error("估值区间倍率用于发布、付费线索或尾部风险复核，且须为正有限数")
    if not 0 < args.bid_size_forecast_width < float("inf") or (args.bid_size_forecast_width != 1. and not args.bid_size_check):
        parser.error("报价幅度的估值区间倍率须为正有限数")
    if args.rush_buy_wait_check is not None and (not 1 <= args.rush_buy_wait_check <= 3 or args.release_check
            or args.risk_check or args.iteration_check or args.stress_candidate or args.spending_check
            or args.role_comparison or args.value_width_check is not None or args.bid_size_check or args.tail_check
            or args.pace_check or args.low_spend_roles):
        parser.error("抢拍后选购复核须单独运行，估值区间倍率须在1至3")
    if args.low_spend_roles and (args.pace_check or args.release_check or args.spending_check or args.risk_check
                                 or args.iteration_check or args.role_comparison or args.value_width_check is not None
                                 or args.bid_size_check or args.tail_check or args.stress_candidate or args.role == "佩洛伊斯"):
        parser.error("低投入角色复核须单独运行，并指定佩洛伊斯以外的基准角色")
    if args.pace_check and (args.release_check or args.spending_check or args.risk_check or args.iteration_check
                            or args.role_comparison or args.value_width_check is not None or args.bid_size_check
                            or args.tail_check or args.stress_candidate):
        parser.error("跟价节奏复核须单独运行")
    if args.spending_check and (args.release_check or args.risk_check or args.iteration_check or args.stress_candidate):
        parser.error("线索花费的逐项复核需单独运行")
    if args.role_comparison and (args.release_check or args.risk_check or args.iteration_check
                                 or args.stress_candidate or args.spending_check):
        parser.error("角色复核只替换角色")
    if args.role_spending and (not args.role_comparison or args.role_spending == args.role):
        parser.error("角色付费消融须启用角色对照，并指定与当前角色不同的候选")
    if args.role_candidate and (not args.role_comparison or args.role_spending
                                or set(args.role_candidate) & {"通用角色", args.role}):
        parser.error("候选角色须用于角色对照，并具有与对照角色不同的技能")
    if args.role_reply_odds and (not args.role_spending or not args.reactive_peer_check
                               or any(not 0 < factor < float("inf") or factor == 1. for factor in args.role_reply_odds)
                               or len(set(args.role_reply_odds)) != len(args.role_reply_odds)):
        parser.error("跟价赔率复核须启用角色付费消融和对手跟价，倍率须为互不重复且不等于1的有限正数")
    if args.role_free_rebid_limit is not None and (not args.role_spending or not args.guard_first_bid
                                                  or not 0 < args.role_free_rebid_limit < .225):
        parser.error("收紧跟价须指定候选角色并保留首笔风险保护，跟价亏损概率上限须介于0和22.5%")
    if args.value_width_check is not None and (not 1 <= args.value_width_check <= 3 or args.release_check or
            args.risk_check or args.iteration_check or args.stress_candidate or args.spending_check or args.role_comparison):
        parser.error("估值区间复核须单独运行，倍率须在1至3")
    if args.bid_size_check and (args.value_width_check is not None or args.release_check or args.risk_check or
            args.iteration_check or args.stress_candidate or args.spending_check or args.role_comparison):
        parser.error("报价幅度复核须单独运行")
    if args.tail_check and (args.bid_size_check or args.value_width_check is not None or args.release_check or
            args.risk_check or args.iteration_check or args.stress_candidate or args.spending_check or args.role_comparison):
        parser.error("中标尾部亏损复核须单独运行")
    torch.set_num_threads(1)
    checkpoint = torch.load(args.current, weights_only=True, map_location="cpu")
    rosters = json.loads(args.seat_roles.read_text(encoding="utf-8"))["席位角色"] if args.seat_roles else None
    as_live = (args.release_check or args.spending_check or args.role_comparison or args.value_width_check is not None
               or args.bid_size_check or args.tail_check or args.pace_check or args.low_spend_roles
               or args.rush_buy_wait_check is not None or args.own_rush_check is not None or args.risk_level_check
               or args.rival_cost_check)
    if as_live and not (args.training_snapshot and args.validation_snapshot):
        parser.error("实盘策略复核须指定相互独立的训练和验收录像")
    training_ids = set(json.loads(args.training_snapshot.read_text(encoding="utf-8"))) if args.training_snapshot else None
    validation_ids = set(json.loads(args.validation_snapshot.read_text(encoding="utf-8"))) if args.validation_snapshot else None
    paid_support = None
    if args.paid_purchase_support:
        if training_ids & validation_ids:
            parser.error("付费选购的录像样本和验收录像重叠")
        coverage = json.loads(args.paid_purchase_support.read_text(encoding="utf-8"))
        paid_support = purchase_support(coverage, args.role, training_ids)
        if not paid_support:
            parser.error("训练录像中没有同角色、同轮同价且购买与跳过均可核对的分组")
    withdrawals = None
    if args.clue_withdrawal_models:
        from threadpoolctl import threadpool_limits

        withdrawals = load_withdrawal_artifact(args.clue_withdrawal_models)
        if (withdrawals["schema"] != 1 or withdrawals["base_sha256"] != sha256(args.current.read_bytes()).hexdigest()
                or set(withdrawals["training_recordings"]) & validation_ids):
            parser.error("退出线索竞价候选须匹配现用模型，训练录像须与验收隔离")
        threadpool_limits(limits=1)
    make, training, test, encoder, info = recorded_room_context(args.data,args.room_prices,args.audit,
                    read_card_stars=True,coin_scale=checkpoint.get("coin_scale"),empirical_mean=True,seat_roles=rosters,
                    training_ids=training_ids,validation_ids=validation_ids,recombine_auction_panels=args.recombine_auction_panels)
    if as_live:
        locations = {directory.name:directory for directory in args.data}
        rosters = {} if rosters is None else rosters
        for sample in test:
            if sample.id in rosters:
                continue
            source, match = sample.id.split("/", 1)
            summary = json.loads((locations[source]/match/"summary.json").read_text(encoding="utf-8"))
            if len(seats := (summary.get("public_seat_roles") or ())) == SEATS:
                rosters[sample.id] = seats
    if checkpoint["schema"] == 2:
        encoder = RoleEncoder(encoder.categories, coin_scale=encoder.coin_scale)
    opening, step = info["最终起拍"], info["最小加价"]
    first_quote_residual = None
    if args.first_quote_residual:
        from mumu_clue_uncertainty import ResidualCalibration
        from mumu_market_behavior import wallet_records

        replay_calibration = json.loads(args.first_quote_residual.read_text(encoding="utf-8"))["场次"][info["场次"]]
        exposed = set(replay_calibration["拟合录像"])
        all_receipts = wallet_records(args.data)
        validation_numbers = [(all_receipts.get(key,{}).get("goal_net") or {}).get("confirmed_rounds") for key in validation_ids]
        if (not exposed or exposed & validation_ids
                or any(type(number) is not int or number <= replay_calibration["拟合截止实盘局"] for number in validation_numbers)):
            parser.error("首笔估值校准的整局验收必须晚于全部拟合录像")
        first_quote_residual = ResidualCalibration(**replay_calibration["前序模型"]["pooled"])
    purchase_rankers = {}
    if args.purchase_ranking_models:
        from mumu_clue_purchase_rank import PurchaseRanker

        ranked = json.loads(args.purchase_ranking_models.read_text(encoding="utf-8"))
        exposure = set(ranked["training_recordings"]) | set(ranked["internal_validation_recordings"])
        if ((ranked["schema"], ranked["base_sha256"], ranked["room"], ranked["role"], ranked["step"])
                != (1, sha256(args.current.read_bytes()).hexdigest(), info["场次"], args.role, step)
                or exposure & validation_ids):
            parser.error("同价选购模型与场次规则、角色或现用模型不符，或接触过验收录像")
        purchase_rankers = {name:PurchaseRanker(model, step, matching_draws_only=model.get("matching_draws_only",
                                                                                         ranked.get("matching_draws_only", False)))
                            for name,model in ranked["models"].items()}
    if args.rival_cost_check and info["场次"] != "新贵场":
        parser.error("对手费用复核使用新贵场录像")
    if withdrawals and withdrawals["room"] != info["场次"]:
        parser.error("退出线索候选的训练场次与验收录像不匹配")
    royal_withdrawal = bool(withdrawals and args.royal_cap is not None and info["场次"] == "富豪场")
    if paired_with_replies and info["场次"] != "新贵场" and not (royal_withdrawal or args.royal_reply_decision or royal_tail_review):
        parser.error("本场未启用带真人跟价反应的配对复核")
    if args.royal_cap is not None and (info["场次"] != "富豪场" or args.royal_cap < opening):
        parser.error("富豪场阶段验收的上限须至少覆盖实际起拍价")
    if args.royal_current_cap is not None and args.royal_current_cap < opening:
        parser.error("富豪场现用版本上限须至少覆盖实际起拍价")
    if args.royal_focal_wallet is not None and wallet_after_entry(args.royal_focal_wallet, info["入场费"]) is None:
        parser.error("富豪场我方余额须能够支付入场费")
    use_observed_markets = (args.royal_cap is not None or paired_with_replies or
                            (args.risk_level_check or args.compare_clue_phases or args.compare_paid_clues or args.compare_free_clues or args.compare_candidate_cost
                             or args.compare_constraints
                             or args.compare_clue_content or args.rival_cost_check)
                            and info["场次"] == "新贵场")
    observed_markets = recorded_peer_markets(args.data, training, opening, step) if use_observed_markets else ()
    market_traces = tuple(trace for _, trace in observed_markets)
    rush_market_plans = None
    if args.audit_rush_market:
        samples = {row.id:row for row in training}
        rush_market_plans = {}
        for identity, trace in observed_markets:
            row = samples[identity]
            pattern = rush_pattern(row)
            if pattern is None:
                rush_market_plans[trace] = None, None
            elif pattern is not False and row.rush_seat in (1, 2, 3):
                rush_market_plans[trace] = pattern, row.rush_seat
    if args.replay_observed_clock and not market_traces:
        parser.error("真人跟价主要验收缺少可核实的较早对手报价录像")
    if args.preserve_observed_bid_amounts and not market_traces:
        parser.error("保留实录报价金额需要可核实的对手报价录像")
    if paired_with_replies and len(market_traces) < 8:
        parser.error("对手报价训练录像不足八局")
    market_values = ()
    if args.value_matched_opponents:
        if len(market_traces) < 8:
            parser.error("对手报价训练录像不足八局")
        training_values = {row.id:row.value for row in training}
        market_values = tuple(training_values[identity] for identity, _ in observed_markets)
    recordings = room_replies(tuple(args.data), info["场次"], opening, step)
    train_ids, test_ids = ({p.id for p in group} for group in (training, test))
    royal_tail_offset = None
    if args.royal_tail_calibration is not None:
        from mumu_market_behavior import wallet_records

        calibration = json.loads(args.royal_tail_calibration.read_text(encoding="utf-8"))
        royal_tail_offset = calibration["整体历史P10偏差倍率"]
        receipts = wallet_records(args.data)
        test_numbers = [(receipts.get(key, {}).get("goal_net") or {}).get("confirmed_rounds") for key in test_ids]
        if (not isfinite(royal_tail_offset) or royal_tail_offset <= 0
                or test_ids.intersection(calibration["拟合录像"])
                or any(type(number) is not int or number <= calibration["拟合截止实盘局"] for number in test_numbers)):
            parser.error("低端修正须为正，且整局验收须晚于全部校准录像")
    royal_layout_history = {}
    if args.compare_royal_layout:
        from mumu_elite_forecast_review import settled_layout_profile

        sources = {folder.name:folder for folder in args.data}
        for sample in training:
            source, match = sample.id.split("/", 1)
            settled = json.loads((sources[source]/match/"summary.json").read_text(encoding="utf-8"))
            if (layout := settled_layout_profile(settled)) is not None:
                royal_layout_history[sample.id] = layout
        if len(royal_layout_history) < 12:
            parser.error("训练录像中至少需要十二局完整结算盘面")
    elite_grade_prior = None
    if args.elite_grade_counts:
        if info["场次"] != "新贵场":
            parser.error("S和Z件数估值对照只用于新贵场")
        sources = {folder.name: folder for folder in args.data}
        summaries = (json.loads((sources[folder]/match/"summary.json").read_text(encoding="utf-8"))
                     for folder, match in (sample.id.split("/", 1) for sample in training))
        elite_grade_prior = EliteGradePrior(summaries)
    held_purchase_panels, held_peer_markets = {}, {}
    if args.held_purchase_menus:
        from mumu_elite_rollout import recorded_events

        sources = {folder.name: folder for folder in args.data}
        for sample in test:
            folder, match = sample.id.split("/", 1)
            summary_path = sources[folder]/match/"summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("lobby_role") != args.role:
                continue
            panels = observed_purchase_panels(recorded_events(summary_path, recover_auction_receipts=False))
            if panels:
                held_purchase_panels[sample.id] = panels
        held_peer_markets = dict(recorded_peer_markets(args.data, test, opening, step, include_focal_history=True))
        if not held_purchase_panels:
            parser.error("录像里没有该角色可核对的本人选购牌组")
    recent_peer_markets = None
    value_replies = None
    recent_price_replies = None
    if args.royal_recent_market is not None:
        recent_peer_markets = preceding_peer_markets(args.data, info["场次"], opening, step, test_ids, args.royal_recent_market)
        if set(recent_peer_markets) != test_ids or any(len(tapes) < 8 for tapes in recent_peer_markets.values()):
            parser.error("部分留出盘面缺少八段更早的完整对手报价录像")
        if args.royal_value_replies:
            _, value_replies = price_conditioned_reply_models(recent_peer_markets, opening, step)
            if set(value_replies) != test_ids:
                parser.error("部分留出盘面缺少足够的先前实录跟价")
    if args.elite_value_replies:
        elite_reply_tapes = preceding_peer_markets(args.data, info["场次"], opening, step, test_ids, 25)
        recent_price_replies, value_replies = price_conditioned_reply_models(elite_reply_tapes, opening, step, compare_absolute=True)
        if set(value_replies) != test_ids or any(len(tapes) < 20 for tapes in elite_reply_tapes.values()):
            parser.error("部分新贵场留出盘面缺少足够的先前对手录像及真实跟价")
    forecasts = None
    if args.held_live_forecasts:
        from mumu_elite_rollout import EliteRollout

        rollout = EliteRollout(args.held_live_forecasts, args.held_live_forecasts.parent)
        forecasts = archived_final_forecasts(args.data, rollout, make, training, test, encoder, info,
                                             use_logged_samples=args.joint_forecast_replies or forecast_replay)
        if len(forecasts) < 8:
            parser.error("可回放本人首笔报价前估值的独立盘面不足八局")
    execution_profiles = {}
    execution_records = None
    legacy_execution_samples = 0
    if args.execution_samples:
        observations = json.loads(args.execution_samples.read_text(encoding="utf-8"))["逐笔"]
        explicit = [row.get("明确决定到提交用时") for row in observations if row["对局"] in train_ids
                    and "明确决定到提交用时" in row]
        legacy = [row.get("首个决策到确认用时") for row in observations if row["对局"] in train_ids
                  and "明确决定到提交用时" not in row]
        legacy = [delay for delay in legacy if type(delay) in (int, float) and 0 < delay < 8]
        legacy_execution_samples = len(legacy)
        execution_delays = tuple(delay for delay in explicit if type(delay) in (int, float) and 0 <= delay <= 8)
        execution_delays += tuple(legacy)
        if len(execution_delays) < 8:
            parser.error("较早独立训练录像中可核实的报价执行耗时不足八笔")
        execution_profiles[MEASURED_EXECUTION] = execution_delays
    if args.compare_execution_routes:
        from mumu_elite_match_review import verified_execution_times

        execution_records = verified_execution_times(args.data, train_ids)
        for variant, route in ((DIRECT_EXECUTION, "直接提交"), (PREFILL_EXECUTION, "预填后提交")):
            choices = [row for row in execution_records if row["路径"] == route]
            if len({row["对局"] for row in choices}) < 8:
                parser.error(f"训练录像中{route}的已核实耗时不足八个独立盘面")
            execution_profiles[variant] = tuple(row["明确决定到提交用时"] for row in choices)
        execution_profiles[MEASURED_EXECUTION] = tuple(row["明确决定到提交用时"] for row in execution_records)
        if execution_replay:
            execution_profiles[LEGACY_EXECUTION] = tuple(row["首个决策到确认用时"] for row in execution_records)
    recent_rush = preceding_rush_profiles(args.data, info["场次"], opening, step, test_ids) if args.recent_opponent_rushes else None
    if recent_rush is not None and set(recent_rush) != test_ids:
        parser.error("独立留出盘面中有无法按已核实结算时间排序的录像")
    train_recordings = [row for row in recordings if row.identity in train_ids]
    focal_replies = focal_ratio_replies = None
    early_peer_market = None
    if args.reactive_peer_check:
        from mumu_reply_windows import fit_profile

        actual_leads = [case for row in train_recordings for case in row.cases if case.lead_seat == 0]
        markups = tuple(case.reply.markup for case in actual_leads if case.reply and case.reply.markup >= step)
        if len(actual_leads) < 12 or len(markups) < 5:
            parser.error("训练录像中本人领先及实际发生的跟价样本不足")
        focal_profile_mode = args.reactive_peer_profile or "price_clock_bidders"
        focal_replies = fit_profile(actual_leads, focal_profile_mode, censor_deadline=True), markups
        if args.compare_focal_ratio:
            prices = {sample.id:sample.value for sample in training}
            ratio_leads = [replace(case, price=round(1_000_000 * case.price / prices[case.recording]))
                           for case in actual_leads]
            focal_ratio_replies = fit_profile(ratio_leads, focal_profile_mode, censor_deadline=True), markups
        if args.compare_final_timing:
            peers = early_peer_leads(train_recordings)
            peer_markups = tuple(case.reply.markup for case in peers if case.reply and case.reply.markup >= step)
            if len({case.recording for case in peers}) < 8 or len(peer_markups) < 5:
                parser.error("较早倒计时的对手跟价实录不足")
            early_peer_market = fit_profile(peers, focal_profile_mode, censor_deadline=True), peer_markups
    ordinary_tables = []
    if args.recorded_ordinary:
        from mumu_market_behavior import verified_tables, wallet_records

        if info["场次"] != "大众场":
            parser.error("当前实录常规对手仅使用大众场资料")
        ordinary_tables = verified_tables(args.data, training, wallet_records(args.data), step)
        if len(ordinary_tables) < 10:
            parser.error("早期的可核实零投入录像不足十局")
    data = fit_opponent(training, train_recordings, opening, step, info["大额加价"])
    profiles = calibrated_pair(train_recordings) if args.risk_check or args.pace_check else None
    if (args.risk_check or args.pace_check) and profiles is None:
        parser.error("等待和我方领先各至少需要八条可核验基准报价")
    if args.royal_reply_decision:
        cohorts = reply_cohorts(train_recordings)
        if any(len(cases) < 12 or sum(case.reply is not None for case in cases) < 5 for cases in cohorts.values()):
            parser.error("等待和我方领先都需要至少十二条可核验报价和五次跟价")
        profiles = tuple(fit_profile(cases, "price_clock_bidders", censor_deadline=True) for cases in cohorts.values())
    pace_profiles = ReplyHazardProfile.fit_pair(reply_cohorts(train_recordings)["我方领先"]) if args.pace_check else None
    if args.pace_check and pace_profiles is None:
        parser.error("报价节奏模型所需的我方领先与追价样本不足")
    model = RecordedOpponent(data, opening, step)
    checkpoints = (args.current, args.candidate, *args.stress_candidate)
    held_panels = {profile.id:observed_auction_panels(profile) for profile in test} if args.use_held_auction_panels else None
    focal_openings = {}
    if args.clue_opening_visibility:
        for profile in test:
            available_by_round = defaultdict(dict)
            for lot in profile.clue_lots:
                if lot.round not in held_panels[profile.id] or lot.opening_visibility is None:
                    continue
                observed = lot.opening_visibility[:1] if args.clue_opening_visibility == "direct" else lot.opening_visibility
                available_by_round[lot.round][lot.slot] = min((t for t in observed if t is not None), default=None)
            focal_openings[profile.id] = available_by_round
    content_windows = recorded_content_competition(training) if args.clue_content_competition else None
    purchase_timings, purchase_receipts = (recorded_purchase_timing(args.data, training)
                                          if args.compare_purchase_rechecks else (None, ()))
    profit_samples = defaultdict(list) if args.profit_samples else None
    result, rush, market_audit = evaluate_policies(make, test, training, info, encoder, checkpoints,
                                    args.role, args.repeat, model, iterative=args.iteration_check,
                                    rosters=rosters, reply_profiles=profiles, release_check=args.release_check,
                                    guard_first_bid=args.guard_first_bid, spending_check=args.spending_check,
                                    role_comparison=args.role_comparison, role_candidates=args.role_candidate,
                                    role_spending=args.role_spending,
                                    calibrated_width=args.value_width_check,
                                    bid_size_check=args.bid_size_check, tail_check=args.tail_check, pace_profiles=pace_profiles,
                                    low_spend_roles=args.low_spend_roles, rush_wait_width=args.rush_buy_wait_check,
                                    ordinary_market_traces=tuple(table.trace for table in ordinary_tables),
                                    release_forecast_width=args.release_forecast_width, bid_size_width=args.bid_size_forecast_width,
                                    own_rush_width=args.own_rush_check, own_rush_profiles=recent_rush,
                                    rush_information_check=args.rush_information_check,
                                    compare_rebid_tail=args.compare_rebid_tail,
                                    clue_withdrawal_models=withdrawals["models"] if withdrawals else None,
                                    compare_royal_reply_decision=args.royal_reply_decision,
                                    risk_level_check=args.risk_level_check,
                                    compare_clue_networks=args.compare_clue_networks, compare_clue_phases=args.compare_clue_phases,
                                    compare_paid_clues=args.compare_paid_clues, compare_free_clues=args.compare_free_clues,
                                    compare_clue_content=args.compare_clue_content,
                                    compare_candidate_cost=args.compare_candidate_cost,
                                    compare_contested_clue_margin=args.compare_contested_clue_margin,
                                    compare_auction_panels=args.compare_auction_panels,
                                    held_auction_panels=held_panels,
                                    observed_clue_auction_clock=args.observed_clue_auction_clock,
                                    content_clue_windows=content_windows,
                                    royal_cap=args.royal_cap, royal_opening_baseline=args.royal_opening_baseline,
                                    royal_current_cap=args.royal_current_cap, royal_focal_wallet=args.royal_focal_wallet,
                                    recorded_market_traces=market_traces, rival_cost_check=args.rival_cost_check,
                                    recorded_market_values=market_values, execution_profiles=execution_profiles,
                                    archived_forecasts=forecasts, focal_replies=focal_replies,
                                    role_reply_odds=args.role_reply_odds,
                                    role_free_rebid_limit=args.role_free_rebid_limit,
                                    observed_clue_competition=args.recorded_clue_competition,
                                    compare_constraints=args.compare_constraints,
                                    preserve_market_prices=args.preserve_observed_bid_amounts,
                                    current_avoids_paid_outlines=args.current_avoids_paid_outlines,
                                    early_peer_market=early_peer_market, royal_stay_check=args.royal_stay_check,
                                    recent_peer_markets=recent_peer_markets, value_replies=value_replies,
                                    recent_price_replies=recent_price_replies, quiet_risk_check=args.elite_quiet_risk_check,
                                    conditional_return_check=args.elite_conditional_return_check,
                                    compare_evidence_width=args.compare_evidence_width, wait_final_check=args.wait_final_check,
                                    late_reply_odds=args.late_reply_odds, terminal_tail_guard=args.terminal_tail_guard,
                                    clue_pressure=args.clue_competition_pressure, contested_clue_margin=args.contested_clue_margin,
                                    clue_auction_replay=args.clue_auction_replay, focal_clue_openings=focal_openings,
                                    observed_clue_own_actions=args.observed_clue_own_actions,
                                    paid_purchase_support=paid_support, audit_recorded_clock=args.audit_recorded_clock,
                                    replay_observed_clock=args.replay_observed_clock, rush_market_plans=rush_market_plans,
                                    focal_ratio_replies=focal_ratio_replies,
                                    royal_layout_history=tuple(royal_layout_history.values()),
                                    royal_tail_offset=royal_tail_offset, purchase_slot_ablation=args.purchase_slot_ablation,
                                    purchase_rankers=purchase_rankers, purchase_recorded_only=args.purchase_recorded_only,
                                    evidence_alignment=args.evidence_alignment, first_quote_residual=first_quote_residual,
                                    grade_conditioned_final=args.grade_conditioned_final,
                                    animated_increment=args.animated_final_quotes,
                                    first_risk_limit=args.compare_first_risk_limit,
                                    purchase_clock=args.compare_purchase_clock, purchase_timings=purchase_timings,
                                    restrict_final_bid=not args.remove_final_risk_and_window,
                                    clue_buy_limit=args.clue_buy_limit, profit_samples=profit_samples,
                                    elite_grade_prior=elite_grade_prior, purchase_rank_base_order=args.purchase_rank_base_order,
                                    held_purchase_panels=held_purchase_panels, held_peer_markets=held_peer_markets)
    if args.profit_samples:
        args.profit_samples.parent.mkdir(parents=True, exist_ok=True)
        pending = args.profit_samples.with_suffix(".tmp")
        pending.write_text(json.dumps({"字段":["盘面", "随机种子", "策略", "净收益"], "按对手分组":profit_samples},
                                      ensure_ascii=False, separators=(",", ":"))+"\n", encoding="utf-8")
        pending.replace(args.profit_samples)
    reserved_recordings = [row for row in recordings if row.identity in test_ids]
    report = {"场次":info["场次"], "角色":args.role, "激进对手模式":EXTREME_STYLES,
              "训练录像":[p.id for p in training], "留出录像":[p.id for p in test],
              "盲盒总价训练分布":forecast_quantiles(p.value for p in training),
              "录像抢拍分布":dict(rush), "对手拟合领先报价":len(data["all_leads"]),
              "开价时间样本":len(data["opening_samples"]),
              "普通对手大跳价率样本":{"有大跳":data["large_jump_games"],"有完整报价":data["visible_market_games"]},
              "已知对手角色的留出席位":sum(name is not None for p in test
                                  for name in (rosters or {}).get(p.id, (None,)*SEATS)[1:]),
              "跟价概率留出检验":check_replies(model,reserved_recordings,step),
              "配对结果":result, "对手模型":data}
    if args.wait_final_check:
        report["终拍等待对照"] = "同盘面、同席位、同线索模型和费用规则。等待组仅禁用本人终拍出价。真人录像和拟合模型用于模拟反应，反事实补偿差只在指定对手模型下成立。"
    if args.compare_first_risk_limit is not None:
        report["首笔风险门槛对照"] = {"现用门槛": .225, "对照门槛": args.compare_first_risk_limit,
                                    "口径": "固定盘面、角色、线索策略和对手，核实终拍前各项操作完全一致。"}
    if args.compare_purchase_clock is not None:
        report["选购倒计时对照"] = {"录像倒计时秒": args.compare_purchase_clock,
                                  "候选模型时钟输入": min(24, ceil(args.compare_purchase_clock * 24 / 30)),
                                  "口径": "只替换本人选购特征。等待、再次选购和其他阶段使用原仿真逻辑。"}
    if purchase_timings is not None:
        report["选购等待重算"] = {"口径": "从拟合录像抽同轮起始时钟与他席结束时点，仅替换我方选购时序。重算最早在等候一秒后、最晚到他席结束或余三秒。",
                                  "各轮选购时钟样本": {turn: len(rows) for turn, rows in purchase_timings.items()},
                                  "已核实回执样本": len(purchase_receipts), "回执时长中位数秒": median(purchase_receipts)}
    if args.late_reply_odds:
        report["五秒后跟价压测"] = {"跟价赔率倍率":args.late_reply_odds,
                               "口径":"本人领先头五秒的跟价范围不变。只提高前五秒无人跟价后、剩余倒计时内跟价的赔率。"}
    if args.recorded_clue_competition:
        report["竞价对手"] = {"训练录像可用于拟合的拍卖窗口数":
                            {round_:len(windows) for round_, windows in recorded_clue_competition(training).items()},
                            "口径":"同轮三席三卡一起抽样，报价继续按该卡的起拍价逐档增加。"}
    if args.clue_auction_replay is not None:
        report["竞价对手"]["时序"] = {"整手连续等待后仍继续到时限":True,
                                      "按实录时间逐档开放对手报价":args.clue_auction_replay == "timed",
                                      "无法匹配实录时序":"从开始即可报到同一张卡的已核实最高价"}
    if args.clue_opening_visibility:
        slots = [when for match in focal_openings.values() for window in match.values() for when in window.values()]
        report["竞价对手"]["我方报价可见性"] = {"口径":args.clue_opening_visibility, "录像槽位":len(slots),
                                           "在关窗前证实起拍价的槽位":sum(when is not None for when in slots)}
    if content_windows is not None:
        coverage = Counter(round_ for panels in (held_panels or {}).values() for round_, cards in panels.items()
                           if tuple(sorted(auction_content(card.rule) for card in cards)) in content_windows[round_])
        report["竞价对手"]["按内容重排报价"] = {
            "口径":"优先抽对应回合和三卡内容组合的历史记录，按同类卡起拍价的顺序对应档位。缺少匹配时沿用按槽位抽样。",
            "训练样本数":{r:sum(map(len, groups.values())) for r, groups in content_windows.items()},
            "匹配到历史组合的留出完整牌组数":dict(coverage),
        }
    if args.preserve_observed_bid_amounts:
        report["保留录像报价金额"] = "对手到原录像的出价时点后可报真实档位，受当前领先价、余额及报价次数限制。"
    if args.audit_recorded_clock:
        report["终拍录像时点复核"] = (
            "仅改场上领先人、领先价及一轮内的时点均和录像吻合时的跟价等待，按录像原来的绝对时点出价。"
            "各组共用已冻结的现用策略和随机种子。逐次收支可与对应实盘结算核对。")
        report["逐盘逐种子收支"] = market_audit
    if args.replay_observed_clock:
        report["主要验收对手"] = REACTIVE_RECORDED_OPPONENTS
        report["录像跟价时点"] = "领先人、领先价和一轮内的时点相符时保留该笔实录跟价的绝对时点。"
    if args.compare_focal_ratio:
        from mumu_reply_windows import assess_focal_value_replies

        report["本方领先后的对手反应"] = {
            "训练本人领先报价数":len(actual_leads),
            "录像目录顺序":[str(folder.resolve()) for folder in args.data],
            "口径":"三组沿用同一批已核实本人领先录像，比较用绝对报价、报价占箱价的比例或两者预测概率各占一半。"
                   "跟价幅度沿用同一批实录，真实箱价仅用于模拟对手，报价策略使用自己可见的线索。",
            "实际跟价留出评分":assess_focal_value_replies(
                [case for row in reserved_recordings for case in row.cases],
                {sample.id:sample.value for sample in test}, focal_replies[0], focal_ratio_replies[0]),
        }
        report["逐盘逐种子收支"] = market_audit
    if args.audit_rush_market:
        report["抢拍与终拍对照"] = {
            "口径":"各方案按同一时序样本和随机数决定是否以及何时抢拍。同桌方案从符合此条件的真人录像选取抢拍者和终拍动作，"
                    "优先同阶段，其次同为抢拍或未抢拍。只校准席位的方案保持基线抽中的终拍录像不变，"
                    "优先沿用录像中的抢拍席，缺失时按历史抢拍者的终拍排名抽席位。",
            "核实为抢拍的历史对手录像":sum(pattern is not None for pattern, _ in rush_market_plans.values()),
            "核实为未抢拍的历史对手录像":sum(pattern is None for pattern, _ in rush_market_plans.values()),
        }
        report["逐盘逐种子收支"] = market_audit
    if recent_peer_markets is not None:
        report["富豪场按时序更新的对手报价"] = {"历史窗口上限":args.royal_recent_market,
            "口径":"对手录像逐盘只使用更早已结算且我方全程未报价的完整记录。已结束的留出局可用于更晚盘面的对手估计。各策略共用同一份历史。",
            "逐盘来源":{match:[identity for identity, _, _ in tapes] for match,tapes in recent_peer_markets.items()}}
    if args.royal_value_replies:
        report["富豪场箱价条件跟价"] = {"口径":"用此前对手领先且我方未报价的录像拟合有新领先报价时的等待时间，输入为报价占潜在盒值的比例、剩余时间和竞拍席数。箱价只供模拟对手环境采样，决策模型仍只见盘面与线索。每盘策略共用同一套跟价模型。",
            "逐盘已观察到的跟价样本数":{match:len(data[1]) for match,data in value_replies.items()}}
    if args.elite_value_replies:
        report["新贵场近期实录跟价对照"] = {
            "口径":"我方领先前共用原有录像对手。之后的两个跟价模型共用每盘此前的最多25个被动录像，改变拟合用报价的表示。潜在箱价只用于模拟对手环境，策略输入仍来自可见盘面。",
            "逐盘来源":{match:[key for key,_,_ in tapes] for match,tapes in elite_reply_tapes.items()},
            "逐盘已观察到的跟价样本数":{match:len(data[1]) for match,data in value_replies.items()}}
    if args.elite_quiet_risk_check:
        report["报价风险条件对照"] = "沿用现用线索、报价时段和22.5%风险门槛。已有领先价时，候选按没人继续加价的概率重加权自己报价前的估值，其他终拍收益计算沿用现用策略。"
    if args.elite_conditional_return_check:
        report["终拍条件收益对照"] = "沿用现用线索和22.5%中标亏损门槛。以报价前的每个可能盒值分别计算对手跟价、静默成交和未中标补偿，再按估值分布求平均。额外档位只比较屏幕上可用且剩余至少三秒的动作。"
    if args.compare_constraints:
        report["约束对照"] = {"角色和模型固定":True, "对手报价时间线训练样本数":len(observed_markets),
                            "比较":[OLD_CLUE_AUCTION_LIMIT, NO_CLUE_PURCHASE_LIMIT, EARLIER_FINAL_QUOTES, NO_FIRST_RISK_LIMIT]}
    if early_peer_market is not None:
        from mumu_reply_windows import assess

        early_held = early_peer_leads(reserved_recordings)
        labels = {"我方晚段资料外推":focal_replies[0], "对手早段实录校准":early_peer_market[0]}
        checks = {label:lambda case, elapsed, horizon, profile=profile: profile.chance(
            case.price, case.clock, case.bidders, elapsed, horizon) for label, profile in labels.items()}
        report["早段跟价校准"] = {"判定秒数":LIVE_FINAL_WINDOW, "训练对手领先数":len(peers),
            "训练盘面":len({case.recording for case in peers}), "训练可核实跟价档位数":len(peer_markups),
            "仅提前低风险首笔":"剩余14秒时开始检查。10秒以前只比较对手已开价、我方尚未报价、估计中标亏损概率不高于5%的报价。",
            "实录留出窗":{f"{int(span)}秒":assess(early_held, checks, elapsed=0., horizon=span,
                baseline="我方晚段资料外推") for span in (3., 5., 10.)},
            "口径":"用未参与出价的真实对局拟合他席早段跟价，并将其作为我方提前领先的近似。"}
    if args.release_check:
        report["现用模型SHA256"] = sha256(args.current.read_bytes()).hexdigest()
        report["候选模型SHA256"] = sha256(args.candidate.read_bytes()).hexdigest()
        report["报价与线索限价"] = {"终拍亏损概率门槛":not args.remove_final_risk_and_window,
                                    "最后确认出价时间窗秒":None if args.remove_final_risk_and_window else LIVE_FINAL_WINDOW,
                                    "选购严格低于原价倍数":args.clue_buy_limit}
        comparison = ("固定角色、权重和首笔保护，只改允许报价的起始时间" if args.compare_final_timing else
                      "固定角色、报价限制和终拍规则，仅替换线索决策权重")
        if execution_replay:
            comparison = "固定模型、首笔保护及线索操作，只改变决定到提交之间的执行耗时。"
        if forecast_replay:
            comparison = "固定模型、线索操作及真人报价反应，比较仿真估值、加入实盘参考区间和完整实盘报价前估值。"
            report["逐盘逐种子收支"] = market_audit
        if args.compare_rebid_tail:
            comparison = "固定现用模型及估值，比较从第二笔或第三笔开始限制中标最差一成平均亏损为一个报价档位。"
        if withdrawals:
            comparison = "现用模型和终拍。只在现用模型提出继续追同一条线索、且候选估计继续追的收益低于退出时退出。仍可选择其他线索。"
            report["退出线索竞价候选SHA256"] = sha256(args.clue_withdrawal_models.read_bytes()).hexdigest()
        if args.royal_reply_decision:
            comparison = "固定报价上限、估值、线索、首笔和尾损保护。只将终拍收益比较中的统一跟价概率换为按绝对报价、倒计时和竞拍人数拟合的条件概率。"
            report["富豪场决策跟价拟合"] = {label:len(cases) for label, cases in cohorts.items()}
        if args.compare_auction_panels:
            comparison = "固定角色、线索和终拍策略，同盘比较逐卡抽取、整组复用和按实测频数重新搭配。"
            report["竞价发牌独立复核"] = {
                "口径":"训练和留出均按同轮三张牌同时出现且两帧以上一致统计。频率距离越小，单卡分布越接近留出。",
                "各回合":auction_panel_fit(training, test)}
        if args.purchase_slot_ablation:
            comparison = "固定模型和终拍，比较六种卡片排列平均评分、固定买入与价格只重排，以及先按卡片内容统一排列。"
        if args.elite_grade_counts:
            comparison += "品质件数候选只以当时已确认的线索和训练组完整结算盘面修正估值，沿用原报价风控。"
            report["品质件数模型训练盘面"] = len(elite_grade_prior.pools[None])
        if args.purchase_ranking_models:
            comparison = "候选用共享模型逐张预测线索对整局净收益的影响。"
            if any(ranker.against_wait for ranker in purchase_rankers.values()):
                comparison += "逐卡比较买入与等待，满足收益门槛时才买。"
            else:
                comparison += "沿用原策略的买入和价格决定，仅重排同价卡。"
            if args.purchase_slot_ablation:
                comparison += "另对照六种排列取均分的两种选卡方式。"
            report["同价排序候选SHA256"] = sha256(args.purchase_ranking_models.read_bytes()).hexdigest()
            report["同价卡买入判断"] = args.purchase_rank_base_order
        if args.purchase_slot_ablation or args.purchase_ranking_models:
            report["选购隔离核验"] = "各候选沿用现用终拍决策。每个未改变选购动作的分支强制要求整局报价、收支及费用完全相同。"
        if args.held_purchase_menus:
            report["原录像采购菜单"] = {key: sorted(panels) for key, panels in held_purchase_panels.items()}
            report["复用同局对手报价的盘面"] = sorted(held_peer_markets)
            report["同局对手报价包括我方历史报价的盘面"] = sorted(
                key for key, trace in held_peer_markets.items() if any(offer.seat == 0 for offer in trace.offers)
            )
        if args.evidence_alignment:
            comparison = "保持权重、估值中心和终拍决策函数。分别只在线索阶段、仅终拍和两处都加上实盘证据输入的一单位。"
            report["估值证据对照"] = {"模拟盘面证据": "线索贡献", "实盘证据": "1加线索贡献",
                                    "终拍前动作核验": "只改终拍证据时，每个重复盘面的前置动作必须完全一致"}
        if args.first_quote_residual:
            comparison = "各策略均使用与实盘一致的证据输入。分别校准首笔报价的亏损概率、尾部损失、预期收益及组合，终拍前操作必须完全一致。"
            report["首笔估值留出核验"] = {"拟合截止总局号":replay_calibration["拟合截止实盘局"],
                                       "拟合录像":replay_calibration["拟合录像"],
                                       "替代固定放宽方案":"直接使用经验尾部，并保留当前尾损额度和亏损概率限制",
                                       "首笔以外":"冻结原策略及终拍尾损保护"}
        if args.grade_conditioned_final:
            comparison = "首笔和跟价分别比较以同品质均价为参照的估值，保持两道风险保护及终拍前决策。所有组按实盘口径使用线索证据。"
        if args.animated_final_quotes is not None:
            comparison = "只比较终拍控制。对照瞬时报价、需要等待金额滚动的固定提交，以及领先时先加一档。各组保留实盘风险门槛。"
            report["调价动画和报价复核"] = {"每档动画秒":args.animated_final_quotes,
                                      "确认复核秒":UI_TIMING.confirm_seconds, "对手轮转秒":.125,
                                      "取样边界": "领先预填和出价都仍需看到价格合规；模拟只衡量固定金额路径。"}
        report["发布验收口径"] = {"对比内容":comparison,
                                  "按实录频数重组竞价卡":args.recombine_auction_panels,
                                  "跳过纯轮廓付费选购":args.current_avoids_paid_outlines,
                                  "首笔风险保护":args.guard_first_bid,
                                  "终拍估值区间倍率":args.release_forecast_width,
                                  "本人会等待抢拍购买线索":info["场次"] in ("新贵场", "富豪场"),
                                  "线索决策激进度":{label:LIVE_PROFIT_AGGRESSION.level if model.get("heterogeneous_aggression") else 50
                                                   for label,model in (("现用", checkpoint), ("候选", torch.load(
                                                       args.candidate, weights_only=True, map_location="cpu")))},
                                  "额外比较候选关闭独立线索收益网络及现用模型搭配候选线索收益网络":
                                      args.compare_clue_networks,
                                  "比较付费线索的额外收益门槛":args.compare_candidate_cost,
                                  "说明":"在独立录像盘面上模拟不同线索选择及其后续过程。"}
        if args.observed_clue_own_actions:
            report["发布验收口径"]["本人动作历史"] = "线索模型只读取已经提交的本人操作，等待仍保留在对局流水。"
        if held_panels is not None:
            report["留出录像竞价牌"] = {
                "口径":"各策略使用留出录像已核实的竞价卡内容及起拍价。答案按模拟盘面生成，缺少完整三张牌的回合沿用训练发牌池。",
                "已核实的各轮牌组数":dict(Counter(round_ for panels in held_panels.values() for round_ in panels)),
            }
        if args.observed_clue_auction_clock is not None:
            report["发布验收口径"]["线索竞价时钟"] = {
                "首个可读秒数":args.observed_clue_auction_clock,
                "折算方法":"按模拟竞价轮转的剩余决策机会线性折算秒数，再按实盘方法生成模型时钟特征。小于三秒不给我方新的线索报价机会。",
            }
        if args.reactive_peer_check:
            report["发布验收口径"]["录像对手"] = {"前序终拍录像数":len(observed_markets),
                "用于拟合跟价的本人领先窗口":len(actual_leads), "已读取跟价档位":len(markups),
                "按真实盒值匹配":args.value_matched_opponents, "保留录像报价金额":args.preserve_observed_bid_amounts}
        if args.compare_clue_phases:
            report["发布验收口径"].update({"额外分别替换选购和竞价线索":True,
                                      "角色及终拍规则固定":True,
                                      "录像节奏对手来源":[identity for identity, _ in observed_markets],
                                      "额外收益口径":"两阶段同时换权重的净增量，减去只换选购和只换竞价各自的净增量。"})
        if args.compare_paid_clues:
            report["发布验收口径"].update({"只换付费决策":"有合法的免费卡时整次选购使用现用权重。",
                                      "录像节奏对手来源":[identity for identity, _ in observed_markets]})
        if paid_support is not None:
            report["发布验收口径"]["对比内容"] = (
                "仅在不存在免费线索且所有可选付费卡同价时，按训练录像覆盖的回合和价格使用候选权重。"
                "此对照用于测试录像样本范围内的策略变化。")
            report["发布验收口径"]["可采用候选的付费选购"] = [
                {"回合":turn, "价格":fee, **counts} for (turn, fee), counts in sorted(paid_support.items())]
        if args.compare_free_clues:
            report["发布验收口径"]["只换免费线索"] = (
                "现用策略已选免费时，才改在当时可取得的免费线索中挑选。"
                "付费、等待和终拍仍由现用策略根据各分支当时所见信息决定。")
            report["发布验收口径"]["只换未付费时的选购决定"] = (
                "可选线索全部免费时，另行比较候选决定选哪一张，或把免费名额留到以后。")
        if args.compare_clue_content:
            report["发布验收口径"].update({"线索内容对照":"分别测试跳过仅显示轮廓的付费选购或线索竞价。金额竞价候选仅可添加未确认且能推导金额的卡。",
                                      "录像节奏对手来源":[identity for identity, _ in observed_markets]})
        if args.compare_candidate_cost:
            report["发布验收口径"].update({"续训付费门槛":[.5, 1.],
                                      "门槛计价":"额外费用只用于评估线索是否值得。结算仍使用实际报价。",
                                      "录像节奏对手来源":[identity for identity, _ in observed_markets]})
        if args.compare_contested_clue_margin:
            report["发布验收口径"]["争价线索门槛"] = "仅同轮同一条线索出现至少两次不同的他人报价时，额外比较覆盖半份或一份当前报价。"
            report["发布验收口径"]["抽样窗口最高对手线索预算倍率"] = args.clue_competition_pressure
        if args.contested_clue_margin:
            report["发布验收口径"]["争价线索额外收益门槛"] = args.contested_clue_margin
        if args.royal_cap is not None:
            report["发布验收口径"].update(
                {"对比内容": comparison if royal_withdrawal or args.royal_reply_decision else "富豪场首笔风险保护和阶段报价上限下的候选策略",
                 "富豪场报价上限": args.royal_cap, "开场价基线": args.royal_opening_baseline,
                 "现用版报价上限": args.royal_current_cap, "富豪场入场费": info["入场费"],
                 "用于复现对手节奏的训练录像数": len(observed_markets),
                 "对手钱包": "以富豪场推荐本金作为缺少真机对手余额时的先验"})
        if args.compare_evidence_width:
            report["发布验收口径"].update({
                "对比内容": "同盘、同角色、同对手、同线索动作，比较终拍估值按证据缩小历史偏差的程度。",
                "说明": "使用独立录像还原盘面，并模拟四席报价和结算。箱价分布只用较早对局估计，按钮耗时采用仿真节拍。",
                "现用版报价上限": args.royal_cap,
                "线索收窄指数": {CURRENT: .5, **ROYAL_EVIDENCE_EXPONENTS}})
        if args.compare_royal_layout:
            report["相似盘面终拍对照"] = {
                "已冻结历史盘面":list(royal_layout_history),
                "我方开局余额":args.royal_focal_wallet,
                "口径":"只用终拍前已见的轮廓、品质、全箱件数和最高品质找相似已结算盘面。候选各保留一半原估值和相似盘面估值，"
                      "分别只加一项尾损检查，或用于估值和终拍决策。第三个候选只在原估值给出零亏损概率时，用未收窄的估值复查尾损。"
                      "仿真没有实盘参考价，相似盘面估值下限使用已确认单件金额的合计。",
            }
        if args.royal_tail_calibration is not None:
            report["历史误差修正低端对照"] = {
                "校准报告":str(args.royal_tail_calibration.resolve()), "拟合截止实盘局":calibration["拟合截止实盘局"],
                "历史P10偏差倍率":royal_tail_offset, "我方开局余额":args.royal_focal_wallet,
                "口径":"保留候选使用的中位数及上端估值。分别测试额外检查亏损概率、以校准低端代替现用扩大区间的尾损检查、"
                      "同时用于风险与收益比较，以及仅用于收益比较。已有总价或可精算总价范围时沿用原值。"
                      "仿真没有实盘参考价，估值下限使用已确认单件金额的合计。",
            }
    if args.spending_check:
        report["线索投入复核口径"] = {"对比内容":"固定角色、报价限制、模型权重和终拍规则，逐项比较付费线索与收益门槛",
                                    "终拍估值区间倍率":args.release_forecast_width,
                                    "会等待抢拍购买线索":info["场次"] in ("新贵场", "富豪场"),
                                    "已比较额外费用门槛":checkpoint_clue_model(checkpoint) is not None,
                                    "决策变化":"比较同盘同种子下我方实际模拟报价序列，区分首笔报价变化和最终报价变化",
                                    "扣款":"竞价线索只记录实际赢得并结算的扣款",
                                    "收益门槛":"模型估算的是计入报价后的净收益，再额外扣半份或一份报价作为误差余量"}
        if spending_with_replies:
            report["线索投入复核口径"].update({"训练本人领先窗口":len(actual_leads),
                                             "训练实际跟价档位":len(markups),
                                             "跟价预测输入":focal_profile_mode,
                                             "录像节奏对手来源":[identity for identity, _ in observed_markets],
                                             "跟价反应对照":"同盘、同种子和同一份对手录像。仅在我方领先时让对手按早期真人数据跟价。"
                                                            "同序号的我方领先共享随机数；每种线索策略在两种对手下都重新运行。"})
            report["线索投入与跟价反应的配对差额"] = spending_reaction_effect(result)
        if args.royal_cap is not None:
            report["线索投入复核口径"].update(
                {"富豪场报价上限": args.royal_cap, "首笔风险保护": args.guard_first_bid,
                 "我方开局余额": args.royal_focal_wallet or "逐局录像余额",
                 "按近似盒值使用报价录像":args.value_matched_opponents,
                 "用于复现对手节奏的训练录像数": len(observed_markets),
                 "现用模型SHA256": sha256(args.current.read_bytes()).hexdigest()})
    if args.role_comparison:
        report["角色复核口径"] = {"对照角色":args.role, "对比内容":"同样的盘面、席位、线索权重与出价规则，仅替换本人角色",
                                    "首笔风险保护":args.guard_first_bid, "终拍估值区间倍率":args.release_forecast_width,
                                    "会等待抢拍购买线索":info["场次"] in ("新贵场", "富豪场"),
                                    "线索模型SHA256":sha256(args.current.read_bytes()).hexdigest()}
        if args.contested_clue_margin:
            report["角色复核口径"]["争价线索额外收益门槛"] = args.contested_clue_margin
        if args.role_candidate:
            report["角色复核口径"]["候选角色"] = args.role_candidate
        if args.royal_cap is not None:
            report["角色复核口径"].update({"阶段报价上限":args.royal_cap,
                                         "我方开局余额":args.royal_focal_wallet or "逐局录像余额"})
        if args.role_spending:
            report["角色复核口径"].update({"候选角色":args.role_spending,
                                         "对比内容":"当前与候选角色，各自可付费或只使用免费信息。固定盘面、线索权重与出价规则。"})
        if args.role_free_rebid_limit is not None:
            report["角色复核口径"]["候选只用免费信息时另测的跟价亏损概率上限"] = args.role_free_rebid_limit
        if role_with_replies:
            report["角色复核口径"].update({"训练本人领先窗口":len(actual_leads), "训练实际跟价档位":len(markups),
                                           "跟价预测输入":focal_profile_mode,
                                           "录像节奏对手来源":[identity for identity, _ in observed_markets],
                                           "角色影响口径":"模拟不同角色的技能和我方后续动作。对手跟价模型未使用我方角色身份作为输入。"})
        if args.role_reply_odds:
            report["角色复核口径"]["候选角色跟价压力测试"] = {
                "跟价赔率倍率":args.role_reply_odds,
                "说明":"仅改变候选角色领先后被跟价的概率，跟价发生时使用相同的耗时和加价档位分布。倍率是压力假设。"}
    if args.value_width_check is not None:
        report["区间校准倍率"] = args.value_width_check
    if args.bid_size_check:
        report["报价幅度口径"] = {"对照内容":"固定权重、估值宽度与对手，通过同一跟价模型选择报价上浮",
                                 "中标亏损上限":.225,"估值区间倍率":args.bid_size_forecast_width,
                                 "跟价模型记录本笔是否跳价":True}
        if bid_size_with_replies:
            report["报价幅度口径"].update({"训练本人领先窗口":len(actual_leads), "训练实际跟价档位":len(markups),
                                         "跟价预测输入":focal_profile_mode,
                                         "录像节奏对手来源":[identity for identity, _ in observed_markets],
                                         "跟价反应对照":"各策略共用早期真人报价录像。我方领先后按早期真人跟价数据生成应价。"})
        report["报价幅度实录"] = {"早期训练":observed_bid_sizes(train_recordings),
                                 "后续留出":observed_bid_sizes(reserved_recordings)}
        legacy_data = fit_opponent(training, train_recordings, opening, step, info["大额加价"], latest_jump=False)
        report["先前按上一笔跳价的跟价留出"] = check_replies(RecordedOpponent(legacy_data, opening, step), reserved_recordings, step)
    if args.tail_check:
        report["中标尾部亏损口径"] = "以当时估值的最低一成均值减去报价、线索支出和入场费，测试两档净亏预算。"
        if args.royal_cap is not None:
            report["富豪场阶段条件"] = {"报价上限":args.royal_cap, "我方开局余额":args.royal_focal_wallet,
                                       "开启首笔保护":args.guard_first_bid}
        if args.royal_stay_check is not None:
            report["富豪场阶段条件"]["留场余额"] = args.royal_stay_check
            report["富豪场阶段条件"]["按近似盒值使用报价录像"] = args.value_matched_opponents
            report["中标尾部亏损口径"] = "分别测试下调上限一档、只在上限把估值宽度扩大到1.5倍以复核风险、只在上限以较宽估值检查中标后的最差一成余额。"
        report["中标尾部亏损复核设置"] = {"终拍估值区间倍率":args.release_forecast_width,
                                        "首笔风险保护":args.guard_first_bid,
                                        "会等待抢拍购买线索":info["场次"] in ("新贵场", "富豪场")}
    if args.risk_level_check:
        report["中标亏损门槛口径"] = {"估值区间倍率":args.release_forecast_width,"当前首笔和跟价门槛":.225,
                                     "较宽门槛":.275,"新增报价尾部约束":"最差一成均值的中标净亏不超过两档。",
                                      "仅跟价放宽的额外限制":"已有本方报价才允许放宽。尾部受限版本要求最差一成平均净亏不超过一档。",
                                     "收益对比":"同一盘面、角色、对手和随机种子，记录真实模拟净额与报价序列变化。"}
        if observed_markets:
            report["录像节奏对手来源"] = [identity for identity, _ in observed_markets]
            report["录像节奏对手口径"] = "仅从训练集本方始终未报价的实录取对手报价及间隔。回放中这批对手按观察到的价格上限报出可用价格。"
            if focal_replies is not None:
                report["中标亏损门槛口径"]["录像跟价反应"] = {
                    "训练本人领先窗口": len(actual_leads), "训练实际跟价档位": len(markups),
                    "口径": "另对照本人一旦领先便按早期实录拟合的对手跟价时间和档位继续，保留同一盘面和随机种子。"}
    if args.pace_check:
        report["报价节奏复核口径"] = "两种分时段模型仅改变我方报价后的跟价预测，所有版本使用相同盘面、对手和线索权重。"
    if forecasts is not None:
        report["实盘报价前估值对照"] = {
            "盘面数":len(forecasts), "因缺可核实报价前数据排除":sorted(test_ids-forecasts.keys()),
            "估值来源":"带原始估值样本与完整报价成本的实盘日志"
                       if args.joint_forecast_replies or forecast_replay else "逐帧重算",
            "口径":"以实盘首次可合法报价时能核对的估值作为同局固定输入。所有分支用同一批可核实录像，"
                   "固定盘面、随机种子、线索策略、风险门槛和报价时间。",
            "逐盘":{key:{"可报价时间":value["event"]["timer"], "总报价成本":value["quote_cost"],
                         "实盘参考区间":value["event"].get("estimate"),
                         "估值分布":forecast_quantiles(value["forecast"]), "估值均值":round(fmean(value["forecast"])),
                         "亏损概率":round(fmean(amount < value["quote_cost"] for amount in value["forecast"]),4)}
                    for key,value in forecasts.items()}}
    if args.rival_cost_check:
        residuals = [fee for sample in training if (fee := rival_fee_residual(sample)) is not None]
        report["对手费用复核口径"] = {"对照内容":"盘面、角色、线索选择、估值、对手及中标风险限制固定，仅调整等待补偿。",
                                     "训练杂费样本数":len(residuals), "训练杂费中位数":round(median(residuals)),
                                     "录像节奏对手来源":[identity for identity, _ in observed_markets],
                                     "按箱价匹配的候选录像数":max(8,len(market_values)//3) if market_values else None,
                                     "估值区间倍率":args.release_forecast_width,
                                     "可见费用":"仅使用此前公开的抢拍席位及已付的抢拍费。",
                                     "跟价者费用":"在当时可能取得领先的他席中平均，禁止读取模拟器的私有支出。"}
        report["逐盘逐种子收支"] = market_audit
        if focal_replies is not None:
            report["对手反应对照口径"] = {"训练本人领先窗口":len(actual_leads), "训练实际跟价档位":len(markups),
                                      "跟价预测输入":focal_profile_mode,
                                      "说明":"只替换常规和录像节奏对手在本人取得领先之后的反应。"
                                             "按早期真人跟价间隔拟合，触发后由合法席位报价。保留各激进压力组作对照。"}
    if execution_profiles:
        measured = execution_profiles[MEASURED_EXECUTION]
        report["报价耗时对照口径"] = {"训练耗时笔数":len(measured), "训练耗时中位秒":round(median(measured),3),
            "使用旧版预填起点的样本数":legacy_execution_samples,
            "各节奏":{name:{"训练耗时笔数":len(samples), "训练耗时中位秒":round(median(samples),3)}
                      for name,samples in execution_profiles.items()},
            "说明":"从明确出价决定计到点击提交。直接提交和调价后提交按决定后是否仍需调价划分。"
                   "导入的旧版样本按原口径保留。报价目标变更后重新计时，回执等待单独记录。"}
        if execution_records is not None:
            report["报价耗时训练样本"] = execution_records
    if args.low_spend_roles:
        report["低投入角色复核口径"] = "固定模型、终拍规定、盘面和对手，仅切换角色和是否允许购买或竞价付费线索。"
    if args.rush_buy_wait_check is not None:
        report["抢拍后选购复核口径"] = {"对照内容":"相同盘面、对手、权重和报价规则，比较先结束选购与保留未用的购买机会",
                                     "估值区间倍率":args.rush_buy_wait_check,"首笔风险保护":args.guard_first_bid,
                                     "免费额度沿用角色技能":True,
                                     "第四轮对照":"普通等待抢拍保持原模型选择；另一组在第四轮原先选择等待时额外用免费选购。"}
    if args.own_rush_check is not None:
        report["主动抢拍口径"] = {"估值区间倍率":args.own_rush_check, "首笔风险保护":args.guard_first_bid,
                                 "富豪场报价上限":args.royal_cap, "模型SHA256":sha256(args.current.read_bytes()).hexdigest(),
                                 "可承受报价":"以早期对手最高报价的正价中位数取到最近的合法报价档位，用当时盘面的估价判断。"
                                             + ("该报价须低于等于场次上限，加上费用后亏损概率不超过22.5%，期望净额至少一档。"
                                                if not args.remove_final_risk_and_window else "计入抢拍费用后仍有正期望，且余额允许。"),
                                 "参考对照":"第二至第四轮分别比较公共线索后按风险判断，第三、四轮另测行动可用即抢拍。",
                                 "计数":"私有线索含角色效果及抢拍奖励。仅自己主动抢拍入账，对手抢拍仍按录像发生率模拟。"}
        if focal_replies is not None:
            report["主动抢拍口径"]["我方领先后跟价"] = {"拟合领先窗口":len(actual_leads), "跟价档位样本":len(markups)}
        if args.contested_clue_margin:
            report["主动抢拍口径"]["争价线索额外收益门槛"] = args.contested_clue_margin
    if args.terminal_tail_guard is not None:
        width, steps = args.terminal_tail_guard
        report["模拟终拍尾损保护"] = {"估值倍率":width, "最差一成平均净亏上限档数":steps, "中标亏损概率上限":.225}
    if args.rush_information_check:
        report["终拍线索恢复口径"] = {
            "对照内容": "在第二和第三轮实际触发我方抢拍后，保留抢拍费用、奖励、终拍时钟和公开动作。仅把同盘现用策略后来取得的线索分别补回我方、对手或两边。",
            "限制": "补回线索不重新收取费用。固定录像报价和按历史时点响应的对手，只有其报价逻辑读取线索时才会受影响。",
        }
    if recent_rush is not None:
        report["对手抢拍近期实测样本"] = {key:describe_rush_patterns(patterns) for key, patterns in recent_rush.items()}
    if ordinary_tables:
        report["常规对手实录报价来源"] = [table.sample.id for table in ordinary_tables]
        report["实录对手使用范围"] = "常规组使用较早零投入录像的报价与跟价间隔，各压力组独立运行。"
    if (args.bid_size_check or args.value_width_check is not None or args.tail_check or args.pace_check
            or args.low_spend_roles) and info["场次"] == "大众场":
        report["零投入基准口径"] = {"本席仅接受免费线索": True, "本席不报最终价": True,
                                   "大众场模拟入场费": 0, "本次模拟流拍扣款": 0,
                                   "说明":"本次专项按零投入基准比较。实际全员流拍的扣款以独立实盘记录核对。"}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
