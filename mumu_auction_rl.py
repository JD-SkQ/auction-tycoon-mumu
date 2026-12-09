"""Train four bidding agents in recorded-profile simulations. Standard library only."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from heapq import heappop, heappush
import json
from math import ceil, sqrt
from pathlib import Path
from random import Random
from statistics import fmean, pstdev, stdev

from mumu_auction_sim import (
    Aggression, BASELINES, CLUE_SIGNAL_NOISE, DEFAULT_OPENING, FINAL_ATTEMPTS, FOLD, FREE_CLUE_LIMIT, SEATS, STEP,
    SIMULATED_ENTRY_FEE, UNSOLD_PENALTY, V2,
    ClueObservation, ClueOffer, Model, Policy, Scenario, clue_tier, draw, fit, read_samples, save_report,
    settlement_profit, with_catalog_prior, with_uniform_box_value,
)
from mumu_box_value import (
    CATALOG_PATH, MATCH_FOLDERS, ValueSample, clue_totals, estimate_value, match_order, price_shapes, read_catalog, read_value_samples,
)
from mumu_bid_windows import (
    FINAL_SECONDS, LATE_BID_SECONDS, LATE_REPLY_SECONDS, ExecutionWindows, MarketOffer, counteroffer_bands,
    lead_history, price_band, recorded_windows,
)
from mumu_catalog_box import read_layouts
from mumu_clue_sim import RecordedClues
from mumu_opponent_replies import HISTORY_MODES, ReplyProfile, market_cases


ACTIONS = ("pass", "minimum", "minimum_plus_20000", "minimum_plus_100000")
CLUE_ACTIONS = ("skip", "pick_slot_1", "pick_slot_2", "pick_slot_3")
BID_OFFSETS = (0, STEP, 100_000)
State = tuple[int, ...]
TICKS_PER_SECOND = 10
THINK_TICKS = 5


def timer_band(seconds: int) -> int:
    return min(5, max(0, (seconds-1)//5))


@dataclass(frozen=True)
class Observation:
    estimate: float
    fees: int
    minimum: int
    remaining: int
    bidders: int
    wallet: int | None
    timer: int | None = None

    def legal(self) -> tuple[int, ...]:
        return (0, *(i for i, jump in enumerate(BID_OFFSETS, 1)
                     if self.remaining and (self.wallet is None or self.minimum + jump <= self.wallet - self.fees)))

    def state(self, legal: tuple[int, ...]) -> State:
        margin = int((self.estimate - self.fees - self.minimum) // 25_000)
        return (max(-10, min(12, margin)), min(18, self.minimum // 40_000),
                self.remaining, self.bidders, sum(1 << action for action in legal))


@dataclass(frozen=True)
class Decision:
    state: State
    legal: tuple[int, ...]
    action: int


class DoubleQ:
    def __init__(self):
        self.tables: tuple[dict[State, list[float]], ...] = ({}, {})
        self.visits: Counter[tuple[State, int]] = Counter()
        self.updates = 0
        self.wait_for_rival = False
        self.late_opening_seconds: int | None = None
        self.clocked = False
        self.retry_interrupted_quote = False

    def can_open(self, seconds: int | None) -> bool:
        return not self.wait_for_rival or (
            self.late_opening_seconds is not None and type(seconds) is int and 0 < seconds <= self.late_opening_seconds
        )

    def state_values(self, table: dict[State, list[float]], state: State) -> list[float] | tuple[float, ...]:
        values = table.get(state)
        if values is None and self.clocked and len(state) == 6:
            values = table.get(state[:-1])
        return values if values is not None else (0.0,) * len(ACTIONS)

    def choose(self, observation: Observation | ClueObservation, rng: Random, epsilon: float,
               *, maximum_price: int | None = None, bid_preference: float = 0) -> Decision:
        legal = observation.legal()
        state = observation.state(legal)
        if self.clocked and isinstance(observation, Observation) and observation.timer is not None:
            state += (timer_band(observation.timer),)
        allowed = legal
        if maximum_price is not None and isinstance(observation, Observation):
            allowed = tuple(action for action in legal
                            if action == 0 or observation.minimum + BID_OFFSETS[action-1] <= maximum_price)
        if epsilon and rng.random() < epsilon:
            action = rng.choice(allowed)
        else:
            left, right = (self.state_values(table, state) for table in self.tables)
            if bid_preference and isinstance(observation, Observation) and (any(left) or any(right)):
                weights = (0, 1, 1.2, 2)
                action = max(allowed, key=lambda i: left[i] + right[i] + bid_preference*weights[i])
            else:
                action = max(allowed, key=lambda i: left[i] + right[i])
        return Decision(state, allowed, action)

    def choose_follow_up(self, observation: Observation, rng: Random, epsilon: float, *,
                         reserve: int, minimum_only: bool = False) -> Decision:
        cap = max(0, round(observation.estimate) - observation.fees - reserve)
        if not minimum_only:
            return self.choose(observation, rng, epsilon, maximum_price=cap)
        choice = self.choose(observation, rng, 0, maximum_price=min(cap, observation.minimum))
        return replace(choice, action=int(1 in choice.legal))

    def choose_at_aggression(self, observation: Observation, rng: Random, aggression: Aggression, *,
                             reserve: int | None = None, minimum_only: bool = False) -> Decision:
        baseline = (self.choose(observation, rng, 0) if reserve is None else
                    self.choose_follow_up(observation, rng, 0, reserve=reserve, minimum_only=minimum_only))
        adjustment = aggression.valuation_adjustment
        if not adjustment:
            return baseline
        if reserve is not None and minimum_only:
            return self.choose_follow_up(observation, rng, 0, reserve=reserve-adjustment, minimum_only=True)
        cap = round(observation.estimate) - observation.fees - (reserve or 0) + adjustment
        if adjustment > 0 and baseline.action:
            cap = max(cap, observation.minimum + BID_OFFSETS[baseline.action-1])
        return self.choose(observation, rng, 0, maximum_price=cap, bid_preference=(aggression.level-50)/50)

    def learn(self, trajectory: list[Decision], profit: int, rng: Random) -> None:
        future = None
        for decision in reversed(trajectory):
            index = rng.randrange(2)
            selected, other = self.tables[index], self.tables[1-index]
            key, action = decision.state, decision.action
            if future is None:
                target = profit / STEP
            else:
                selector = self.state_values(selected, future.state)
                alternative = max(future.legal, key=lambda i: selector[i])
                target = self.state_values(other, future.state)[alternative]
            self.visits[key, action] += 1
            rate = .32 / sqrt(1 + self.visits[key, action] / 18)
            values = selected.get(key)
            if values is None:
                values = selected[key] = list(self.state_values(selected, key))
            values[action] += rate * (target - values[action])
            self.updates += 1
            future = decision

    def data(self) -> dict:
        rows = sorted(self.tables[0].keys() | self.tables[1].keys())
        config = {"wait_for_rival": True} if self.wait_for_rival else {}
        if self.late_opening_seconds is not None:
            config["late_opening_seconds"] = self.late_opening_seconds
        if self.clocked:
            config["clocked_market"] = True
        if self.retry_interrupted_quote:
            config["retry_interrupted_quote"] = True
        return {"algorithm": "Double Q-learning", "observation_schema": 1, "actions": ACTIONS, **config,
                "clue_actions": CLUE_ACTIONS, "clue_state_prefix": -100,
                "updates": self.updates, "rows": [[state, *(table.get(state) for table in self.tables),
                        [self.visits[state, action] for action in range(len(ACTIONS))]] for state in rows]}

    @classmethod
    def from_data(cls, raw: dict) -> DoubleQ:
        if raw["observation_schema"] != 1 or tuple(raw["actions"]) != ACTIONS:
            raise ValueError("策略模型的状态或动作定义与脚本不符")
        policy = cls()
        policy.updates = raw["updates"]
        policy.wait_for_rival = raw.get("wait_for_rival") is True
        policy.late_opening_seconds = raw.get("late_opening_seconds")
        policy.clocked = raw.get("clocked_market") is True
        policy.retry_interrupted_quote = raw.get("retry_interrupted_quote") is True
        for values, left, right, visits in raw["rows"]:
            state = tuple(values)
            for table, estimates in zip(policy.tables, (left, right), strict=True):
                if estimates is not None:
                    table[state] = estimates.copy()
            policy.visits.update({(state, i): count for i, count in enumerate(visits) if count})
        return policy


@dataclass
class Episode:
    profit: list[int]
    leader: int | None
    price: int
    trajectories: list[list[Decision]]
    bids: list[dict]
    execution_rejected: bool = False
    accepted_counteroffer: bool = False
    own_confirmations: int = 0
    bidding_seats: frozenset[int] = frozenset()
    minimum_submissions: int = 0
    minimum_increase: int = 0


@dataclass(frozen=True)
class Opponent(Policy):
    preferred_jump: int = 0


@dataclass(frozen=True)
class StagedBid:
    target: int
    prefill_ready: int
    confirm_started: int | None
    confirm_at: int
    action: str


def play_clocked_episode(scenario: Scenario, learning: DoubleQ, opponents: tuple[Policy | None, ...],
                         rng: Random, *, epsilon: float, log: bool, one_own_bid: bool,
                         execution: ExecutionWindows, decision_seeds: tuple[int, ...] | None = None,
                         replay_first_bid: bool = False) -> Episode:
    if scenario.market_offers is None:
        raise ValueError("按时间模拟拍卖需要完整的开价与对手报价记录")
    first_own = next((offer for offer in scenario.market_offers if offer.seat == 0), None) if replay_first_bid else None
    observed = [(round(offer.seconds*TICKS_PER_SECOND), offer.seat, offer.price)
                for offer in scenario.market_offers if opponents[offer.seat] is not None or offer is first_own]
    offers = iter(observed)
    next_offer = next(offers, None)
    pending = []
    pending_seats = set()
    attempted = set()
    prior_observations = [None] * SEATS
    attempts = [FINAL_ATTEMPTS] * SEATS
    trajectories = [[] for _ in range(SEATS)]
    bids = []
    bidders = set()
    lag = [execution.lag_steps(rng.random()) for _ in range(SEATS)]
    actor_rngs = (rng,) * SEATS if decision_seeds is None else tuple(Random(seed) for seed in decision_seeds)
    leader, price = None, 0
    now = think_at = 0
    deadline = (execution.opening_timer or FINAL_SECONDS)*TICKS_PER_SECOND
    first_observation = ceil((execution.first_observation_seconds or 0)*TICKS_PER_SECOND)
    rejected = False
    retry_floor = None
    own_bid_at = None
    own_bid_price = 0
    own_reply_clock = None
    own_reply_bidders = 0
    own_reply_history = None
    visible_leads: list[MarketOffer] = []
    track_leads = execution.reply_profile is not None and execution.reply_profile.uses_history
    staged_bid: StagedBid | None = None
    retained_prefill = 0
    tested_counteroffer = False
    accepted_counteroffer = False
    minimum_submissions = minimum_increase = 0

    def draw_reply(bands):
        roll = scenario.counteroffer_roll
        if roll is None:
            return None
        if execution.reply_profile is not None:
            return execution.reply_profile.draw(own_bid_price, own_reply_clock, own_reply_bidders, roll,
                                                history=own_reply_history)
        replies = bands[price_band(price)] if bands else ()
        return replies[min(len(replies)-1, int(roll*len(replies)))] if replies else None

    def schedule_late_reply(seat: int) -> None:
        rival = opponents[seat]
        if (rival is None or not attempts[seat] or seat in pending_seats
                or scenario.counteroffer_roll is None):
            return
        reply = draw_reply(execution.late_counteroffers)
        if reply is None or reply.delay is None:
            return
        observed_cap = rival.cap(scenario.expected[seat], scenario.fees[seat])
        # Allow a fresh increment over the old recorded limit, bounded by the actual wallet.
        cap = observed_cap + STEP + reply.bid_increase
        if (wallet := scenario.available_wallet(seat)) is not None:
            cap = min(cap, wallet-scenario.fees[seat])
        target = min(price+reply.markup, price+(cap-price)//STEP*STEP)
        due = now+max(1, ceil(reply.delay*TICKS_PER_SECOND))
        if target >= price+STEP and due < deadline:
            heappush(pending, (due, seat, price, target, "late_counteroffer_after_own_bid"))
            pending_seats.add(seat)

    def accept(seat: int, target: int, action: str) -> None:
        nonlocal leader, price, deadline, own_bid_at, own_bid_price, tested_counteroffer
        nonlocal own_reply_clock, own_reply_bidders, own_reply_history
        nonlocal staged_bid, retained_prefill, rejected
        prior_leader = leader
        remaining_ticks = deadline-now
        if seat != 0 and staged_bid is not None:
            if staged_bid.confirm_started is None or now <= staged_bid.confirm_started:
                if now >= staged_bid.prefill_ready and staged_bid.target <= target:
                    retained_prefill = max(retained_prefill, staged_bid.target)
                attempted.discard(0)
            staged_bid = None
            pending_seats.remove(0)
            rejected = True
        leader, price = seat, target
        attempts[seat] -= 1
        bidders.add(seat)
        if seat == 0:
            own_bid_at, own_bid_price = now, target
            tested_counteroffer = False
            if one_own_bid and opponents[0] is None and attempts[0] > FINAL_ATTEMPTS-execution.own_confirm_limit:
                attempted.discard(0)
        deadline = max(deadline, now + LATE_BID_SECONDS*TICKS_PER_SECOND)
        if seat == 0:
            own_reply_clock = (deadline-now)//TICKS_PER_SECOND
            own_reply_bidders = len(bidders)
        if track_leads:
            seconds = now/TICKS_PER_SECOND
            if seat == 0:
                own_reply_history = lead_history(visible_leads, seconds, STEP)
            offer = MarketOffer(seconds, seat, target)
            if visible_leads and visible_leads[-1].seconds == seconds:
                visible_leads[-1] = offer
            else:
                visible_leads.append(offer)
        if (seat == 0 and prior_leader is not None and next_offer is None
                and (execution.late_counteroffers or execution.reply_profile is not None)
                and remaining_ticks <= LATE_REPLY_SECONDS*TICKS_PER_SECOND):
            schedule_late_reply(prior_leader)
        if log:
            bids.append({"seat": seat+1, "action": action, "price": price, "attempts_left": attempts[seat],
                         "seconds": now/TICKS_PER_SECOND, "deadline_seconds": deadline/TICKS_PER_SECOND})

    while now < deadline:
        while next_offer is not None and next_offer[0] == now:
            _, seat, recorded = next_offer
            fixed = opponents[seat]
            minimum = price + STEP if price else scenario.opening
            if seat == 0 and replay_first_bid:
                next_offer = next(offers, None)
                if not own_bid_price and attempts[0] and recorded >= minimum:
                    accept(0, recorded, "recorded_first_bid")
                continue
            cap = fixed.cap(scenario.expected[seat], scenario.fees[seat], scenario.available_wallet(seat))
            wanted = max(recorded, minimum+fixed.preferred_jump) if isinstance(fixed, Opponent) and fixed.preferred_jump else recorded
            target = min(wanted, scenario.opening+(cap-scenario.opening)//STEP*STEP)
            if attempts[seat] and minimum <= target:
                accept(seat, target, "recorded_offer" if target == recorded else "simulated_counteroffer")
            elif (attempts[seat] and seat not in pending_seats and leader == 0 and recorded < minimum and cap >= scenario.opening
                  and (execution.counteroffers or execution.reply_profile is not None)
                  and scenario.counteroffer_roll is not None and not tested_counteroffer):
                tested_counteroffer = True
                reply = draw_reply(execution.counteroffers)
                if reply is not None and reply.delay is not None:
                    budget = scenario.opening+(cap+reply.bid_increase-scenario.opening)//STEP*STEP
                    updated = min(price+reply.markup, budget)
                    due = max(now, own_bid_at+ceil(reply.delay*TICKS_PER_SECOND))
                    if minimum <= updated and due < deadline:
                        heappush(pending, (due, seat, price, updated, "counteroffer_after_own_bid"))
                        pending_seats.add(seat)
            next_offer = next(offers, None)
        while pending and pending[0][0] == now:
            _, seat, origin, target, action = heappop(pending)
            pending_seats.remove(seat)
            if action == "minimum_button":
                actual = price+STEP if price else scenario.opening
                wallet = scenario.available_wallet(seat)
                if (origin != price and execution.minimum_button != "floating") or (
                        wallet is not None and actual+scenario.fees[seat] > wallet):
                    rejected = True
                    continue
                minimum_submissions += 1
                minimum_increase = max(minimum_increase, actual-target)
                accept(seat, actual, action)
                continue
            if origin == price:
                accept(seat, target, action)
                accepted_counteroffer |= action in ("counteroffer_after_own_bid", "late_counteroffer_after_own_bid")
            elif seat == 0:
                rejected = True
                if learning.retry_interrupted_quote and one_own_bid and opponents[0] is None and retry_floor is None:
                    # Conservatively assume all increments were sent before the old quote was invalidated.
                    retry_floor = target
                    attempted.remove(seat)
        if staged_bid is not None and staged_bid.confirm_at == now:
            confirmed, staged_bid = staged_bid, None
            pending_seats.remove(0)
            accept(0, confirmed.target, confirmed.action)
        if now == think_at:
            think_at += THINK_TICKS
            remaining = (deadline-now)//TICKS_PER_SECOND
            for seat in scenario.order:
                fixed = opponents[seat]
                if seat == 0 and replay_first_bid and not own_bid_price:
                    continue
                if seat == 0 and one_own_bid and fixed is None and attempts[0] <= FINAL_ATTEMPTS-execution.own_confirm_limit:
                    continue
                if ((fixed is not None and seat != 0) or seat == leader or not attempts[seat]
                        or seat in attempted or seat in pending_seats or remaining <= 0):
                    continue
                if seat == 0 and retry_floor is not None and price < retry_floor:
                    continue
                if (seat == 0 and fixed is None and not own_bid_price and execution.first_offer_seconds is not None
                        and remaining > execution.first_offer_seconds):
                    continue
                if seat == 0 and fixed is None and now < first_observation:
                    continue
                if (seat == 0 and own_bid_price and execution.follow_up_seconds is not None
                        and remaining > execution.follow_up_seconds):
                    continue
                single = (one_own_bid and seat == 0) or (fixed is not None and fixed.single_bid)
                if fixed is None and single and not price and not learning.can_open(remaining):
                    continue
                minimum = price+STEP if price else scenario.opening
                observation = Observation(scenario.expected[seat], scenario.fees[seat], minimum, attempts[seat],
                                          len(bidders-{seat}), scenario.available_wallet(seat), remaining)
                signature = (price, observation.bidders, timer_band(remaining) if learning.clocked else None)
                if signature == prior_observations[seat]:
                    continue
                prior_observations[seat] = signature
                if fixed is None:
                    actor_rng = actor_rngs[seat]
                    if seat == 0 and own_bid_price and execution.follow_up_reserve is not None:
                        decision = learning.choose_follow_up(observation, actor_rng, epsilon, reserve=execution.follow_up_reserve,
                                                             minimum_only=execution.follow_up_minimum_only)
                    elif seat == 0 and not own_bid_price and execution.first_offer_offset is not None:
                        decision = learning.choose(observation, actor_rng, epsilon,
                                                   maximum_price=observation.minimum+execution.first_offer_offset)
                    else:
                        decision = learning.choose(observation, actor_rng, epsilon)
                    if not decision.action:
                        trajectories[seat].append(decision)
                        continue
                    target = minimum+BID_OFFSETS[decision.action-1]
                    action = ACTIONS[decision.action]
                else:
                    target = fixed.cap(observation.estimate, observation.fees, observation.wallet)
                    if target < minimum or (fixed.single_bid and price):
                        continue
                    target = target if fixed.single_bid else minimum
                    action = "fixed_target"
                shown = max(scenario.opening, price-lag[seat]*STEP) if price else scenario.opening
                if seat == 0:
                    shown = max(shown, retry_floor or 0, own_bid_price, retained_prefill)
                increments = (target-shown)//STEP
                jump = fixed is None and execution.allow_jump
                confirm_window = (execution.first_offer_confirm_seconds if not own_bid_price
                                  else execution.follow_up_confirm_seconds if attempts[0] == FINAL_ATTEMPTS-1 else None)
                shortcut = (seat == 0 and fixed is None and not own_bid_price and target == minimum
                            and execution.minimum_button is not None and confirm_window is None)
                if fixed is None:
                    presses = 0 if shortcut else increments
                    if execution.fit_bid_timing and not execution.can_finish_bid(remaining, presses, jump=jump):
                        continue
                    trajectories[seat].append(decision)
                if single:
                    attempted.add(seat)
                if shortcut:
                    due = now+max(1, ceil(execution.confirm_seconds*TICKS_PER_SECOND))
                    heappush(pending, (due, seat, price, target, "minimum_button"))
                elif seat == 0 and fixed is None and confirm_window is not None:
                    ready = now+ceil(execution.prefill_time(increments, jump=jump)*TICKS_PER_SECOND)
                    # The countdown shown to the policy is the integer part of the remaining seconds.
                    eligible = deadline-(confirm_window+1)*TICKS_PER_SECOND+1
                    start = max(ready, eligible)
                    if start <= deadline-TICKS_PER_SECOND:
                        due = start+max(1, ceil(execution.confirm_seconds*TICKS_PER_SECOND))
                        staged_bid = StagedBid(target, ready, start, due, action)
                    else:
                        staged_bid = StagedBid(target, ready, None, deadline, action)
                else:
                    seconds = execution.required_time(increments, jump=jump)
                    due = now+max(1, ceil(seconds*TICKS_PER_SECOND))
                    heappush(pending, (due, seat, price, target, action))
                pending_seats.add(seat)
        now = min(deadline, think_at, next_offer[0] if next_offer else deadline,
                  pending[0][0] if pending else deadline, staged_bid.confirm_at if staged_bid else deadline)
    return Episode(settlement_profit(scenario, leader, price), leader, price, trajectories, bids,
                   rejected or 0 in pending_seats, accepted_counteroffer, FINAL_ATTEMPTS-attempts[0],
                   frozenset(bidders), minimum_submissions, minimum_increase)


def play_episode(scenario: Scenario, learning: DoubleQ, opponents: tuple[Policy | None, ...],
                 rng: Random, *, epsilon: float = 0, log: bool = False, one_own_bid: bool = False,
                 execution: ExecutionWindows | None = None, decision_seeds: tuple[int, ...] | None = None,
                 replay_first_bid: bool = False) -> Episode:
    if len(opponents) != SEATS:
        raise ValueError("强化学习的一局须有四个机器人")
    if execution is not None and execution.clocked_market:
        return play_clocked_episode(scenario, learning, opponents, rng, epsilon=epsilon, log=log,
                                    one_own_bid=one_own_bid, execution=execution, decision_seeds=decision_seeds,
                                    replay_first_bid=replay_first_bid)
    if replay_first_bid:
        raise ValueError("复用真实首笔出价需要按倒计时模拟")
    leader, price = None, 0
    attempts = [FINAL_ATTEMPTS] * SEATS
    active = set(scenario.order)
    bidders = set()
    trajectories = [[] for _ in range(SEATS)]
    bids = []
    previous_own_quote = None
    window_roll = rng.random() if execution else 0.
    execution_rejected = False
    late_opening = False
    while active:
        changed = False
        for seat in scenario.order:
            if seat not in active or seat == leader:
                continue
            minimum = price + STEP if price else scenario.opening
            observation = Observation(scenario.expected[seat], scenario.fees[seat], minimum,
                                      attempts[seat], len(bidders - {seat}), scenario.available_wallet(seat))
            fixed = opponents[seat]
            own_live_rule = one_own_bid and seat == 0 and fixed is None
            if own_live_rule:
                clock = learning.late_opening_seconds if late_opening else None
                if (not price and not learning.can_open(clock)) or observation == previous_own_quote:
                    continue
                previous_own_quote = observation
            if fixed is None:
                decision = learning.choose(observation, rng, epsilon)
                trajectories[seat].append(decision)
                offer = minimum + BID_OFFSETS[decision.action-1] if decision.action else None
                action_name = ACTIONS[decision.action]
            else:
                limit = fixed.cap(observation.estimate, observation.fees, observation.wallet)
                offer = (limit if fixed.single_bid else minimum) if limit >= minimum else None
                action_name = "fixed_target" if fixed.single_bid else "minimum"
                if isinstance(fixed, Opponent) and not fixed.single_bid and minimum + fixed.preferred_jump <= limit:
                    offer = minimum + fixed.preferred_jump
                    if fixed.preferred_jump:
                        action_name = f"minimum_plus_{fixed.preferred_jump}"
            if offer is None:
                if not own_live_rule:
                    active.remove(seat)
                continue
            if execution and seat == 0:
                raises = (offer-(price or scenario.opening))//STEP
                if (fixed is not None and fixed.single_bid and price
                        or not execution.permits(window_roll, opening=price == 0, raises=raises, jump=fixed is None)):
                    execution_rejected = True
                    active.remove(seat)
                    continue
            leader, price = seat, offer
            bidders.add(seat)
            attempts[seat] -= 1
            changed = True
            if own_live_rule or not attempts[seat] or (fixed is not None and fixed.single_bid):
                active.remove(seat)
            if log:
                bids.append({"seat": seat+1, "action": action_name, "price": price, "attempts_left": attempts[seat]})
        if not changed:
            if (not price and not late_opening and one_own_bid and opponents[0] is None and 0 in active
                    and learning.wait_for_rival and learning.late_opening_seconds is not None):
                late_opening = True
                continue
            break
    return Episode(settlement_profit(scenario, leader, price), leader, price, trajectories, bids, execution_rejected,
                   bidding_seats=frozenset(bidders))


def market_scenarios(model: Model, count: int, seed: int, *,
                     observed_box_value: bool = False) -> list[tuple[Scenario, tuple[Policy, ...]]]:
    rng = Random(seed)
    return [(scenario, tuple(Policy(fixed_cap=cap) for cap in scenario.rival_bids))
            for scenario in (draw(model, rng, observed_box_value=observed_box_value) for _ in range(count))]


def joint_market_scenarios(model: Model, policy: DoubleQ, count: int, seed: int, *,
                           rule: str = "learned", equal_strength: bool = False,
                           log: bool = False, observed_box_value: bool = False) -> list[tuple[Scenario, tuple[Policy, ...]]]:
    rng = Random(seed)
    policy_rng = Random(0)

    def pick(view: ClueObservation) -> int | None:
        if view.seat:
            return None
        if rule == "skip" or (rule == "first_round" and view.round != 1):
            return 0
        if rule == "first_round":
            return max(view.offers, key=lambda card: (card.tier, -card.slot)).slot
        return policy.choose(view, policy_rng, 0).action

    return [(world, tuple(Policy(fixed_cap=cap) for cap in world.rival_bids))
            for world in (draw(model, rng, clue_picker=pick, equal_clue_strength=equal_strength,
                               log=log, observed_box_value=observed_box_value)
                          for _ in range(count))]


def jump_stress_scenarios(scenarios: list[tuple[Scenario, tuple[Policy, ...]]],
                          seed: int) -> list[tuple[Scenario, tuple[Policy, ...]]]:
    rng = Random(seed)
    return [(scenario, tuple(Opponent(fixed_cap=old.fixed_cap, preferred_jump=rng.choice(BID_OFFSETS))
                             for old in rivals)) for scenario, rivals in scenarios]


def with_counteroffer_draws(scenarios: list[tuple[Scenario, tuple[Policy, ...]]],
                            seed: int, *, fraction: float = 1.) -> list[tuple[Scenario, tuple[Policy, ...]]]:
    rng = Random(seed)
    samples = []
    for scenario, rivals in scenarios:
        roll = rng.random()
        response = roll/fraction if roll < fraction else None
        samples.append((replace(scenario, counteroffer_roll=response), rivals))
    return samples


def score(policy: DoubleQ, scenarios: list[tuple[Scenario, tuple[Policy, ...]]],
          actor: Policy | None = None, *, one_own_bid: bool = False,
          execution: ExecutionWindows | None = None) -> tuple[dict, list[int]]:
    profits = []
    wins = 0
    unsold = 0
    rejected = 0
    accepted_counteroffers = 0
    confirmations = Counter()
    rng = Random(0)
    for scenario, rivals in scenarios:
        result = play_episode(scenario, policy, (actor, *rivals), rng, one_own_bid=one_own_bid,
                              execution=execution)
        profits.append(result.profit[0])
        wins += result.leader == 0
        unsold += result.leader is None
        rejected += result.execution_rejected
        accepted_counteroffers += result.accepted_counteroffer
        confirmations[result.own_confirmations] += 1
    report = {"mean_net": round(fmean(profits)), "std_net": round(pstdev(profits)),
            "win_rate": round(wins/len(profits), 4), "unsold_rate": round(unsold/len(profits), 4),
            "loss_rate": round(sum(p < 0 for p in profits)/len(profits), 4),
            "worst_net": min(profits)}
    if execution:
        report["planned_bids_rejected_by_window"] = rejected
        if execution.counteroffers or execution.late_counteroffers:
            report["accepted_counteroffers"] = accepted_counteroffers
        if execution.own_confirm_limit > 1:
            report["own_confirmations_per_round"] = dict(sorted(confirmations.items()))
    return report, profits


def train(model: Model, policy: DoubleQ, episodes: int, seed: int, *, learn_clues: bool = False,
          one_own_bid: bool = False, execution: ExecutionWindows | None = None,
          recorded_value_fraction: float = 0., self_play_fraction: float = .68,
          counteroffer_fraction: float = 1., relative_to_pass: bool = False) -> tuple[DoubleQ, dict]:
    rng = Random(seed)
    clocked = execution is not None and execution.clocked_market
    if relative_to_pass and not clocked:
        raise ValueError("相对弃权的训练奖励需要按时间模拟竞拍")
    update_rng = Random(seed ^ 0x7C03BD42) if clocked else rng
    monitor = market_scenarios(model, 1_200, seed+271) if not learn_clues else None
    observed_monitor = (market_scenarios(model, 1_200, seed+271, observed_box_value=True)
                        if recorded_value_fraction and not learn_clues else None)

    def evaluation(scenarios: list[tuple[Scenario, tuple[Policy, ...]]]) -> dict:
        metrics, profits = score(policy, scenarios, one_own_bid=one_own_bid, execution=execution)
        if relative_to_pass:
            _, passive = score(policy, scenarios, FOLD, one_own_bid=one_own_bid, execution=execution)
            differences = [own-baseline for own, baseline in zip(profits, passive, strict=True)]
            metrics["profit_above_pass"] = {"mean_net": round(fmean(differences)),
                                           "std_net": round(pstdev(differences))}
        return metrics

    def validation() -> dict:
        scenarios = monitor if monitor is not None else joint_market_scenarios(model, policy, 1_200, seed+271)
        if execution and execution.counteroffers:
            scenarios = with_counteroffer_draws(scenarios, seed+272, fraction=counteroffer_fraction)
        metrics = evaluation(scenarios)
        if recorded_value_fraction:
            observed = (observed_monitor if observed_monitor is not None else
                        joint_market_scenarios(model, policy, 1_200, seed+271, observed_box_value=True))
            if execution and execution.counteroffers:
                observed = with_counteroffer_draws(observed, seed+272, fraction=counteroffer_fraction)
            metrics["with_recorded_box_values"] = evaluation(observed)
        return metrics

    def objective(metrics: dict) -> float:
        measured = metrics.get("profit_above_pass", metrics)
        result = measured["mean_net"] - .15 * measured["std_net"]
        if recorded := metrics.get("with_recorded_box_values"):
            recorded = recorded.get("profit_above_pass", recorded)
            actual = recorded["mean_net"] - .15 * recorded["std_net"]
            result = (1-recorded_value_fraction)*result + recorded_value_fraction*actual
        return result

    starting = validation()
    best = policy.data()
    best_score = objective(starting)
    selected_at = 0
    history = [{"episode": 0, **starting}]
    self_plays = 0
    seats_updated: Counter[int] = Counter()
    clue_decisions: Counter[int] = Counter()
    first_updates = policy.updates
    with_recorded_value = 0
    with_recorded_layout = 0
    passive_replays: Counter[int] = Counter()
    step = max(1, episodes//8)
    for i in range(1, episodes+1):
        fractions = i / episodes
        epsilon = .07 + .35 * (1-fractions)**2
        clue_steps = [[] for _ in range(SEATS)]
        use_recorded = bool(recorded_value_fraction and rng.random() < recorded_value_fraction)
        with_recorded_value += use_recorded
        world = draw(model, rng, observed_box_value=use_recorded) if not learn_clues else None
        all_learning = rng.random() >= 1-self_play_fraction
        if learn_clues:
            action_rng = Random(rng.getrandbits(64))

            def learn_pick(view: ClueObservation) -> int | None:
                if view.seat != 0 and not all_learning:
                    return None
                action = policy.choose(view, action_rng, epsilon)
                clue_steps[view.seat].append(action)
                return action.action

            world = draw(model, rng, clue_picker=learn_pick, observed_box_value=use_recorded)
        with_recorded_layout += world.box_source == "recorded_layout"
        if not all_learning and execution and execution.counteroffers:
            roll = rng.random()
            if roll < counteroffer_fraction:
                world = replace(world, counteroffer_roll=roll/counteroffer_fraction)
        if all_learning:
            competitors = (None,) * SEATS
            self_plays += 1
        else:
            competitors = (None, *(Opponent(fixed_cap=cap, preferred_jump=rng.choice(BID_OFFSETS))
                                   if rng.random() < .8 else rng.choice(BASELINES) for cap in world.rival_bids))
        episode_seed = rng.getrandbits(64) if clocked else None
        episode_rng = Random(episode_seed) if clocked else rng
        decision_seeds = tuple(rng.getrandbits(64) for _ in range(SEATS)) if clocked else None
        result = play_episode(world, policy, competitors, episode_rng, epsilon=epsilon, one_own_bid=one_own_bid,
                              execution=execution, decision_seeds=decision_seeds)
        rewards = result.profit.copy() if relative_to_pass else result.profit
        if relative_to_pass:
            for seat, fixed in enumerate(competitors):
                if fixed is not None:
                    continue
                if seat not in result.bidding_seats:
                    rewards[seat] = -world.fees[seat]
                    continue
                passive = (*competitors[:seat], FOLD, *competitors[seat+1:])
                replay = play_episode(world, policy, passive, Random(episode_seed), epsilon=epsilon,
                                      one_own_bid=one_own_bid, execution=execution, decision_seeds=decision_seeds)
                # Remove the rebate available from passing. Keep all information costs.
                rewards[seat] -= replay.profit[seat] + world.fees[seat]
                passive_replays[seat+1] += 1
        for seat, decisions in enumerate(result.trajectories):
            combined = clue_steps[seat] + decisions
            if combined:
                policy.learn(combined, rewards[seat], update_rng)
                seats_updated[seat+1] += len(combined)
                clue_decisions[seat+1] += len(clue_steps[seat])
        if i % step == 0 or i == episodes:
            metrics = validation()
            history.append({"episode": i, **metrics})
            ranking = objective(metrics)
            if ranking > best_score:
                best, best_score, selected_at = policy.data(), ranking, i
    return DoubleQ.from_data(best), {"episodes": episodes, "four_learning_seat_episodes": self_plays,
                                     "new_transitions_updated": policy.updates-first_updates,
                                     "transitions_by_seat": dict(seats_updated),
                                     "clue_decisions_by_seat": dict(clue_decisions),
                                     "training_episodes_with_recorded_box_values": with_recorded_value,
                                     "training_episodes_with_recorded_layout_clues": with_recorded_layout,
                                     "counterfactual_pass_replays": passive_replays.total(),
                                     "counterfactual_pass_replays_by_seat": dict(passive_replays),
                                     "selected_episode": selected_at, "learning_curve_training_profiles": history}


def shadow_quote(event: dict, estimate: int) -> Observation | None:
    panel = event.get("my_bid_panel") or {}
    ranks = {entry.get("seat"): entry.get("amount") for entry in event.get("leaderboard", [])}
    wallet, fees = event.get("wallet"), event.get("this_round_spent")
    highest, remaining = panel.get("highest"), panel.get("attempts_left")
    if (set(ranks) != {"1P", "2P", "3P", "4P"} or not all(isinstance(v, int) and v >= 0 for v in ranks.values())
            or not all(isinstance(n, int) and n >= 0 for n in (wallet, fees, highest, remaining))
            or highest != max(ranks.values()) or not 1 <= remaining <= FINAL_ATTEMPTS):
        return None
    if highest > 0 and ranks["1P"] == highest:
        return None
    opening = panel.get("amount") if highest == 0 else None
    if highest == 0 and opening != DEFAULT_OPENING:
        return None
    bidders = sum(ranks[seat] > 0 for seat in ("2P", "3P", "4P"))
    # Observations store funds before clue fees; the HUD already deducted them.
    return Observation(estimate, fees, highest + STEP if highest else opening, remaining, bidders, wallet+fees, event.get("timer"))


def clue_shadow(policy: DoubleQ, events: list[dict], past: list[ValueSample], catalog: dict,
                semantic_model: Model | None = None) -> list[dict]:
    seen = set()
    used = set()
    public_rounds = set()
    earlier = []
    recommendations = []
    rng = Random(0)
    transcript = RecordedClues() if semantic_model else None
    for event in events:
        phase = event.get("phase")
        round_no = event.get("round")
        if phase == "最终拍卖":
            break
        if phase == "公共线索" and round_no:
            public_rounds.add(round_no)
        if trial := event.get("experiment"):
            used.add((trial.get("round"), trial.get("slot")))
        earlier.append(event)
        if transcript:
            transcript.observe(event)
        if phase != "线索购买" or not isinstance(round_no, int) or len(used) >= FREE_CLUE_LIMIT:
            continue
        offers = tuple(ClueOffer(round_no, card["slot"], clue_tier(card["clue"]))
                       for card in event.get("clues", []) if card.get("displayed_price") == 0
                       and card.get("button") == "免费" and card.get("slot") in (1, 2, 3)
                       and (round_no, card["slot"]) not in used)
        signature = round_no, len(used), offers
        if not offers or signature in seen:
            continue
        seen.add(signature)
        if transcript:
            estimate, visible_precision = transcript.estimate(event, semantic_model.mean, semantic_model.clue_prior,
                                                               catalog)
        else:
            frame_value = ValueSample("", 0, event["seconds"], event, clue_totals(earlier), price_shapes(event, catalog))
            estimate = round(estimate_value(frame_value, past))
            visible_precision = 1 + len(public_rounds)/3**2 + len(used)/2.8**2
        free_left = FREE_CLUE_LIMIT-len(used)
        observation = ClueObservation(0, round_no, free_left, estimate, visible_precision, 0, True, offers)
        decision = policy.choose(observation, rng, 0)
        recommendations.append({"second": event["seconds"], "round": round_no, "free_left_from_record": free_left,
                                "free_slots_seen": [o.slot for o in offers], "action": CLUE_ACTIONS[decision.action],
                                "estimate": round(estimate),
                                "training_visits": sum(policy.visits[decision.state, i] for i in decision.legal)})
    return recommendations


def recorded_clue_quote(events: list[dict], snapshot: ValueSample, model: Model, catalog: dict) -> int:
    transcript = RecordedClues()
    for event in events:
        if event["phase"] == "最终拍卖" or event["seconds"] >= snapshot.seen_at:
            break
        transcript.observe(event)
    center, _ = transcript.estimate(snapshot.view, model.mean, model.clue_prior, catalog)
    return round(center)


def calibrate_recordings(folder: Path, layouts: Path) -> dict:
    catalog = read_catalog(CATALOG_PATH)
    profiles = {sample.id: sample for sample in read_samples([folder])}
    usable_layouts = {layout.recording for layout in read_layouts(layouts)}
    snapshots = read_value_samples((folder,), catalog)
    weights = (0., .25, .50, .75, 1.)
    previous, forecasts = [], []
    for snapshot in snapshots:
        if len(previous) >= 7:
            eligible = [profiles[x.path] for x in previous if x.path in profiles]
            if sum(profile.id in usable_layouts for profile in eligible) < 3:
                previous.append(snapshot)
                continue
            model = with_catalog_prior(fit(eligible), layouts, semantic_clues=True)
            event_log = folder / snapshot.path.split("/", 1)[1] / "events.jsonl"
            events = [json.loads(line) for line in event_log.read_text(encoding="utf-8").splitlines()]
            prior = round(estimate_value(snapshot, previous))
            structured = recorded_clue_quote(events, snapshot, model, catalog)
            forecast_by_weight = [round((1-weight)*prior + weight*structured) for weight in weights]
            chosen = (min(range(len(weights)), key=lambda i: sum(abs(f["estimates"][i]-f["value"]) for f in forecasts))
                      if len(forecasts) >= 4 else 0)
            forecasts.append({"recording": snapshot.path, "prior_training_cases": len(eligible),
                              "value": snapshot.value, "estimates": forecast_by_weight,
                              "selected_weight": weights[chosen], "estimate": forecast_by_weight[chosen]})
        previous.append(snapshot)
    verified = forecasts[4:]
    mae_by_weight = {
        str(weight): round(fmean(abs(f["value"]-f["estimates"][i]) for f in verified))
        for i, weight in enumerate(weights)
    } if verified else {}
    next_weight = min(weights, key=lambda weight: mae_by_weight[str(weight)]) if mae_by_weight else 0.
    return {"evaluation": "Only earlier rounds inform each forecast and weight selection.",
            "weights": weights, "calibration_warmup_cases": min(len(forecasts), 4), "forward_tests": len(verified),
            "mae_by_fixed_weight": mae_by_weight,
            "rolling_weight_mae": round(fmean(abs(f["value"]-f["estimate"]) for f in verified)) if verified else None,
            "candidate_weight_for_future_validation": next_weight, "matches": forecasts}


def shadow(policy: DoubleQ, folders: tuple[Path, ...], holdout_ids: list[str], *, include_clues: bool = False,
           semantic_model: Model | None = None) -> dict:
    selected = set(holdout_ids)
    if not selected:
        raise ValueError("训练报告中没有留出的录像编号")
    catalog = read_catalog(CATALOG_PATH)
    value_samples = read_value_samples(folders, catalog)
    paths = {folder.name: folder for folder in folders}
    reports = []
    rng = Random(0)
    for index, value_sample in enumerate(value_samples):
        if value_sample.path not in selected or index < 3:
            continue
        past = [old for old in value_samples[:index] if old.path not in selected]
        if len(past) < 3:
            continue
        earlier_estimate = round(estimate_value(value_sample, past))
        dataset, recording = value_sample.path.split("/", 1)
        events = [json.loads(line) for line in (paths[dataset] / recording / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        estimate = recorded_clue_quote(events, value_sample, semantic_model, catalog) if semantic_model else earlier_estimate
        recommendations = []
        skipped = 0
        observed = set()
        for event in events:
            if event.get("phase") != "最终拍卖" or event["seconds"] < value_sample.seen_at:
                continue
            quote = shadow_quote(event, estimate)
            if (not quote or (quote.bidders == 0 and not policy.can_open(event.get("timer")))
                    or (policy.clocked and (type(quote.timer) is not int or quote.timer <= 0))):
                skipped += 1
                continue
            normalized_timer = timer_band(quote.timer)*5+1 if policy.clocked else None
            quote = replace(quote, timer=normalized_timer)
            if quote in observed:
                continue
            observed.add(quote)
            result = policy.choose(quote, rng, 0)
            recommendations.append({"second": event["seconds"], "minimum": quote.minimum, "wallet": quote.wallet,
                                    "fees": quote.fees, "bids_left": quote.remaining, "action": ACTIONS[result.action],
                                    "proposed_price": quote.minimum + BID_OFFSETS[result.action-1] if result.action else None,
                                    "training_visits": sum(policy.visits[result.state, i] for i in result.legal)})
        detail = {"recording": value_sample.path, "estimate_from_only_earlier_recordings": earlier_estimate,
                  "skipped_partial_or_currently_leading": skipped, "suggestions": recommendations}
        if semantic_model:
            detail["recorded_box_value_for_scoring_only"] = value_sample.value
            detail["visible_clue_estimate"] = estimate
        if include_clues:
            detail["clue_suggestions"] = clue_shadow(policy, events, past, catalog, semantic_model)
        reports.append(detail)
    report = {"mode": "recorded_observation_only", "recordings": len(reports),
              "unavailable_recordings": sorted(selected - {r["recording"] for r in reports}), "matches": reports}
    if semantic_model and reports:
        report["estimator"] = "visible_board_and_confirmed_numbers"
        report["box_value_mae"] = {
            label: round(fmean(abs(item[key] - item["recorded_box_value_for_scoring_only"]) for item in reports))
            for label, key in (("structured_clues", "visible_clue_estimate"),
                               ("previous_estimator", "estimate_from_only_earlier_recordings"))
        }
    return report


def load_validated_model(model_path: Path, report_path: Path, folders: tuple[Path, ...],
                         layout_audit: Path | None) -> tuple[DoubleQ, dict, Model | None]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    model_data = json.loads(model_path.read_text(encoding="utf-8"))
    digest = sha256(json.dumps(model_data, sort_keys=True).encode()).hexdigest()
    if report.get("model_sha256") != digest:
        raise ValueError("模型文件与留出训练报告不匹配")
    policy = DoubleQ.from_data(model_data)
    semantic_model = None
    if report.get("semantic_clues"):
        if not layout_audit:
            raise ValueError("盘面线索模型需要训练时的 --layout-audit")
        train_ids = set(report["training_recording_ids"])
        profiles = [sample for sample in read_samples(folders) if sample.id in train_ids]
        if {sample.id for sample in profiles} != train_ids:
            raise ValueError("未找到训练报告中的全部录像")
        semantic_model = with_catalog_prior(with_uniform_box_value(fit(profiles), report.get("uniform_box_value")),
                                           layout_audit, semantic_clues=True,
                                           recorded_semantic_clues=report.get("recorded_semantic_clues", False))
        saved = report["catalog_prior"]
        if (list(semantic_model.catalog_prior.training_ids) != saved["training_layouts"]
                or round(semantic_model.catalog_prior.scale) != saved["price_scale"]):
            raise ValueError("结算盘面数据与训练报告不一致")
    return policy, report, semantic_model


def main() -> int:
    parser = argparse.ArgumentParser(description="在 CPU 模拟里用四个机器人自我对局训练出价策略")
    parser.add_argument("--data", type=Path, action="append")
    parser.add_argument("--episodes", type=int, default=20_000)
    parser.add_argument("--evaluation", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=2328)
    parser.add_argument("--initial-model", type=Path)
    parser.add_argument("--train-through", type=int, help="训练最多使用此局号，后续局用于留出验证")
    parser.add_argument("--model-output", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--learn-clues", action="store_true", help="把线索选择和最终出价一起训练")
    parser.add_argument("--layout-audit", type=Path, help="可选。用结算盘面和图鉴模拟盒值")
    parser.add_argument("--uniform-box-value", nargs=2, type=int, metavar=("MIN", "MAX"),
                        help="在指定区间内均匀抽取盘面可实现的盒值")
    parser.add_argument("--semantic-clues", action="store_true", help="训练使用按盘面推导的线索，需指定 --layout-audit")
    parser.add_argument("--recorded-semantic-clues", action="store_true", help="用图鉴组合重现录像总价并生成具体线索")
    parser.add_argument("--one-own-bid", action="store_true", help="按实战脚本限制 1P 只提交一笔，可在别人出价后重新判断")
    parser.add_argument("--timed-bids", action="store_true", help="用训练录像的报价窗口模拟加价被打断")
    parser.add_argument("--clocked-market", action="store_true", help="按对手报价的实战节奏和倒计时训练出手时机")
    parser.add_argument("--fit-bid-timing", action="store_true", help="按实盘加价和确认所需时间过滤来不及执行的报价")
    parser.add_argument("--retry-interrupted-quote", action="store_true", help="未点确认且对手刷新最高价时，可重新评估一次")
    parser.add_argument("--train-with-counteroffers", action="store_true", help="用较早录像拟合的对手跟价做压力训练")
    parser.add_argument("--train-with-late-counteroffers", action="store_true", help="录像报价走完后允许原领先者在末秒反超")
    parser.add_argument("--reply-history", choices=tuple(HISTORY_MODES), help="用更早的加价历史估计对手跟价与末秒反超")
    parser.add_argument("--self-play-fraction", type=float, default=.68, help="训练中四个座位同时学习的比例")
    parser.add_argument("--counteroffer-fraction", type=float, default=1., help="带跟价反应的模拟对手比例")
    parser.add_argument("--relative-to-pass", action="store_true", help="学习出价相比弃权增加的净收益")
    parser.add_argument("--own-confirm-limit", type=int, choices=range(1, FINAL_ATTEMPTS+1), default=1,
                        help="时间模型中 1P 最多可以确认几笔报价")
    parser.add_argument("--follow-up-reserve", type=int, help="仿真中从估值减去该余量，限制第二笔及后续报价")
    parser.add_argument("--follow-up-minimum-only", action="store_true", help="余量足够时后续报价只提交当时的最低价")
    parser.add_argument("--follow-up-seconds", type=int, choices=range(2, FINAL_SECONDS+1),
                        help="剩余秒数达到此条件才考虑第二笔及后续报价")
    parser.add_argument("--follow-up-confirm-seconds", type=int, choices=range(1, LATE_BID_SECONDS+1),
                        help="先模拟预填第二笔最低价，最后指定秒数内才确认")
    parser.add_argument("--first-offer-offset", type=int, choices=BID_OFFSETS, help="仿真中首笔报价最多高于最低出价多少")
    parser.add_argument("--first-offer-seconds", type=int, choices=range(2, FINAL_SECONDS+1),
                        help="仿真中只在剩余秒数达到该条件时考虑第一笔报价")
    parser.add_argument("--recorded-value-fraction", type=float, default=0., help="训练中使用真实结算盒值的比例")
    parser.add_argument("--wait-for-rival", action="store_true", help="训练实战席位在看到对手出价后再考虑提交报价")
    parser.add_argument("--late-opening-seconds", type=int, choices=range(2, 9),
                        help="无人出价时，只在剩余这些秒数内允许模型决定是否开价")
    parser.add_argument("--shadow-training-report", type=Path, help="仅用已训练模型回放报告中留出的实战报价，不点击")
    parser.add_argument("--calibrate-recorded-estimates", action="store_true", help="按同一批录像的时间顺序回放估值")
    args = parser.parse_args()
    folders = tuple(args.data or MATCH_FOLDERS)
    if args.calibrate_recorded_estimates:
        if len(folders) != 1 or not args.layout_audit:
            parser.error("估值校准需要一个 --data 采集目录及其 --layout-audit")
        report = calibrate_recordings(folders[0], args.layout_audit)
        save_report(report, args.report)
        print(json.dumps({k: v for k, v in report.items() if k != "matches"}, ensure_ascii=False, indent=2))
        return 0
    if args.shadow_training_report:
        if args.initial_model is None:
            parser.error("回放须用 --initial-model 指定已训练模型")
        try:
            policy, raw, semantic_model = load_validated_model(args.initial_model, args.shadow_training_report,
                                                               folders, args.layout_audit)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        report = shadow(policy, folders, raw["held_out_recording_ids"], include_clues=raw.get("learn_clues", False),
                        semantic_model=semantic_model)
        save_report(report, args.report)
        print(f"实战录像只读回放 {report['recordings']} 局，输出了 "
              f"{sum(len(match['suggestions']) for match in report['matches'])} 个决策")
        return 0
    if min(args.episodes, args.evaluation) < 2:
        parser.error("训练和评估各至少需要两局模拟")
    if args.semantic_clues and (not args.layout_audit or not args.learn_clues):
        parser.error("--semantic-clues 需要 --layout-audit 和 --learn-clues")
    if args.recorded_semantic_clues and not args.semantic_clues:
        parser.error("--recorded-semantic-clues 需要 --semantic-clues")
    if args.timed_bids and not args.one_own_bid:
        parser.error("--timed-bids 需要 --one-own-bid")
    if args.clocked_market and not args.timed_bids:
        parser.error("--clocked-market 需要 --timed-bids")
    if args.fit_bid_timing and not args.clocked_market:
        parser.error("--fit-bid-timing 需要 --clocked-market")
    if args.relative_to_pass and not args.clocked_market:
        parser.error("--relative-to-pass 需要 --clocked-market")
    if args.retry_interrupted_quote and not args.clocked_market:
        parser.error("--retry-interrupted-quote 需要 --clocked-market")
    if args.train_with_counteroffers and not args.clocked_market:
        parser.error("--train-with-counteroffers 需要 --clocked-market")
    if args.train_with_late_counteroffers and not args.train_with_counteroffers:
        parser.error("--train-with-late-counteroffers 需要 --train-with-counteroffers")
    if args.reply_history and not args.train_with_counteroffers:
        parser.error("--reply-history 需要 --train-with-counteroffers")
    if (args.own_confirm_limit > 1 or args.follow_up_reserve is not None or args.follow_up_seconds is not None) and not args.clocked_market:
        parser.error("后续报价参数需要 --clocked-market")
    if args.follow_up_reserve is not None and args.follow_up_reserve < 0:
        parser.error("后续报价余量须非负")
    if args.follow_up_minimum_only and args.follow_up_reserve is None:
        parser.error("最低后续报价需要 --follow-up-reserve")
    if args.own_confirm_limit == 1 and (args.follow_up_reserve is not None or args.follow_up_seconds is not None):
        parser.error("后续报价需要至少允许两次确认")
    if args.follow_up_confirm_seconds is not None:
        if not args.follow_up_minimum_only:
            parser.error("预填第二笔报价需要 --follow-up-minimum-only")
        if args.follow_up_seconds is None:
            args.follow_up_seconds = LATE_BID_SECONDS
        if args.follow_up_confirm_seconds > args.follow_up_seconds:
            parser.error("确认时间须包含在预填时间内")
    if not args.clocked_market and (args.first_offer_offset is not None or args.first_offer_seconds is not None):
        parser.error("首笔报价限制需要 --clocked-market")
    if not 0 <= args.recorded_value_fraction <= 1:
        parser.error("真实结算盒值比例须在 0 与 1 之间")
    if not 0 < args.self_play_fraction <= 1 or not 0 < args.counteroffer_fraction <= 1:
        parser.error("四席学习和对手跟价的比例须大于 0 且不超过 1")
    samples = read_samples(folders)
    if args.clocked_market:
        samples = [sample for sample in samples if sample.market_offers is not None]
    if len(samples) < 8:
        parser.error("至少需要八局有完整结算和最终排名的样本")
    if args.train_through is None:
        reserve = max(2, len(samples)//4)
        training, held_out = samples[:-reserve], samples[-reserve:]
    else:
        training, held_out = [], []
        for sample in samples:
            number = match_order(sample.id.rsplit("/", 1)[-1])[0]
            (training if number <= args.train_through else held_out).append(sample)
        if len(training) < 6 or len(held_out) < 2:
            parser.error("指定分界须留下至少六局训练样本和两局验证样本")
    try:
        training_model = with_uniform_box_value(fit(training), args.uniform_box_value)
    except ValueError as error:
        parser.error(str(error))
    execution = None
    if args.timed_bids:
        windows = [window for folder in folders for window in recorded_windows(folder)]
        try:
            execution = replace(ExecutionWindows.from_windows(windows, {sample.id for sample in training}),
                                clocked_market=args.clocked_market, own_confirm_limit=args.own_confirm_limit,
                                follow_up_reserve=args.follow_up_reserve, follow_up_seconds=args.follow_up_seconds,
                                follow_up_minimum_only=args.follow_up_minimum_only,
                                follow_up_confirm_seconds=args.follow_up_confirm_seconds,
                                first_offer_offset=args.first_offer_offset, first_offer_seconds=args.first_offer_seconds,
                                fit_bid_timing=args.fit_bid_timing)
        except ValueError as error:
            parser.error(str(error))
    if args.layout_audit:
        training_model = with_catalog_prior(training_model, args.layout_audit, semantic_clues=args.semantic_clues,
                                            recorded_semantic_clues=args.recorded_semantic_clues)
    responsive_execution = None
    if args.train_with_counteroffers:
        unattended = [sample for sample in training if sample.own_final_bid == 0]
        histories = [sample.market_offers for sample in unattended]
        replies = counteroffer_bands(histories)
        if not any(replies):
            parser.error("缺少训练集里 1P 未出价的完整对手报价记录")
        late_replies = counteroffer_bands(histories, late_only=True) if args.train_with_late_counteroffers else ()
        if args.train_with_late_counteroffers and not any(late_replies):
            parser.error("缺少训练集里的末秒报价记录")
        profile = None
        if args.reply_history:
            cases = [case for sample in unattended for case in market_cases(sample.id, sample.market_offers, step=STEP)]
            profile = ReplyProfile(cases, HISTORY_MODES[args.reply_history])
        responsive_execution = replace(execution, counteroffers=replies, late_counteroffers=late_replies,
                                       reply_profile=profile)
    original = DoubleQ.from_data(json.loads(args.initial_model.read_text(encoding="utf-8"))) if args.initial_model else DoubleQ()
    starting_policy = DoubleQ.from_data(original.data()) if args.initial_model else None
    original.clocked = original.clocked or args.clocked_market
    original.retry_interrupted_quote = original.retry_interrupted_quote or args.retry_interrupted_quote
    if original.clocked and not args.clocked_market:
        parser.error("继续训练倒计时模型需要 --clocked-market")
    original.wait_for_rival = original.wait_for_rival or args.wait_for_rival or args.late_opening_seconds is not None
    if args.late_opening_seconds is not None:
        original.late_opening_seconds = args.late_opening_seconds
    if original.wait_for_rival and not args.one_own_bid:
        parser.error("等待对手出价的策略需要 --one-own-bid")
    fitted, history = train(training_model, original, args.episodes, args.seed, learn_clues=args.learn_clues,
                            one_own_bid=args.one_own_bid, execution=responsive_execution or execution,
                            recorded_value_fraction=args.recorded_value_fraction, self_play_fraction=args.self_play_fraction,
                            counteroffer_fraction=args.counteroffer_fraction, relative_to_pass=args.relative_to_pass)
    test_model = replace(training_model, samples=tuple(held_out))
    test_seed = args.seed+4099
    scenarios = (joint_market_scenarios(test_model, fitted, args.evaluation, test_seed, log=True) if args.learn_clues
                 else market_scenarios(test_model, args.evaluation, test_seed))
    learned, learned_rewards = score(fitted, scenarios, one_own_bid=args.one_own_bid, execution=execution)
    passive, passive_rewards = score(fitted, scenarios, FOLD, execution=execution)
    fixed, fixed_rewards = score(fitted, scenarios, V2, execution=execution)
    groups = {}
    for (scenario, _), a, b, c in zip(scenarios, learned_rewards, passive_rewards, fixed_rewards, strict=True):
        groups.setdefault(scenario.recording_id, []).append((a, b, c))
    per_profile = [{"recording": rid, "simulations": len(rows),
                    "learned_mean": round(fmean(a for a, _, _ in rows)),
                    "pass_mean": round(fmean(b for _, b, _ in rows)),
                    "fixed_120000_mean": round(fmean(c for _, _, c in rows))} for rid, rows in sorted(groups.items())]
    stress = jump_stress_scenarios(scenarios, args.seed+9919)
    def paired(left: list[int], right: list[int]) -> dict:
        differences = [a-b for a, b in zip(left, right, strict=True)]
        error = 1.96 * stdev(differences) / sqrt(len(differences))
        center = fmean(differences)
        return {"mean": round(center), "interval_95_conditional_simulation": [round(center-error), round(center+error)]}

    demo_rng = Random(0)

    def demo_pick(view: ClueObservation) -> int:
        return fitted.choose(view, demo_rng, 0).action

    demo_world = draw(training_model, Random(args.seed+822), log=True,
                      clue_picker=demo_pick if args.learn_clues else None)
    demo = play_episode(demo_world, fitted, (None,) * SEATS, Random(args.seed), log=True,
                        one_own_bid=args.one_own_bid, execution=execution)
    model_data = fitted.data()
    report = {"seed": args.seed, "model_sha256": sha256(json.dumps(model_data, sort_keys=True).encode()).hexdigest(),
              "no_sale_penalty_per_seat": UNSOLD_PENALTY,
              "entry_fee_per_seat": SIMULATED_ENTRY_FEE,
              "learn_clues": args.learn_clues, "one_own_bid": args.one_own_bid, "wait_for_rival": fitted.wait_for_rival,
              "late_opening_seconds": fitted.late_opening_seconds,
              "clocked_market": fitted.clocked,
              "retry_interrupted_quote": fitted.retry_interrupted_quote,
              "self_play_fraction": args.self_play_fraction,
              "own_confirm_limit": args.own_confirm_limit, "follow_up_reserve": args.follow_up_reserve,
              "follow_up_minimum_only": args.follow_up_minimum_only,
              "follow_up_seconds": args.follow_up_seconds, "follow_up_confirm_seconds": args.follow_up_confirm_seconds,
              "first_offer_offset": args.first_offer_offset,
              "first_offer_seconds": args.first_offer_seconds,
              "fit_bid_timing": args.fit_bid_timing,
              "recorded_value_fraction": args.recorded_value_fraction,
              "uniform_box_value": args.uniform_box_value,
              "box_value_sampling": "uniform_range" if args.uniform_box_value else "empirical_or_recorded_layout",
              "recorded_semantic_clues": args.recorded_semantic_clues,
              "relative_to_pass_reward": args.relative_to_pass,
              "training_recording_ids": [s.id for s in training],
              "held_out_recording_ids": [s.id for s in held_out], "held_out_episode_count": args.evaluation,
              "held_out_learned": learned, "held_out_pass": passive, "held_out_fixed_120000": fixed,
              "paired_delta_vs_pass_simulation_only": paired(learned_rewards, passive_rewards),
              "paired_delta_vs_fixed_120000_simulation_only": paired(learned_rewards, fixed_rewards),
              "held_out_by_recording": per_profile,
              "held_out_opponent_jump_stress": {
                  "learned": score(fitted, stress, one_own_bid=args.one_own_bid, execution=execution)[0],
                  "pass": score(fitted, stress, FOLD, execution=execution)[0],
                  "fixed_120000": score(fitted, stress, V2, execution=execution)[0]},
              "example_four_learned_robots": {"actions": demo.bids, "clue_actions": demo_world.clue_actions,
                  "final_price": demo.price, "net": demo.profit, "box_settlement": demo_world.value,
                  "box_source": demo_world.box_source}, **history}
    if execution:
        instant = replace(execution, incremental_seconds=0., confirm_seconds=0.) if execution.clocked_market else None
        untimed, untimed_rewards = score(fitted, scenarios, one_own_bid=args.one_own_bid, execution=instant)
        tapping_only, tapping_rewards = score(fitted, scenarios, one_own_bid=args.one_own_bid,
                                               execution=replace(execution, allow_jump=False))
        report["bid_timing"] = {
            **execution.report(), "window_fitted_from_training_recordings_only": True,
            "same_policy_without_interruption": untimed,
            "difference_from_instant_bids": paired(learned_rewards, untimed_rewards),
            "same_policy_with_only_20000_button": tapping_only,
            "difference_from_20000_button_only": paired(learned_rewards, tapping_rewards),
        }
        if execution.clocked_market:
            report["bid_timing"].update(initial_countdown_seconds=FINAL_SECONDS, late_bid_clock_seconds=LATE_BID_SECONDS,
                                        model_bid_decision_every_seconds=THINK_TICKS/TICKS_PER_SECOND,
                                        rival_timing_source="visible_logged_competitor_bids")
    if starting_policy is not None:
        report["warm_start"] = {"file":str(args.initial_model.resolve()), "updates_before":starting_policy.updates,
                                "updates_in_selected_model":fitted.updates,
                                "model_sha256":sha256(json.dumps(starting_policy.data(), sort_keys=True).encode()).hexdigest()}
        original_scenarios = (joint_market_scenarios(test_model, starting_policy, args.evaluation, test_seed)
                              if args.learn_clues else scenarios)
        initial_summary, original_rewards = score(starting_policy, original_scenarios, one_own_bid=args.one_own_bid,
                                                  execution=execution)
        report["held_out_initial_model"] = initial_summary
        report["paired_delta_vs_initial_model_simulation_only"] = paired(learned_rewards, original_rewards)
        if args.recorded_value_fraction:
            actual_worlds = (joint_market_scenarios(test_model, fitted, args.evaluation, test_seed, observed_box_value=True)
                             if args.learn_clues else market_scenarios(test_model, args.evaluation, test_seed, observed_box_value=True))
            updated, updated_rewards = score(fitted, actual_worlds, one_own_bid=args.one_own_bid, execution=execution)
            retained, retained_rewards = score(starting_policy, actual_worlds, one_own_bid=args.one_own_bid, execution=execution)
            report["same_recorded_value_scenarios"] = {"learned": updated, "initial": retained,
                                                       "cases_with_recorded_rival_bill": sum(w.recorded_rival_cost is not None for w, _ in actual_worlds),
                                                       "paired_delta": paired(updated_rewards, retained_rewards)}
            if args.own_confirm_limit > 1:
                single = replace(execution, own_confirm_limit=1, follow_up_reserve=None, first_offer_offset=None)
                previous_one, previous_rewards = score(starting_policy, actual_worlds, one_own_bid=True, execution=single)
                report["same_recorded_value_scenarios"].update(initial_one_confirmation=previous_one,
                                                               delta_vs_initial_one_confirmation=paired(updated_rewards, previous_rewards))
    if responsive_execution:
        stress = (joint_market_scenarios(test_model, fitted, args.evaluation, test_seed, observed_box_value=True)
                  if args.learn_clues else market_scenarios(test_model, args.evaluation, test_seed, observed_box_value=True))
        stress = with_counteroffer_draws(stress, test_seed+839)
        improved, gains = score(fitted, stress, one_own_bid=args.one_own_bid, execution=responsive_execution)
        guarded = score(fitted, stress, V2, execution=responsive_execution)[0]
        report["counteroffer_stress"] = {
            "reply_history": args.reply_history,
            "training_leads_per_band": [len(band) for band in responsive_execution.counteroffers],
            "training_late_leads_per_band": [len(band) for band in responsive_execution.late_counteroffers],
            "late_reply_window_seconds": LATE_REPLY_SECONDS if responsive_execution.late_counteroffers else None,
            "counteroffer_fraction_in_training": args.counteroffer_fraction,
            "learned": improved, "fixed_120000": guarded,
        }
        if starting_policy is not None:
            original, original_gains = score(starting_policy, stress, one_own_bid=args.one_own_bid,
                                             execution=responsive_execution)
            report["counteroffer_stress"].update(initial=original,
                                                 paired_delta=paired(gains, original_gains))
            if args.own_confirm_limit > 1:
                single = replace(responsive_execution, own_confirm_limit=1, follow_up_reserve=None, first_offer_offset=None)
                previous_one, previous_rewards = score(starting_policy, stress, one_own_bid=True, execution=single)
                report["counteroffer_stress"].update(initial_one_confirmation=previous_one,
                                                     delta_vs_initial_one_confirmation=paired(gains, previous_rewards))
    if training_model.catalog_prior:
        report["catalog_prior"] = {"training_layouts": list(training_model.catalog_prior.training_ids),
                                   "source_counts_in_holdout": dict(Counter(world.box_source for world, _ in scenarios)),
                                   "price_scale": round(training_model.catalog_prior.scale)}
    if args.semantic_clues:
        phase_counts = Counter(
            action["phase"] for world, _ in scenarios for action in world.clue_actions
            if action.get("source") == "simulated_clue"
        )
        report["semantic_clues"] = {
            "scenes_with_semantic_answers": sum(world.semantic_clues > 0 for world, _ in scenarios),
            "answers_by_phase": dict(phase_counts),
            "clues_with_incomplete_description_or_layout": "fallback_signal",
            "recorded_total_without_exact_item_inventory": ("sampled_layout_matching_recorded_total"
                                                            if args.recorded_semantic_clues else "fallback_signal"),
            "equal_strength_comparison": "fallback_signal",
        }
    if args.learn_clues:
        clue_results = {}
        for rule, equal in (("learned", False), ("skip", False), ("first_round", False), ("learned", True)):
            worlds = (scenarios if rule == "learned" and not equal else joint_market_scenarios(
                test_model, fitted, args.evaluation, test_seed, rule=rule, equal_strength=equal, log=True))
            results, rewards = score(fitted, worlds, one_own_bid=args.one_own_bid, execution=execution)
            rounds = Counter()
            spent_in_first = Counter()
            no_purchase = 0
            for world, _ in worlds:
                own = [a for a in world.clue_actions if a["phase"] == "线索购买" and a.get("seat") == 1]
                rounds.update(a["round"] for a in own)
                spent_in_first[sum(a["round"] == 1 for a in own)] += 1
                no_purchase += not own
            clue_results["learned_equal_strength" if equal else rule] = {
                **results, "free_picks_by_round": dict(rounds),
                "episodes_by_first_round_free_picks": dict(spent_in_first), "no_free_picks": no_purchase,
                "paired_delta_vs_learned": paired(rewards, learned_rewards),
            }
        report["clue_holdout"] = clue_results
        observed_results = {}
        observed_learned = []
        for rule in ("learned", "skip", "first_round"):
            tested = joint_market_scenarios(test_model, fitted, args.evaluation, test_seed,
                                           rule=rule, observed_box_value=True)
            results, rewards = score(fitted, tested, one_own_bid=args.one_own_bid, execution=execution)
            if rule == "learned":
                observed_learned = rewards
            observed_results[rule] = {**results, "paired_delta_vs_learned": paired(rewards, observed_learned)}
        report["clue_holdout_using_recorded_box_values"] = observed_results
        report["clue_simulation_assumptions"] = {
            "private_signal_noise_multipliers_by_offer_tier": CLUE_SIGNAL_NOISE,
            "relative_signal_strength_fitted_from_recordings": False,
            "training_profiles_recorded_offers": sum(len(s.clue_offers) for s in training),
            "held_out_profiles_recorded_offers": sum(len(s.clue_offers) for s in held_out),
        }
    save_report(report, args.report)
    save_report(model_data, args.model_output)
    print(json.dumps({k: report[k] for k in ("episodes", "four_learning_seat_episodes", "new_transitions_updated",
          "selected_episode", "held_out_learned", "held_out_pass", "held_out_fixed_120000",
          "paired_delta_vs_fixed_120000_simulation_only", "held_out_opponent_jump_stress")}, ensure_ascii=False, indent=2))
    if args.learn_clues:
        print(json.dumps({key: report[key] for key in ("clue_holdout", "clue_holdout_using_recorded_box_values",
                                                       "clue_decisions_by_seat")},
                         ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
