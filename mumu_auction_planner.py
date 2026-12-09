"""Compare final-auction actions over uncertain settlements and opponent replies."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import cache
from statistics import fmean
from typing import Callable

from mumu_auction_sim import Aggression


@dataclass(frozen=True)
class AuctionState:
    price: int
    ours: bool
    seconds: float
    elapsed: float
    bidders: int
    recent_quotes: int
    previous_jump: bool
    attempts: int
    own_has_bid: bool = False

    def recent_with_lead(self, delay: float = 0.) -> int:
        return min(3, self.recent_quotes+1) if self.price and self.elapsed+delay <= 5 else 0


@dataclass(frozen=True)
class Reply:
    probability: float
    increase: int
    delay: float


@dataclass(frozen=True)
class Settlement:
    mean: float
    utility: float
    loss: float
    expected_branch_tail: float

    def with_replies(self, branches: list[tuple[float, Settlement]]) -> Settlement:
        quiet = max(0., 1-sum(weight for weight, _ in branches))
        return Settlement(
            quiet*self.mean + sum(weight*value.mean for weight, value in branches),
            quiet*self.utility + sum(weight*value.utility for weight, value in branches),
            quiet*self.loss + sum(weight*value.loss for weight, value in branches),
            quiet*self.expected_branch_tail + sum(weight*value.expected_branch_tail for weight, value in branches),
        )


@dataclass(frozen=True)
class Plan:
    wait: Settlement
    bid: Settlement | None
    win_only: Settlement | None
    bid_amount: int | None = None

    @property
    def submit(self) -> bool:
        return self.bid is not None and self.bid.utility > self.wait.utility


class AuctionPlanner:
    def __init__(self, values: tuple[float, ...], replies: Callable[[AuctionState], tuple[Reply, ...]], *,
                 opening: int, step: int, wallet: int, spent: int, entry: int, rebate: float,
                 unsold: int, aggression: Aggression, depth: int = 2, exposure_limit: float | None = None,
                 bid_offsets: tuple[int, ...] = (0,)):
        self.values = values
        self.replies = replies
        self.opening, self.step, self.wallet = opening, step, wallet
        self.spent, self.entry, self.rebate, self.unsold = spent, entry, rebate, unsold
        self.aggression, self.depth = aggression, depth
        self.exposure_limit = exposure_limit
        self.bid_offsets = bid_offsets

    def plan(self, state: AuctionState) -> Plan:
        @cache
        def settled(price: int, ours: bool) -> Settlement:
            fees = self.spent+self.entry
            if ours:
                net = tuple(value-price-fees for value in self.values)
            elif price:
                net = tuple(self.rebate*max(0, price+self.entry-value)-fees for value in self.values)
            else:
                net = (-self.unsold-fees,)
            tail = fmean(sorted(net)[:max(1, (len(net)+9)//10)])
            # Exactly the same utility applies when we win, lose or the auction goes unsold.
            utility = fmean(self.aggression.loss_adjusted_profit(value) for value in net)
            return Settlement(fmean(net), utility, sum(value < 0 for value in net)/len(net), tail)

        @cache
        def continue_to_close(board: AuctionState, remaining: int) -> Settlement:
            result = settled(board.price, board.ours)
            if remaining == 0:
                return result
            branches = []
            for reply in self.replies(board):
                next_state = AuctionState(board.price+reply.increase if board.price else self.opening+reply.increase,
                                          False, max(board.seconds-reply.delay, 5.), 0.,
                                          min(4, board.bidders+1), board.recent_with_lead(reply.delay),
                                          bool(board.price and reply.increase > self.step), board.attempts,
                                          board.ours or board.own_has_bid)
                following = choose(next_state, remaining-1)
                branches.append((reply.probability, following.bid if following.submit else following.wait))
            return result.with_replies(branches)

        @cache
        def choose(board: AuctionState, remaining: int) -> Plan:
            waiting = continue_to_close(board, remaining)
            minimum = board.price+self.step if board.price else self.opening
            if board.ours or board.attempts == 0 or board.seconds <= 1 or minimum > self.wallet:
                return Plan(waiting, None, None)
            options = []
            for offset in self.bid_offsets:
                amount = minimum + offset
                if amount > self.wallet:
                    continue
                exposure = settled(amount, True)
                if self.exposure_limit is not None and exposure.loss > self.exposure_limit:
                    continue
                bidders = min(4, board.bidders + (not board.own_has_bid))
                offered = AuctionState(amount, True, max(board.seconds, 5.), 0., bidders,
                                       board.recent_with_lead(), amount > minimum, board.attempts-1, True)
                options.append((amount, continue_to_close(offered, remaining), exposure))
            if not options:
                return Plan(waiting, None, settled(minimum, True))
            amount, result, exposure = max(options, key=lambda option: (option[1].utility, -option[0]))
            return Plan(waiting, result, exposure, amount)

        return choose(state, self.depth)


def empirical_replies(samples: tuple[tuple[float | None, int], ...], board: AuctionState, step: int, *,
                      fallback: tuple[tuple[float | None, int], ...] = ()) -> tuple[Reply, ...]:
    # Unanswered leads remain in the denominator. Count only replies that could still arrive.
    def window(rows):
        at_risk = [(delay, increase) for delay, increase in rows if delay is None or delay > board.elapsed]
        window_end = board.elapsed+board.seconds
        quotes = [(delay-board.elapsed, increase) for delay, increase in at_risk if delay is not None and delay <= window_end]
        return len(at_risk), quotes

    count, quotes = window(samples)
    fallback_count, fallback_quotes = window(fallback)
    prior_weight = 10/fallback_count if fallback_count else 0.
    total = count + fallback_count*prior_weight
    if not total:
        return ()
    frequencies = defaultdict(list)
    for candidates, weight in ((quotes, 1.), (fallback_quotes, prior_weight)):
        for delay, increase in candidates:
            jump = max(step, increase) if board.price else max(0, increase)
            frequencies[delay <= 2.5, min(3, jump//step)].append((weight, jump, delay))
    result = []
    for rows in frequencies.values():
        weight = sum(count for count, _, _ in rows)
        if weight:
            increment = round(sum(count*jump for count, jump, _ in rows)/weight/step)*step
            elapsed = sum(count*delay for count, _, delay in rows)/weight
            result.append(Reply(weight/total, increment, elapsed))
    return tuple(result)


def reply_features(board: AuctionState, opening: int, step: int) -> tuple[float, ...]:
    return (float((board.price-opening)/step), float(board.ours), round(board.seconds+board.elapsed),
            board.bidders, board.recent_quotes, float(board.previous_jump))


class RecordedOpponent:
    def __init__(self, data: dict, opening: int, step: int):
        self.data, self.opening, self.step = data, opening, step

    def __call__(self, board: AuctionState, *, pooled: bool = False, window: float | None = None) -> tuple[Reply, ...]:
        horizon = board if window is None else replace(board, seconds=min(window, board.seconds))
        if not board.price:
            return empirical_replies(self.data["opening_samples"], horizon, self.step)
        tree = self.data["tree"]
        all_rows = self.data["all_leads"]
        if pooled:
            return empirical_replies(all_rows, horizon, self.step)
        inputs = reply_features(board, self.opening, self.step)
        node = 0
        while tree["feature"][node] >= 0:
            index = tree["feature"][node]
            branch = "left" if inputs[index] <= tree["threshold"][node] else "right"
            node = tree[branch][node]
        return empirical_replies(self.data["leaves"][str(node)], horizon, self.step, fallback=all_rows)
