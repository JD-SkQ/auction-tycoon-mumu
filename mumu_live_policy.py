"""Translate trained policy decisions into verified live bids."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

from mumu_auction import BID_JUMP, BID_STEP, BidPanel, BidPlan
from mumu_auction_rl import ACTIONS, BID_OFFSETS, CLUE_ACTIONS, DoubleQ, load_validated_model, shadow_quote, timer_band
from mumu_auction_sim import Aggression, ClueObservation, ClueOffer, Model, clue_tier
from mumu_bid_windows import ExecutionWindows
from mumu_box_value import CATALOG_PATH, read_catalog
from mumu_clue_sim import RecordedClues


UI_TIMING = ExecutionWindows((), ())
PREFERRED_BID_BUFFER_SECONDS = 3
PREFILL_BID_BUFFER_SECONDS = 4
LIVE_PROFIT_AGGRESSION = Aggression(45)
ROYAL_EVIDENCE_EXPONENTS = {"减弱线索收窄": .25, "保留历史箱价离散度": 0.}
ROYAL_ZERO_RISK_TAIL = "零风险报价额外检查未收窄的估值"


def enough_bid_time(seconds: int | None, raises: int, *, jump: bool) -> bool:
    return UI_TIMING.can_finish_bid(seconds, raises, jump=jump)


@dataclass(frozen=True)
class FollowUp:
    reserve: int
    seconds: int = 5
    minimum_only: bool = False
    confirm_seconds: int | None = None


@dataclass(frozen=True)
class FirstOffer:
    seconds: int = 8
    confirm_seconds: int = PREFERRED_BID_BUFFER_SECONDS + 1


@dataclass(frozen=True)
class LivePolicy:
    strategy: DoubleQ
    model: Model
    catalog: dict
    digest: str
    follow_up: FollowUp | None = None
    first_offer: FirstOffer | None = None
    aggression: Aggression = Aggression()

    @classmethod
    def load(cls, model: Path, report: Path, records: Path, layout_audit: Path) -> LivePolicy:
        strategy, validation, box_model = load_validated_model(model, report, (records,), layout_audit)
        if box_model is None:
            raise ValueError("实时估值需要已验证的盘面线索模型")
        return cls(strategy, box_model, read_catalog(CATALOG_PATH), validation["model_sha256"])


class RoundPolicy:
    def __init__(self, policy: LivePolicy, *, submit: bool):
        self.policy = policy
        self.submit = submit
        self.clues = RecordedClues()
        self.plan: BidPlan | None = None
        self.first_confirmed_plan: BidPlan | None = None
        self.previous_panel = None
        self.last_tap = -float("inf")
        self.rng = Random(0)
        self.earlier_decisions = set()
        self.earlier_clue_decisions = set()
        self.confirmed = False
        self.confirmed_count = 0
        self.stop_logged = False
        self.replaced_plan = False
        self.bid_rejected = False
        self.last_reported_clues = None

    def observe_clues(self, data: dict) -> None:
        self.clues.observe(data)

    def can_open(self, seconds: int) -> bool:
        return self.policy.strategy.can_open(seconds)

    def free_clue(self, data: dict, used: set[tuple[int | None, int]], limit: int, *,
                  attempted: set[tuple[int | None, int]] | None = None) -> tuple[int, dict | None]:
        round_no, timer = data.get("round"), data.get("timer")
        remaining = limit-len(used)
        if remaining <= 0 or not isinstance(round_no, int) or not isinstance(timer, int) or timer < 5:
            return 0, None
        unavailable = used | (attempted or set())
        available = tuple(ClueOffer(round_no, card["slot"], clue_tier(card["clue"]))
                          for card in data.get("clues", [])
                          if card.get("slot") in (1, 2, 3) and (round_no, card["slot"]) not in unavailable
                          and card.get("button") == "免费" and card.get("displayed_price") == 0)
        if not available:
            return 0, None
        model = self.policy.model
        estimate, precision = self.clues.estimate(data, model.mean, model.clue_prior, self.policy.catalog)
        view = ClueObservation(0, round_no, remaining, estimate, precision, 0, True, available)
        choice = self.policy.strategy.choose(view, self.rng, 0)
        if choice.state in self.earlier_clue_decisions:
            return choice.action, None
        self.earlier_clue_decisions.add(choice.state)
        return choice.action, {"status": "模型免费线索建议", "action": CLUE_ACTIONS[choice.action], "round": round_no,
                               "visible_free_slots": [item.slot for item in available], "free_left": remaining,
                               "estimate": round(estimate), "submission_enabled": self.submit}

    def can_replace_plan(self, panel: BidPanel, data: dict) -> bool:
        plan = self.plan
        if (not self.policy.strategy.retry_interrupted_quote or self.replaced_plan or plan is None
                or plan.submitted or plan.stop_reason != "最高价变化"
                or panel.attempts_left != 5 or panel.confirm_label != "请提高出价" or panel.confirm_enabled
                or type(data.get("timer")) is not int or data["timer"] <= 0
                or panel.amount is None or panel.highest is None
                or plan.starting_highest is None or plan.starting_amount is None):
            return False
        own = next((entry.get("amount") for entry in data.get("leaderboard", []) if entry.get("seat") == "1P"), None)
        return (panel.highest > plan.starting_highest and panel.highest >= max(panel.amount, plan.starting_amount+plan.added)
                and own == 0 and shadow_quote(data, 0) is not None)

    def allow_fresh_clock(self, seconds: int | None, button: str | None = None) -> bool:
        if type(seconds) is not int or seconds <= 0:
            return False
        first = self.policy.first_offer if self.confirmed_count == 0 else None
        if first is not None:
            limit = first.confirm_seconds if button == "确认出价" else first.seconds
            return seconds <= limit
        follow_up = self.policy.follow_up
        if follow_up is not None and self.confirmed_count:
            limit = follow_up.seconds
            if button == "确认出价" and follow_up.confirm_seconds is not None:
                limit = follow_up.confirm_seconds
            return seconds <= limit
        return True

    def reanchor_staged_first(self, panel: BidPanel, data: dict) -> dict | None:
        plan = self.plan
        if (self.policy.first_offer is None or self.confirmed_count or plan is None or plan.submitted
                or plan.stop_reason not in ("最高价变化", "倒计时已结束")
                or not self.allow_fresh_clock(data.get("timer")) or panel.attempts_left != 5
                or panel.highest is None or panel.amount is None or plan.starting_highest is None
                or panel.highest <= plan.starting_highest or panel.highest < max(panel.amount, plan.target)
                or shadow_quote(data, 0) is None):
            return None
        own = next((entry.get("amount") for entry in data.get("leaderboard", []) if entry.get("seat") == "1P"), None)
        if own != 0:
            return None
        self.plan = None
        self.stop_logged = False
        return {"status": "首笔按最新最高价重新预填", "abandoned_target": plan.target,
                "new_highest": panel.highest, "bid_number": 1}

    def reanchor_staged_follow_up(self, panel: BidPanel, data: dict) -> dict | None:
        first, plan, option = self.first_confirmed_plan, self.plan, self.policy.follow_up
        if (first is None or plan is None or plan.submitted or option is None or option.confirm_seconds is None
                or plan.stop_reason not in ("最高价变化", "倒计时已结束") or not self.allow_fresh_clock(data.get("timer"))
                or panel.confirm_label != "请提高出价" or panel.confirm_enabled
                or panel.attempts_left != first.attempts-1 or shadow_quote(data, 0) is None
                or panel.amount is None or panel.highest is None or plan.starting_highest is None
                or panel.highest <= plan.starting_highest or max(panel.amount, plan.target) > panel.highest):
            return None
        own = next((entry["amount"] for entry in data["leaderboard"] if entry["seat"] == "1P"), None)
        if own != first.target:
            return None
        self.plan = first
        self.confirmed = True
        self.stop_logged = False
        return {"status": "按最新最高价重新预填", "abandoned_target": plan.target,
                "new_highest": panel.highest, "bid_number": 2}

    def decision(self, data: dict, now: float) -> tuple[str | None, dict | None]:
        if self.bid_rejected:
            return None, None
        raw_panel = data.get("my_bid_panel")
        if not raw_panel:
            return None, None
        panel = BidPanel(**raw_panel)
        stable = panel == self.previous_panel
        self.previous_panel = panel
        if self.plan is not None:
            if self.plan.submitted:
                own = next((entry["amount"] for entry in data["leaderboard"] if entry["seat"] == "1P"), None)
                receipt_matches = own == self.plan.target and panel.attempts_left == self.plan.attempts-1
                if not self.confirmed and receipt_matches:
                    self.confirmed = True
                    self.confirmed_count += 1
                    if self.confirmed_count == 1:
                        self.first_confirmed_plan = self.plan
                    note = {"status": "出价回执已确认", "target": self.plan.target, "bid_number": self.confirmed_count}
                    if self.last_tap != -float("inf"):
                        note["receipt_ms"] = round((now-self.last_tap)*1000, 1)
                    return None, note
                follow_up = self.policy.follow_up
                if (follow_up is not None and self.confirmed_count == 1 and receipt_matches and stable
                        and now-self.last_tap >= .24 and self.allow_fresh_clock(data.get("timer"))
                        and panel.highest is not None and own < panel.highest
                        and panel.amount is not None and panel.amount <= panel.highest):
                    previous = self.plan
                    button, note = self.suggest(data, panel, reserve=follow_up.reserve, minimum_only=follow_up.minimum_only)
                    if self.plan is not previous:
                        self.confirmed = False
                        self.stop_logged = False
                    if not self.allow_fresh_clock(data.get("timer"), button):
                        button = None
                    return button, {**note, "bid_number": 2, "follow_up_reserve": follow_up.reserve,
                                    "follow_up_minimum_only": follow_up.minimum_only,
                                    "follow_up_confirm_seconds": follow_up.confirm_seconds} if note else None
                return None, None
            if not self.plan.finished and data.get("timer") == 0:
                self.plan.stop("倒计时已结束")
            staged = (self.confirmed_count == 0 and self.policy.first_offer is not None) or (
                self.confirmed_count == 1 and self.policy.follow_up is not None and self.policy.follow_up.confirm_seconds is not None
            )
            waiting_for_amount = not staged or panel.amount != self.plan.target
            if not self.plan.finished and self.plan.raises and waiting_for_amount and now - self.last_tap >= 2.8:
                self.plan.stop("未及时读到加价回执")
            button = self.plan.next_button(panel)
            if self.plan.stop_reason and not self.stop_logged:
                self.stop_logged = True
                return None, {"status": "停止提交出价", "target": self.plan.target, "reason": self.plan.stop_reason}
            ready = stable and now - self.last_tap >= .24
            if ready:
                if note := self.reanchor_staged_first(panel, data):
                    return None, note
                if note := self.reanchor_staged_follow_up(panel, data):
                    return None, note
                if self.can_replace_plan(panel, data):
                    target = self.plan.target
                    self.plan = None
                    self.replaced_plan = True
                    self.stop_logged = False
                    return None, {"status": "重新评估出价", "abandoned_target": target, "new_highest": panel.highest}
            if button:
                seconds = data.get("timer")
                remaining_raises = (self.plan.target - panel.amount) // BID_STEP
                if (not self.allow_fresh_clock(seconds, button)
                        or not enough_bid_time(seconds, remaining_raises, jump=panel.jump_enabled)):
                    button = None
            return (button if ready else None), None
        if not stable or panel.attempts_left != 5 or not self.allow_fresh_clock(data.get("timer")):
            return None, None
        first = self.policy.first_offer
        if first is None:
            return self.suggest(data, panel)
        button, note = self.suggest(data, panel, minimum_only=True)
        if not self.allow_fresh_clock(data.get("timer"), button):
            button = None
        if note is not None:
            note = {**note, "bid_number": 1, "first_offer_seconds": first.seconds,
                    "first_offer_confirm_seconds": first.confirm_seconds}
        return button, note

    def suggest(self, data: dict, panel: BidPanel, *, reserve: int | None = None,
                minimum_only: bool = False) -> tuple[str | None, dict | None]:
        # A rival offer may move the local amount. Require two equal reads and pin both numbers.
        if (panel.highest and panel.amount is not None and panel.amount <= panel.highest
                and panel.confirm_label == "请提高出价" and (panel.raise_enabled or panel.jump_enabled)):
            at_minimum = True
        else:
            at_minimum = panel.confirm_label == "确认出价" and panel.confirm_enabled
        timer = data.get("timer")
        clocked = self.policy.strategy.clocked
        if clocked and type(timer) is not int:
            return None, None
        signature = (panel, data.get("wallet"), data.get("this_round_spent"), timer_band(timer) if clocked else None)
        if not at_minimum or signature in self.earlier_decisions:
            return None, None
        model = self.policy.model
        estimate, confidence = self.clues.estimate(data, model.mean, model.clue_prior, self.policy.catalog)
        quote = shadow_quote(data, round(estimate))
        if not quote or panel.amount is None or (quote.bidders == 0 and not self.policy.strategy.can_open(timer)):
            return None, None
        self.earlier_decisions.add(signature)
        chosen = self.policy.strategy.choose_at_aggression(quote, self.rng, self.policy.aggression,
                                                          reserve=reserve, minimum_only=minimum_only)
        action = int(1 in chosen.legal) if minimum_only and chosen.action else chosen.action
        info = {"status": "模型出价建议", "action": ACTIONS[action], "amount_before": panel.amount,
                "highest_before": panel.highest, "attempts_before": panel.attempts_left, "estimate": round(estimate),
                "clue_weight": round(confidence-1, 3), "wallet": quote.wallet, "fees": quote.fees,
                "submission_enabled": self.submit}
        if self.policy.aggression.level != 50:
            info["aggression"] = self.policy.aggression.level
        clue_numbers = tuple(self.clues.confirmed_numbers())
        if clue_numbers != self.last_reported_clues:
            info["confirmed_clue_numbers"] = [{"scope": scope, "metric": metric, "value": value}
                                               for scope, metric, value in clue_numbers]
            self.last_reported_clues = clue_numbers
        if not action:
            return None, info
        target = quote.minimum + BID_OFFSETS[action-1]
        gap = target - panel.amount
        raises, remainder = divmod(gap, BID_STEP)
        max_taps = 1 + max(BID_OFFSETS)//BID_STEP
        quick_raises = gap//BID_JUMP + (gap % BID_JUMP)//BID_STEP if panel.jump_enabled else raises
        if gap < 0 or remainder or not 0 <= quick_raises <= max_taps:
            return None, {**info, "status": "目标价无法由当前按钮到达", "target": target}
        if not enough_bid_time(timer, raises, jump=panel.jump_enabled):
            return None, {**info, "status": "倒计时不足以提交报价", "target": target, "planned_increments": quick_raises}
        plan = BidPlan(target, min(raises, max_taps), panel, allow_jump=True)
        button = plan.next_button(panel)
        if button is not None and self.submit:
            self.plan = plan
        return (button if self.plan is not None else None), {
            **info, "target": target, "first_button": button, "planned_increments": quick_raises,
        }

    def applied(self, panel: BidPanel, button: str, now: float) -> dict:
        self.plan.applied(panel, button)
        self.last_tap = now
        return {"status": "已点出价按钮", "button": button, "amount_before": panel.amount,
                "highest_before": panel.highest, "target": self.plan.target, "bid_number": self.confirmed_count+1}

    def reject_bid(self) -> dict | None:
        if self.bid_rejected:
            return None
        self.bid_rejected = self.stop_logged = True
        return {"status": "出价被拒绝", "reason": "出价过低",
                "target": self.plan.target if self.plan else None, "bid_number": self.confirmed_count+1}

    def leave_final(self) -> dict | None:
        if self.plan and self.plan.submitted and not self.confirmed and not self.stop_logged:
            self.stop_logged = True
            return {"status": "离开出价界面时尚未核实回执", "target": self.plan.target}
        return None


class BargainRoundPolicy:
    """Try the current minimum once with a fixed price cap."""

    OPENING = STEP = 250_000
    JUMP = 1_000_000
    submit = False  # Continue the observer's existing free-clue selection.

    def __init__(self, cap: int, *, window_seconds: int = 10, guide=None,
                 box_floor: int | None = None, entry_fee: int = 0, opening: int = OPENING, step: int = STEP,
                 jump: int = JUMP, attempts: int = 5, dynamic_controls: bool = False, opening_only: bool = False):
        self.cap = cap
        self.window_seconds = window_seconds
        self.guide = guide
        self.box_floor, self.entry_fee = box_floor, entry_fee
        self.opening, self.step, self.jump = opening, step, jump
        self.attempts = attempts
        self.dynamic_controls, self.opening_only = dynamic_controls, opening_only
        self.plan = None
        self.last_tap = -float("inf")
        self.confirmed = False
        self.rejected = False

    def observe_clues(self, data: dict) -> None:
        if self.guide is not None:
            self.guide.observe(data)

    def free_clue(self, data, used, limit, *, attempted=None):
        return 0, None

    def can_open(self, seconds: int) -> bool:
        return True

    def allow_fresh_clock(self, seconds: int | None, button: str | None = None) -> bool:
        return type(seconds) is int and 0 < seconds <= self.window_seconds

    def decision(self, data: dict, now: float) -> tuple[str | None, dict | None]:
        if self.guide is not None:
            self.guide.observe(data)
        panel = BidPanel(**data["my_bid_panel"])
        plan = self.plan
        own = next((row["amount"] for row in data.get("leaderboard", []) if row.get("seat") == "1P"), None)
        if plan and plan.submitted:
            if not self.confirmed and own == plan.target and panel.attempts_left is not None and (
                panel.attempts_left < plan.attempts
            ):
                self.confirmed = True
                return None, {"status":"出价回执已确认", "bid_number":1, "target":own}
            return None, None
        if (self.rejected or own != 0 or panel.attempts_left != self.attempts or now-self.last_tap < .16
                or not self.allow_fresh_clock(data.get("timer")) or panel.amount is None or panel.highest is None):
            return None, None
        increments = data.get("bid_increments", {})
        if increments.get("small") != self.step or (self.opening_only and panel.highest != 0):
            return None, None
        wallet, spent = data.get("wallet"), data.get("this_round_spent")
        if type(wallet) is not int or type(spent) is not int:
            return None, None
        target = panel.highest+self.step if panel.highest else self.opening
        if target > min(self.cap, wallet) or panel.amount > target:
            return None, None
        if self.box_floor is not None and target+spent+self.entry_fee >= self.box_floor:
            return None, None
        if plan and not plan.finished and plan.target == target:
            return plan.next_button(panel), None
        if self.guide is not None and not self.guide.accepts(data, target, wallet, spent, panel.attempts_left):
            return None, None
        allow_jump = panel.jump_enabled and increments.get("large") == self.jump
        gap = target-panel.amount
        jumps, remaining = divmod(gap, self.jump) if allow_jump else (0, gap)
        steps, remainder = divmod(remaining, self.step)
        if remainder or not enough_bid_time(data.get("timer"), jumps+steps, jump=False):
            return None, None
        plan = BidPlan(target, jumps+steps, panel, allow_jump=allow_jump, step=self.step, jump=self.jump,
                       dynamic_controls=self.dynamic_controls)
        button = plan.next_button(panel)
        if button is not None:
            self.plan = plan
            status = "谨慎试报开场最低价" if self.opening_only else "最低价捡漏" if self.dynamic_controls else "新贵场最低价捡漏"
            return button, {"status":status, "target":target, "cap":self.cap, "bid_number":1}
        return None, None

    def applied(self, panel: BidPanel, button: str, now: float) -> dict:
        self.plan.applied(panel, button)
        self.last_tap = now
        return {"status":"已点出价按钮", "button":button, "amount_before":panel.amount,
                "highest_before":panel.highest, "target":self.plan.target, "bid_number":1}

    def reject_bid(self) -> dict | None:
        self.rejected = True
        return None

    def leave_final(self) -> dict | None:
        if self.plan and self.plan.submitted and not self.confirmed and not self.rejected:
            self.rejected = True
            return {"status":"离开出价界面时尚未核实回执", "target":self.plan.target}
        return None


class OpeningOnlyPolicy(BargainRoundPolicy):
    """Learn the initial amount from the panel, then bid that amount only if nobody has bid."""

    def __init__(self):
        super().__init__(0, opening_only=True, dynamic_controls=True)
        self.quote_seen = None

    def decision(self, data: dict, now: float) -> tuple[str | None, dict | None]:
        if not self.cap:
            panel = data.get("my_bid_panel") or {}
            ranks = {entry.get("seat"):entry.get("amount") for entry in data.get("leaderboard", ())}
            increments = data.get("bid_increments", {})
            amount, step, jump, attempts = panel.get("amount"), increments.get("small"), increments.get("large"), panel.get("attempts_left")
            if (panel.get("highest") != 0 or not panel.get("confirm_enabled")
                    or set(ranks) != {"1P", "2P", "3P", "4P"} or any(value != 0 for value in ranks.values())
                    or any(type(value) is not int or value <= 0 for value in (amount, step, jump, attempts))):
                self.quote_seen = None
                return None, None
            terms = amount, step, jump, attempts
            if not self.quote_seen or self.quote_seen[0] != terms:
                self.quote_seen = terms, now
                return None, None
            if now-self.quote_seen[1] < .10:
                return None, None
            self.cap = self.opening = amount
            self.step, self.jump, self.attempts = step, jump, attempts
        return super().decision(data, now)


@dataclass(frozen=True)
class RivalSpending:
    leader: int = 0
    after_wait: tuple[int, ...] = (0,)
    after_bid: tuple[int, ...] = (0,)


def auction_rebate(values: tuple[float, ...], price: int, rebate: float, entry: int,
                   spending: tuple[int, ...]) -> float:
    return rebate*fmean(max(0, price+entry+fee-value) for fee in spending for value in values)


def expected_auction_returns(values: tuple[float, ...], minimum: int, current: int, rebate: float,
                             unsold_penalty: int, *, rival_prices=(), step: int = 1,
                             wait_reply_chance: float = 1., bid_reply_chance: float = 1., rival_entry_fee: int = 0,
                             aggression: Aggression = Aggression(),
                             rival_spending: RivalSpending = RivalSpending()) -> tuple[float, float]:
    @cache
    def waiting(price, spending):
        return (auction_rebate(values, price, rebate, rival_entry_fee, spending) if price else
                aggression.loss_adjusted_profit(-unsold_penalty))

    outcomes = (current, *(price for price in rival_prices if price >= current))
    margin = fmean(aggression.loss_adjusted_profit(value-minimum) for value in values)
    existing = waiting(current, (rival_spending.leader,))
    return (fmean(bid_reply_chance*waiting(price, rival_spending.after_bid)+(1-bid_reply_chance)*margin
                  if price >= minimum+step else margin for price in outcomes),
            fmean(wait_reply_chance*waiting(price, rival_spending.after_wait)+(1-wait_reply_chance)*existing
                  if price > current else existing for price in outcomes))


def reply_chance(delays: tuple[float, ...], elapsed: float, available: float) -> float:
    candidates = [delay for delay in delays if delay > elapsed]
    if not candidates:
        return 1. if not delays else 0.
    return sum(delay <= elapsed+available for delay in candidates)/len(candidates)


def timed_auction_returns(values: tuple[float, ...], minimum: int, current: int, rebate: float, *,
                          rival_prices: tuple[int, ...], step: int, wait_reply_chance: float,
                          bid_reply_chance: float, rival_entry_fee: int = 0,
                          aggression: Aggression = LIVE_PROFIT_AGGRESSION,
                          rival_spending: RivalSpending = RivalSpending()) -> tuple[float, float]:
    """Account for a quiet auction once, then condition prices on another bid arriving."""
    @cache
    def rebate_at(price, spending):
        return auction_rebate(values, price, rebate, rival_entry_fee, spending)

    def rebate_after(price, spending):
        follow = tuple(other for other in rival_prices if other >= price+step)
        return fmean(rebate_at(other, spending) for other in follow) if follow else rebate_at(price+step, spending)

    margin = fmean(aggression.loss_adjusted_profit(value-minimum) for value in values)
    existing = rebate_at(current, (rival_spending.leader,))
    return (margin + bid_reply_chance*(rebate_after(minimum, rival_spending.after_bid)-margin),
            existing + wait_reply_chance*(rebate_after(current, rival_spending.after_wait)-existing))


def rescale_forecast(values: tuple[float, ...], width: float, floor: float) -> tuple[float, ...]:
    if len(values) == 1 or width == 1.:
        return values
    center = fmean(values)
    return tuple(max(floor, center + width * (value - center)) for value in values)


def forecast_quantiles(values) -> dict[str, int]:
    values = tuple(values)
    if len(values) == 1:
        low = middle = high = values[0]
    else:
        deciles = quantiles(values, n=10, method="inclusive")
        low, middle, high = deciles[0], deciles[4], deciles[8]
    return {"p10":round(low), "p50":round(middle), "p90":round(high), "samples":len(values)}


def worst_decile(values) -> float:
    return fmean(sorted(values)[:max(1, (len(values)+9)//10)])


@dataclass(frozen=True)
class LeadingPrefill:
    accepted_price: int
    selected_amount: int
    attempts_left: int
    bid_number: int


class ProfitRoundPolicy(BargainRoundPolicy):
    """Submit the current minimum when its expected return exceeds waiting."""

    maximize_profit = True

    def __init__(self, guide, *, opening: int, step: int, jump: int, attempts: int = 5,
                 rebate: float = .25, unsold_penalty: int = 0, dynamic_controls: bool = False,
                 aggression: Aggression = LIVE_PROFIT_AGGRESSION, entry_fee: int = 0, guard_first_bid: bool = False,
                 reply_profiles=None, max_price: int | None = None, tail_guard: tuple[float, float] | None = None,
                 prepare_while_leading: bool = False, leading_prefill_steps: int = 1,
                 restrict_final_bid: bool = True):
        super().__init__(0, guide=guide, opening=opening, step=step, jump=jump,
                         attempts=attempts, dynamic_controls=dynamic_controls, entry_fee=entry_fee)
        self.rebate, self.unsold_penalty = rebate, unsold_penalty
        self.aggression = aggression
        self.restrict_final_bid = restrict_final_bid
        self.guard_first_bid = guard_first_bid and restrict_final_bid
        self.reply_profiles = reply_profiles
        self.max_price = max_price
        self.tail_guard = tail_guard
        self.prepare_while_leading = prepare_while_leading
        if type(leading_prefill_steps) is not int or leading_prefill_steps not in (1, 2):
            raise ValueError("领先预填最多可配置一档或两档")
        self.leading_prefill_steps = leading_prefill_steps
        self.previous_quote = None
        self.bid_number = 0
        self.last_decision = None
        self.highest_seen = None
        self.highest_since = None
        self.previous_ranks = None
        self.rank_change_seen_at = None
        self.verified_ranks = dict.fromkeys(("1P", "2P", "3P", "4P"), 0)
        self.last_attempt_evidence = None
        self.last_confirmed_price = 0
        self.overtaken_since = None
        self.no_attempts_confirmed = False
        self.rejected_by_popup = False
        self.lead_prefill: LeadingPrefill | None = None
        self.lead_prefill_seen = False
        self.lead_prefill_verified = False

    @property
    def rebid_loss_risk_limit(self) -> float | None:
        return self.aggression.level/200 if self.restrict_final_bid else None

    def allow_fresh_clock(self, seconds: int | None, button: str | None = None) -> bool:
        if type(seconds) is not int or seconds <= 0:
            return False
        if not self.restrict_final_bid:
            return True
        limit = self.window_seconds if button == "确认出价" else self.window_seconds+PREFILL_BID_BUFFER_SECONDS
        return seconds <= limit

    def on_price_grid(self, amount) -> bool:
        return type(amount) is int and (amount == 0 or (amount >= self.opening and (amount-self.opening) % self.step == 0))

    def final_offer_receipt(self, plan: BidPlan, panel: BidPanel, own: int, now: float) -> str | None:
        if own != plan.target:
            self.last_attempt_evidence = None
            return None
        if panel.attempts_left == plan.attempts-1:
            return "报价次数"
        if (plan.attempts != 1 or panel.attempts_left is not None
                or panel.confirm_label not in ("已领先", "请提高出价")):
            self.last_attempt_evidence = None
            return None
        # The UI can hide the last-used quota. Confirm the resulting own price twice.
        if self.last_attempt_evidence is None or self.last_attempt_evidence[0] != own:
            self.last_attempt_evidence = own, now
            return None
        return "末笔排行榜连续确认" if now-self.last_attempt_evidence[1] >= .12 else None

    def recover_overtaken_offer(self, plan: BidPlan, panel: BidPanel, own: int, now: float) -> dict | None:
        # After a lost race, only release the pending action if the quota is intact.
        if ((self.rejected and not self.rejected_by_popup)
                or own != self.last_confirmed_price or panel.attempts_left != plan.attempts
                or panel.highest < plan.target or panel.confirm_label != "请提高出价" or panel.confirm_enabled):
            self.overtaken_since = None
            return None
        if self.overtaken_since is None:
            self.overtaken_since = now
            return None
        if now-self.overtaken_since < .12:
            return None
        failed_number = self.bid_number
        self.plan = None
        self.bid_number -= 1
        self.previous_quote = None
        self.overtaken_since = None
        self.rejected = self.rejected_by_popup = False
        return {"status":"对手抢先报价，已核实我方未报成", "target":plan.target, "bid_number":failed_number,
                "own":own, "highest":panel.highest, "attempts_left":panel.attempts_left}

    def reject_bid(self) -> dict | None:
        if self.rejected:
            return None
        self.rejected = True
        if not self.plan or not self.plan.submitted or self.confirmed:
            return None
        self.rejected_by_popup = True
        self.overtaken_since = None
        return {"status":"出价被拒绝", "reason":"出价过低", "target":self.plan.target,
                "bid_number":self.bid_number}

    def leading_prefill_target(self, panel: BidPanel, own: int) -> int | None:
        if (not self.prepare_while_leading or own != panel.highest or panel.confirm_label != "已领先"
                or panel.confirm_enabled or not panel.raise_enabled
                or type(panel.attempts_left) is not int or panel.attempts_left < 1):
            return None
        prefill = self.lead_prefill
        if prefill is None:
            return own+self.step if panel.amount == own else None
        if (self.leading_prefill_steps == 2 and self.lead_prefill_verified and prefill.accepted_price == own
                and prefill.bid_number == self.bid_number and prefill.attempts_left == panel.attempts_left
                and panel.amount == prefill.selected_amount == own+self.step):
            return own+2*self.step
        return None

    def leading_prefill_offer(self, data: dict, panel: BidPanel, own: int, now: float) -> tuple[str | None, dict | None]:
        target = self.leading_prefill_target(panel, own)
        timer, wallet, spent = (data.get(key) for key in ("timer", "wallet", "this_round_spent"))
        # After a legal rival bid, our next minimum is at least two increments above this lead.
        minimum_after_reply = own+2*self.step
        active_rivals = sum(self.verified_ranks[seat] > 0 for seat in ("2P", "3P", "4P"))
        if (target is None or self.guide is None
                or not active_rivals or self.rejected or own != self.last_confirmed_price or now-self.last_tap < .16
                or type(timer) is not int or timer <= 0
                or self.restrict_final_bid and not 2 <= timer <= self.window_seconds
                or type(wallet) is not int or type(spent) is not int or spent < 0
                or minimum_after_reply > wallet or (self.max_price is not None and minimum_after_reply > self.max_price)
                or data.get("bid_increments", {}).get("small") != self.step):
            return None, None
        values = self.guide.box_values(data)
        cost = minimum_after_reply + spent + self.entry_fee
        risk_limit = self.rebid_loss_risk_limit
        if risk_limit is not None and fmean(value < cost for value in values) > risk_limit:
            return None, None
        if self.tail_guard is not None:
            width, tail_steps = self.tail_guard
            wide = self.guide.wider_risk_values(data, values, width)
            if wide and (fmean(value < cost for value in wide) > self.aggression.level/200
                         or worst_decile(wide)-cost < -tail_steps*self.step):
                return None, None
        return self.plan.step_button, {"status":"领先时准备下一笔报价", "target":target,
                                       "next_legal_offer_if_outbid":minimum_after_reply,
                                       "active_rivals":active_rivals, "bid_number":self.bid_number+1}

    def decision(self, data: dict, now: float) -> tuple[str | None, dict | None]:
        panel = BidPanel(**data["my_bid_panel"])
        leaderboard = data.get("leaderboard", ())
        ranks = {row.get("seat"):row.get("amount") for row in leaderboard}
        valid_ranks = (len(leaderboard) == 4 and ranks.keys() == self.verified_ranks.keys()
                       and all(self.on_price_grid(price) and price >= self.verified_ranks[seat]
                               for seat,price in ranks.items()) and panel.highest == max(ranks.values()))
        stable_ranks = valid_ranks and self.previous_ranks == ranks
        if self.guide is not None:
            self.guide.observe(data if stable_ranks else {**data,"leaderboard":()})
        if not valid_ranks:
            self.previous_quote = None
            self.previous_ranks = None
            self.lead_prefill_seen = False
            self.overtaken_since = None
            return None, None
        own, plan = ranks["1P"], self.plan
        self.previous_ranks = ranks
        if not stable_ranks:
            self.rank_change_seen_at = now
            self.lead_prefill_seen = False
        else:
            self.verified_ranks = ranks
            if panel.highest != self.highest_seen:
                self.highest_seen, self.highest_since = panel.highest, self.rank_change_seen_at
        prefill = self.lead_prefill
        if stable_ranks and prefill and self.bid_number == prefill.bid_number:
            if (own != prefill.accepted_price or (type(panel.attempts_left) is int and panel.attempts_left < prefill.attempts_left)) and not self.rejected:
                self.rejected = True
                return None, {"status":"领先预填时成交记录异常，停止出价", "target":prefill.selected_amount,
                              "own":own, "attempts_left":panel.attempts_left}
            if not self.lead_prefill_verified:
                matches = (own == prefill.accepted_price and panel.attempts_left == prefill.attempts_left
                           and panel.amount == prefill.selected_amount)
                self.lead_prefill_verified = self.lead_prefill_seen and matches
                self.lead_prefill_seen = matches
                if self.lead_prefill_verified:
                    return None, {"status":"领先预填已核对", "target":prefill.selected_amount, "own":own,
                                  "bid_number":self.bid_number+1,
                                  "attempts_left":prefill.attempts_left, "still_leading":own == panel.highest,
                                  "prefill_steps":(prefill.selected_amount-own)//self.step}
        if plan and plan.submitted:
            if not self.confirmed:
                if not stable_ranks:
                    return None, None
                if (receipt := self.final_offer_receipt(plan, panel, own, now)) is None:
                    if panel.attempts_left == plan.attempts-1 and own > self.last_confirmed_price:
                        self.confirmed = self.rejected = True
                        return None, {"status":"确认回执金额不符，停止出价", "target":plan.target,
                                      "accepted":own, "bid_number":self.bid_number}
                    return None, self.recover_overtaken_offer(plan, panel, own, now)
                self.confirmed = True
                self.last_confirmed_price = own
                self.overtaken_since = None
                self.no_attempts_confirmed = plan.attempts == 1
                # A new receipt starts a fresh prefill for this lead.
                self.lead_prefill = None
                self.lead_prefill_seen = False
                self.lead_prefill_verified = False
                return None, {"status":"出价回执已确认", "bid_number":self.bid_number, "target":own,
                              "receipt_source":receipt}
            if self.no_attempts_confirmed:
                return None, None
            if own >= panel.highest:
                return self.leading_prefill_offer(data, panel, own, now) if stable_ranks else (None, None)
            if stable_ranks:
                self.plan = None
            plan = None
        if (self.rejected or (own > 0 and self.bid_number == 0) or type(panel.attempts_left) is not int
                or panel.attempts_left < 1 or now-self.last_tap < .16 or not self.allow_fresh_clock(data.get("timer"))
                or data.get("bid_increments", {}).get("small") != self.step):
            return None, None
        if not self.on_price_grid(panel.amount):
            self.previous_quote = None
            return None, None
        if (prefill and not self.lead_prefill_verified and self.bid_number == prefill.bid_number
                and now-self.last_tap < UI_TIMING.incremental_seconds):
            return None, None
        wallet, spent = data.get("wallet"), data.get("this_round_spent")
        if type(wallet) is not int or type(spent) is not int:
            return None, None
        target = panel.highest+self.step if panel.highest else self.opening
        if self.max_price is not None and target > self.max_price:
            key = target, "stage_cap"
            if key != self.last_decision:
                self.last_decision = key
                return None, {"status": "达到场次阶段报价上限", "target": target, "cap": self.max_price}
            return None, None
        quote = own, panel.highest, panel.amount, panel.attempts_left, panel.confirm_label, panel.confirm_enabled
        stable = self.previous_quote == quote
        self.previous_quote = quote
        if not stable or not stable_ranks or target > wallet or panel.amount > target:
            return None, None
        prefilling = self.restrict_final_bid and data["timer"] > self.window_seconds
        if prefilling and panel.amount == target:
            return None, None
        pending_offer = plan and not plan.finished and plan.target == target
        if (plan and not pending_offer and plan.raises and not plan.submitted
                and panel.amount != plan.starting_amount+plan.added and now-self.last_tap < .70):
            return None, None
        if self.guide is None:
            return None, None
        values = self.guide.box_values(data)
        estimate = fmean(values)
        errors = getattr(self.guide, "value_errors", ()) if len(values) > 1 else ()
        return_values = (self.guide.grade_return_values(data, values)
                         if getattr(self.guide, "grade_forecast", None) in ("conditioned_return", "upside_return") else values)

        def forecast_details(risk: tuple[float, float | None]) -> dict:
            total_cost = target + spent + self.entry_fee
            modeled, observed = risk
            detail = {"box_price_distribution":forecast_quantiles(values),
                      "box_price_samples":values,
                      "if_won_net_distribution":forecast_quantiles(value-total_cost for value in values),
                      "if_won_loss_probability":round(modeled, 4),
                      "if_won_total_cost":total_cost,
                      "if_won_worst_decile_mean_net":round(worst_decile(values)-total_cost)}
            if return_values is not values:
                detail.update(return_box_price_distribution=forecast_quantiles(return_values),
                              return_estimated_value=round(fmean(return_values)))
            if z_floor := getattr(self.guide, "confirmed_z_floor", None):
                detail["confirmed_z_value_floor"] = z_floor
            if errors:
                detail["historical_error_price_distribution"] = forecast_quantiles(max(0, estimate+error) for error in errors)
                detail["historical_if_won_loss_probability"] = round(observed, 4)
                detail["historical_value_samples"] = len(errors)
            if (self.tail_guard is not None and (candidate := getattr(self.guide, "reference_cap_candidate", None))
                    and (alternative := candidate(data, values))):
                width, tail_steps = self.tail_guard
                wide = self.guide.wider_risk_values(data, alternative, width)
                shadow_risk = fmean(value < total_cost for value in alternative)
                wide_risk = fmean(value < total_cost for value in wide)
                tail_net = worst_decile(wide)-total_cost
                detail["reference_cap_shadow"] = {"box_price_distribution":forecast_quantiles(alternative),
                    "if_won_loss_probability":round(shadow_risk, 4), "wider_win_loss_probability":round(wide_risk, 4),
                    "wider_worst_decile_mean_net":round(tail_net),
                    "risk_would_allow":max(shadow_risk, wide_risk) <= self.aggression.level/200
                                      and tail_net >= -tail_steps*self.step}
            return detail

        def loss_risk(price: int) -> tuple[float, float | None]:
            all_in = price + spent + self.entry_fee
            modeled = sum(value < all_in for value in values)/len(values)
            observed = bisect_left(errors, all_in-estimate)/len(errors) if errors else None
            return modeled, observed

        risk_limit = self.rebid_loss_risk_limit
        guarded_risk = loss_risk(target) if risk_limit is not None and (self.bid_number or self.guard_first_bid) else None
        risk, observed = guarded_risk if guarded_risk is not None else (None, None)
        risk_details = ({"win_loss_risk":round(risk, 4), "win_loss_risk_limit":risk_limit,
                         "historical_win_loss_risk":round(observed, 4) if observed is not None else None,
                         "historical_risk_would_wait":observed > risk_limit if observed is not None else None,
                         "historical_value_samples":len(errors)} if guarded_risk is not None else {})
        wider_values = ()
        if self.tail_guard is not None:
            width, tail_steps = self.tail_guard
            wider_values = self.guide.wider_risk_values(data, values, width)
            loss_limit = tail_steps*self.step
            tail_value = worst_decile(wider_values)

        def tail_risk(price: int) -> tuple[bool, dict]:
            if not wider_values:
                return False, {}
            all_in = price + spent + self.entry_fee
            chance = sum(value < all_in for value in wider_values)/len(wider_values)
            tail_net = tail_value-all_in
            return chance > self.aggression.level/200 or tail_net < -loss_limit, {
                "wider_win_loss_probability":round(chance, 4), "wider_worst_decile_mean_net":round(tail_net),
                "wider_tail_loss_limit":loss_limit}

        if risk is not None and risk_limit is not None and risk > risk_limit:
            key = target, "win_risk", prefilling
            if key != self.last_decision:
                self.last_decision = key
                status = "跟价亏损概率过高，等待" if self.bid_number else "首笔中标亏损概率过高，等待"
                return None, {"status":status, "target":target,
                              "estimated_value":round(estimate), **risk_details, **forecast_details(guarded_risk),
                              "bid_number":self.bid_number+1}
            return None, None
        blocked, wider_details = tail_risk(target)
        if blocked:
            key = target, "loss_tail", prefilling
            if key != self.last_decision:
                self.last_decision = key
                return None, {"status":"终拍尾部亏损超限，等待", "target":target,
                              "estimated_value":round(estimate), "bid_number":self.bid_number+1,
                              **risk_details, **wider_details, **forecast_details(guarded_risk or loss_risk(target))}
            return None, None
        rivals = self.guide.rival_prices
        delays = getattr(self.guide, "reply_delays", ())
        remaining = data["timer"]
        elapsed = now-self.highest_since if panel.highest else 0.
        active_bidders = sum(amount > 0 for amount in ranks.values())
        after_offer = max(remaining, 5)

        def returns(minimum: int, current: int):
            options = {"rival_prices":rivals, "step":self.step, "aggression":self.aggression,
                       "rival_entry_fee":self.entry_fee}
            if self.reply_profiles is not None and current:
                other, ours = self.reply_profiles
                since = elapsed if current == panel.highest else 0.
                waiting = other.chance(current, round(remaining+since), active_bidders, since, remaining)
                bidding = ours.chance(minimum, after_offer, active_bidders+(own == 0), 0., after_offer)
                return timed_auction_returns(return_values, minimum, current, self.rebate,
                                             wait_reply_chance=waiting, bid_reply_chance=bidding, **options)
            return expected_auction_returns(return_values, minimum, current, self.rebate, self.unsold_penalty,
                                            wait_reply_chance=reply_chance(delays, elapsed, remaining) if panel.highest else 1.,
                                            bid_reply_chance=reply_chance(delays, 0., after_offer), **options)

        win, wait = returns(target, panel.highest)
        note = None
        key = target, win > wait, prefilling
        if key != self.last_decision:
            self.last_decision = key
            status = "提前预填报价" if win > wait and prefilling else "按平均净收益出价" if win > wait else "按平均净收益等待"
            note = {"status":status,
                    "target":target, "estimated_value":round(estimate), "exact_box_value":len(values) == 1,
                    "expected_bid_increment":round(win), "expected_wait_increment":round(wait),
                    "aggression":self.aggression.level,
                    "bid_number":self.bid_number+1, **risk_details, **wider_details,
                    **forecast_details(guarded_risk or loss_risk(target))}
        if win <= wait:
            return None, note
        if pending_offer:
            return plan.next_button(panel), note
        allow_jump = panel.jump_enabled and data.get("bid_increments", {}).get("large") == self.jump
        gap = target-panel.amount
        jumps, remainder = divmod(gap, self.jump) if allow_jump else (0, gap)
        steps, remainder = divmod(remainder, self.step)
        if remainder or not enough_bid_time(data.get("timer"), jumps+steps, jump=False):
            return None, note
        plan = BidPlan(target, jumps+steps, panel, allow_jump=allow_jump, step=self.step, jump=self.jump,
                       dynamic_controls=self.dynamic_controls)
        button = plan.next_button(panel)
        if button:
            self.plan, self.confirmed = plan, False
        return button, note

    def applied(self, panel: BidPanel, button: str, now: float) -> dict:
        number = self.bid_number+1
        if (self.plan and self.plan.submitted and self.confirmed and button == self.plan.step_button
                and (selected := self.leading_prefill_target(panel, self.last_confirmed_price)) is not None):
            self.lead_prefill = LeadingPrefill(panel.highest, selected, panel.attempts_left, self.bid_number)
            self.lead_prefill_seen = False
            self.lead_prefill_verified = False
            self.last_tap = now
            return {"status":"领先预填已点击", "button":button, "amount_before":panel.amount,
                    "highest_before":panel.highest, "target":selected, "bid_number":number,
                    "attempts_before":panel.attempts_left, "prefill_steps":(selected-panel.highest)//self.step}
        result = super().applied(panel, button, now)
        if self.plan.submitted:
            self.bid_number = number
            self.overtaken_since = None
        result["bid_number"] = number
        return result
