"""Replay visible quotes and model how much time a bid sequence gets."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from statistics import median
from typing import Literal, TYPE_CHECKING

from mumu_box_value import match_order

if TYPE_CHECKING:
    from mumu_opponent_replies import ReplyProfile


FINAL_SECONDS = 30
LATE_BID_SECONDS = 5
LATE_REPLY_SECONDS = 7


class FinalExpiryGuard:
    """Keep an expired countdown closed until a new highest bid confirms its reset."""

    def __init__(self):
        self.latest_highest: int | None = None
        self.expired = False
        self.expired_at_price: int | None = None

    def read(self, seconds: int | None, observation: dict) -> int | None:
        ranks = {row.get("seat"): row.get("amount") for row in observation.get("leaderboard", ())}
        highest = (observation.get("my_bid_panel") or {}).get("highest")
        earlier_highest = self.latest_highest
        if (set(ranks) != {"1P", "2P", "3P", "4P"} or not all(type(v) is int and v >= 0 for v in ranks.values())
                or type(highest) is not int or highest != max(ranks.values())
                or (earlier_highest is not None and highest < earlier_highest)):
            highest = None
        if highest is not None:
            self.latest_highest = highest
        if seconds == 0 and not self.expired:
            self.expired = True
            self.expired_at_price = earlier_highest if earlier_highest is not None else highest
        if self.expired:
            if self.expired_at_price is None:
                self.expired_at_price = highest
            if (seconds is not None and 0 < seconds <= LATE_BID_SECONDS and highest is not None
                    and self.expired_at_price is not None and highest > self.expired_at_price):
                self.expired = False
            else:
                return 0
        return seconds


@dataclass(frozen=True)
class MarketOffer:
    seconds: float
    seat: int
    price: int
    seconds_left: int | None = None


@dataclass(frozen=True)
class LeadHistory:
    recent_quotes: int
    previous_jump: bool | None


def lead_history(offers: Sequence[MarketOffer], at: float, step: int) -> LeadHistory:
    recent = 0
    latest = []
    for offer in reversed(offers):
        if offer.seconds >= at:
            continue
        if len(latest) < 2:
            latest.append(offer)
        if at - offer.seconds <= LATE_BID_SECONDS:
            recent += 1
        if len(latest) == 2 and (recent >= 3 or at - offer.seconds > LATE_BID_SECONDS):
            break
    jump = latest[0].price - latest[1].price > step if len(latest) == 2 else None
    return LeadHistory(min(3, recent), jump)


@dataclass(frozen=True)
class MarketTrace:
    started_at: float
    opening_timer: int | None
    offers: tuple[MarketOffer, ...]


def market_offer_trace(events: list[dict], opening: int, step: int, *,
                       include_own: bool = False) -> tuple[MarketOffer, ...] | None:
    trace = read_market_trace(events, opening, step, include_own=include_own)
    return trace.offers if trace is not None else None


def read_market_trace(events: list[dict], opening: int, step: int, *,
                      include_own: bool = False) -> MarketTrace | None:
    start = None
    opening_timer = None
    previous = [0] * 4
    offers = []
    interrupted = False
    for event in events:
        if event.get("recording_break") and start is not None:
            interrupted = True
        panel = event.get("my_bid_panel")
        ranking = event.get("leaderboard", [])
        if event.get("phase") != "最终拍卖" or not panel or len(ranking) != 4:
            continue
        if interrupted:
            return None
        by_seat = {row.get("seat"): row.get("amount") for row in ranking}
        if set(by_seat) != {"1P", "2P", "3P", "4P"} or not all(
            type(price) is int and (price == 0 or (price >= opening and (price-opening) % step == 0))
            for price in by_seat.values()
        ):
            continue
        prices = [by_seat[f"{i+1}P"] for i in range(4)]
        if panel.get("highest") != max(prices) or any(price < old for price, old in zip(prices, previous, strict=True)):
            continue
        timer = event.get("timer")
        if start is None:
            if any(prices) or panel.get("amount") != opening or not panel.get("confirm_enabled"):
                continue
            start = event["seconds"]
            if type(timer) is int and 0 < timer <= FINAL_SECONDS:
                opening_timer = timer
        elapsed = round(event["seconds"]-start, 2)
        for seat in sorted(range(4), key=prices.__getitem__):
            if (seat or include_own) and prices[seat] > previous[seat]:
                offers.append(MarketOffer(elapsed, seat, prices[seat], timer if type(timer) is int else None))
        previous = prices
    return MarketTrace(start, opening_timer, tuple(offers)) if start is not None else None


@dataclass(frozen=True)
class CounterofferSample:
    lead_price: int
    delay: float | None = None
    markup: int = 0
    bid_increase: int = 0


def counteroffer_samples(offers: tuple[MarketOffer, ...], *, late_only: bool = False) -> tuple[CounterofferSample, ...]:
    leads = []
    values = [0] * 4
    highest = 0
    deadline = FINAL_SECONDS
    for offer in offers:
        previous = values[offer.seat]
        values[offer.seat] = offer.price
        if offer.price > highest:
            seconds_left = offer.seconds_left if offer.seconds_left is not None else deadline - offer.seconds
            leads.append((offer, previous, seconds_left))
            highest = offer.price
            deadline = max(deadline, offer.seconds + LATE_BID_SECONDS)
    samples = []
    for i, (lead, _, seconds_left) in enumerate(leads):
        if late_only and not 0 < seconds_left <= LATE_REPLY_SECONDS:
            continue
        if i+1 >= len(leads):
            samples.append(CounterofferSample(lead.price))
            continue
        answer, previous, _ = leads[i+1]
        if answer.seat != lead.seat and answer.seconds > lead.seconds:
            samples.append(CounterofferSample(lead.price, round(answer.seconds-lead.seconds, 2),
                                              answer.price-lead.price, answer.price-(previous or lead.price)))
    return tuple(samples)


def price_band(price: int) -> int:
    return 0 if price <= 120_000 else 1 if price <= 240_000 else 2


def counteroffer_bands(histories: list[tuple[MarketOffer, ...]], *, late_only: bool = False
                       ) -> tuple[tuple[CounterofferSample, ...], ...]:
    bands = [[], [], []]
    for history in histories:
        for row in counteroffer_samples(history, late_only=late_only):
            bands[price_band(row.lead_price)].append(row)
    return tuple(tuple(band) for band in bands)


AUCTION_CARD_LABELS = frozenset(("竞价", "已领先", "被超越", "成交", "流拍", "已下架"))


def clue_bid_slot(event: dict, shown_slot: int | None) -> int | None:
    moved = event.get("auction_reordered_slot")
    if (isinstance(moved, (list, tuple)) and len(moved) == 2
            and moved[0] in (1, 2, 3) and moved[1] in (1, 2, 3) and moved[0] != moved[1]):
        if shown_slot == moved[0]:
            return moved[1]
        if shown_slot == moved[1]:
            # That position is already accounted for by the confirmed card.
            return None
    return shown_slot


def clue_auction_openings(events: Iterable[dict], *, max_increment: int | None = 1000) -> dict[tuple[int, int], dict]:
    def valid(price):
        return type(price) is int and price >= 100 and price % 100 == 0 and (
            max_increment is None or price <= max_increment)

    direct = {}
    implied = defaultdict(lambda: defaultdict(dict))
    for event in events:
        round_no = event.get("round")
        if event.get("phase") != "线索拍卖" or type(round_no) is not int:
            continue
        for card in event.get("clues", []):
            slot = clue_bid_slot(event, card.get("slot"))
            if slot not in (1, 2, 3):
                continue
            key = round_no, slot
            first = card.get("first_seen") or {}
            opening = first.get("price")
            if slot == card.get("slot") and first.get("bid_seen") is False and valid(opening):
                direct.setdefault(key, {"price": opening, "source": "出价前读取", "seconds": first.get("seconds", event["seconds"])})
            amounts = [bid.get("amount") for bid in card.get("visible_bids", [])]
            price = card.get("displayed_price")
            if (card.get("button") != "竞价" or type(price) is not int or not amounts
                    or not all(type(amount) is int and amount > 0 for amount in amounts)):
                continue
            highest = max(amounts)
            step = price-highest
            if valid(step) and all(amount % step == 0 for amount in (*amounts, price)):
                implied[key][step].setdefault(event["seconds"], {"seconds": event["seconds"],
                                                "video_frame": event.get("video_frame"),
                                                "highest_visible_bid": highest, "next_button_price": price})
    for key, candidates in implied.items():
        if key in direct or len(candidates) != 1:
            continue
        step, snapshots = next(iter(candidates.items()))
        direct[key] = {"price": step, "source": "下一笔报价减当前最高价", "supporting_snapshots": len(snapshots),
                       "example": next(iter(snapshots.values()))}
    return direct


@dataclass(frozen=True)
class QuoteWindow:
    recording: str
    highest: int
    shown_amount: int
    started: float
    ended: float
    end_reason: str

    @property
    def duration(self) -> float:
        return round(self.ended - self.started, 2)


def recorded_windows(folder: Path) -> list[QuoteWindow]:
    windows = []
    for summary in sorted(folder.glob("*/summary.json"), key=lambda file: match_order(file.parent.name)):
        source = summary.with_name("events.jsonl")
        events = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
        final = [event for event in events if event.get("my_bid_panel")]
        if not final:
            continue
        recording = f"{folder.name}/{summary.parent.name}"
        highest = -1
        active: tuple[int, float] | None = None
        for event in final:
            panel = event["my_bid_panel"]
            current, shown, now = panel.get("highest"), panel.get("amount"), event["seconds"]
            ranks = {row.get("seat"): row.get("amount") for row in event.get("leaderboard", [])}
            if (set(ranks) != {"1P", "2P", "3P", "4P"} or not all(isinstance(n, int) for n in ranks.values())
                    or ranks["1P"] or not isinstance(current, int) or current < highest or current != max(ranks.values())):
                continue
            closed = panel.get("confirm_label") in ("已领先", "资金不足", "余额不足")
            if active and (current > highest or (isinstance(shown, int) and shown != active[0]) or closed):
                if now > active[1]:
                    reason = "最高价上涨" if current > highest else ("出价按钮失效" if closed else "出价框刷新")
                    windows.append(QuoteWindow(recording, highest, *active, now, reason))
                active = None
            highest = current
            can_open = current == 0 and shown == 80_000 and panel.get("confirm_enabled")
            can_raise = (current > 0 and isinstance(shown, int) and 0 < shown <= current
                         and (current-shown) % 20_000 == 0 and (panel.get("raise_enabled") or panel.get("jump_enabled"))
                         and panel.get("confirm_label") == "请提高出价")
            if active is None and panel.get("attempts_left") == 5 and (can_open or can_raise):
                active = shown, now
        if active is not None and final[-1]["seconds"] > active[1]:
            windows.append(QuoteWindow(recording, highest, *active, final[-1]["seconds"], "最后可见拍卖画面"))
    return windows


@dataclass(frozen=True)
class ExecutionWindows:
    opening: tuple[float, ...]
    competing: tuple[float, ...]
    competing_behind: tuple[int, ...] = ()
    confirm_seconds: float = .20
    # The visible amount rolls to its new value before another safe tap can be sent.
    incremental_seconds: float = .80
    allow_jump: bool = True
    clocked_market: bool = False
    counteroffers: tuple[tuple[CounterofferSample, ...], ...] = ()
    own_confirm_limit: int = 1
    follow_up_reserve: int | None = None
    follow_up_seconds: int | None = None
    follow_up_minimum_only: bool = False
    first_offer_offset: int | None = None
    first_offer_seconds: int | None = None
    late_counteroffers: tuple[tuple[CounterofferSample, ...], ...] = ()
    follow_up_confirm_seconds: int | None = None
    reply_profile: ReplyProfile | None = None
    first_offer_confirm_seconds: int | None = None
    first_observation_seconds: float | None = None
    opening_timer: int | None = None
    minimum_button: Literal["fixed", "floating"] | None = None
    fit_bid_timing: bool = False

    @classmethod
    def from_windows(cls, windows: list[QuoteWindow], training_ids: set[str]) -> ExecutionWindows:
        selected = [case for case in windows if case.recording in training_ids and case.duration > 0]
        beginning = tuple(sorted(case.duration for case in selected if case.highest == 0))
        behind_steps = [(case.duration, (case.highest-case.shown_amount)//20_000)
                        for case in selected if case.highest > 0]
        competing = tuple(sorted(behind_steps))
        if not beginning or not competing:
            raise ValueError("需要训练集中的开局报价窗口和已有人出价的窗口")
        return cls(beginning, tuple(length for length, _ in competing), tuple(behind for _, behind in competing))

    def permits(self, roll: float, *, opening: bool, raises: int, jump: bool = True) -> bool:
        samples = self.opening if opening else self.competing
        index = min(len(samples)-1, int(roll*len(samples)))
        behind = 0 if opening else self.lag_steps(roll)
        needed = self.required_time(raises + behind, jump=jump and self.allow_jump)
        visible_until = samples[index]
        return visible_until >= needed

    def lag_steps(self, roll: float) -> int:
        if not self.competing_behind:
            return 0
        index = min(len(self.competing_behind)-1, int(roll*len(self.competing_behind)))
        return self.competing_behind[index]

    def prefill_time(self, raises: int, *, jump: bool) -> float:
        clicks = raises//5 + raises%5 if jump else raises
        return clicks*self.incremental_seconds

    def required_time(self, raises: int, *, jump: bool) -> float:
        return self.confirm_seconds + self.prefill_time(raises, jump=jump)

    def can_finish_bid(self, seconds: int | None, raises: int, *, jump: bool) -> bool:
        return type(seconds) is int and raises >= 0 and seconds > self.required_time(raises, jump=jump)

    def report(self) -> dict:
        competing_behind = self.competing_behind or (0,) * len(self.competing)
        return {"confirm_seconds_assumed": self.confirm_seconds,
                "seconds_per_increment_assumed": self.incremental_seconds,
                "training_opening_windows": len(self.opening), "training_competing_windows": len(self.competing),
                "models_100000_button": self.allow_jump,
                "sufficient_time_by_raise_count": [
                    {"equivalent_20000_raises": n,
                     "opening_seconds": round(self.required_time(n, jump=self.allow_jump), 2),
                     "opening": sum(t >= self.required_time(n, jump=self.allow_jump) for t in self.opening),
                     "competing": sum(t >= self.required_time(n+behind, jump=self.allow_jump)
                                      for t, behind in zip(self.competing, competing_behind, strict=True))}
                    for n in range(7)]}


def main() -> int:
    parser = argparse.ArgumentParser(description="从对局录像记录提取最终拍卖的可见报价窗口")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    windows = recorded_windows(args.data)
    report = {"recordings": len({case.recording for case in windows}), "observed_ui_windows": len(windows),
              "median_seconds": round(median(case.duration for case in windows), 2) if windows else None,
              "windows": [{**asdict(case), "seconds": case.duration} for case in windows]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"从 {report['recordings']} 局提取了 {len(windows)} 个报价窗口")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
