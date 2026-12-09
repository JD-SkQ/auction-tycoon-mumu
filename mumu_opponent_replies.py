"""Calibrate visible follow-up bidding from settled rounds."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
from statistics import fmean, median

from mumu_bid_windows import CounterofferSample, LeadHistory, MarketOffer, lead_history, price_band
from mumu_box_value import match_order


HISTORY_MODES = {"pace": "price_clock_pace", "jump": "price_clock_jump", "both": "price_clock_history"}
BIDDER_HISTORY_MODE = "price_clock_bidders_history"


@dataclass(frozen=True)
class ReplyCase:
    recording: str
    lead_seat: int
    price: int
    clock: int | None
    bidders: int
    reply: CounterofferSample | None
    history: LeadHistory | None = None
    lead_offset_steps: int | None = None


def market_cases(recording: str, tape: tuple[MarketOffer, ...], *, step: int = 20_000,
                 opening: int | None = None) -> tuple[ReplyCase, ...]:
    leads: list[tuple[MarketOffer, int, int, int | None]] = []
    prices = [0] * 4
    top = 0
    for offer in tape:
        previous = prices[offer.seat]
        prices[offer.seat] = offer.price
        if offer.price <= top:
            continue
        minimum = top + step if top else opening
        offset = offer.price - minimum if minimum is not None else None
        extra_steps = offset//step if offset is not None and offset >= 0 and offset % step == 0 else None
        top = offer.price
        participants = sum(price > 0 for price in prices)
        if leads and offer.seconds == leads[-1][0].seconds:
            # A single image cannot establish exactly which price immediately preceded its last lead.
            leads[-1] = (offer, previous, participants, None)
        else:
            leads.append((offer, previous, participants, extra_steps))

    cases = []
    visible = [lead for lead, _, _, _ in leads]
    for index, (lead, _, bidders, extra_steps) in enumerate(leads):
        reply = None
        if index+1 < len(leads):
            next_bid, prior_price, _, _ = leads[index+1]
            if next_bid.seat == lead.seat:
                # A hidden interruption cannot be attributed to another seat.
                continue
            reply = CounterofferSample(lead.price, round(next_bid.seconds-lead.seconds, 2),
                                       next_bid.price-lead.price, max(0, next_bid.price-(prior_price or lead.price)))
        history = lead_history(visible[:index], lead.seconds, step)
        cases.append(ReplyCase(recording, lead.seat, lead.price, lead.seconds_left, bidders, reply, history, extra_steps))
    return tuple(cases)


def clock_band(seconds: int | None) -> int | None:
    if seconds is None or seconds <= 0:
        return None
    return 0 if seconds <= 7 else 1 if seconds <= 15 else 2


class ReplyProfile:
    """Estimate chance and size of the next visible competing bid."""

    def __init__(self, cases: list[ReplyCase], mode: str = "price_clock", *, price_breaks: tuple[int, ...] | None = None):
        self.mode = mode
        self.price_breaks = price_breaks
        self.uses_history = mode == BIDDER_HISTORY_MODE or mode in HISTORY_MODES.values()
        self.counts: dict[tuple, list[int]] = {}
        self.replies: dict[tuple, list[CounterofferSample]] = {}
        for case in cases:
            for key, _ in self.keys(case.price, case.clock, case.bidders, case.history):
                row = self.counts.setdefault(key, [0, 0])
                row[0] += 1
                if case.reply is not None:
                    row[1] += 1
                    self.replies.setdefault(key, []).append(case.reply)

    def keys(self, price: int, seconds: int | None, bidders: int, history: LeadHistory | None = None):
        cost = price_band(price) if self.price_breaks is None else bisect_left(self.price_breaks, price)
        time = clock_band(seconds)
        yield (), 2
        if self.mode != "global":
            yield (cost,), 10
        if (self.uses_history or self.mode in ("price_clock", "price_clock_bidders")) and time is not None:
            yield (cost, time), 15
        if self.mode in ("price_clock_bidders", BIDDER_HISTORY_MODE) and time is not None:
            yield (cost, time, min(3, bidders)), 18
        if history is None or time is None:
            return
        if self.mode in ("price_clock_pace", "price_clock_history"):
            yield (cost, time, "pace", history.recent_quotes), 14
        if self.mode == "price_clock_jump" and history.previous_jump is not None:
            yield (cost, time, "jump", history.previous_jump), 14
        if self.mode == "price_clock_history" and history.previous_jump is not None:
            yield (cost, time, "pace_jump", history.recent_quotes, history.previous_jump), 20
        if self.mode == BIDDER_HISTORY_MODE:
            activity = min(3, bidders)
            yield (cost, time, activity, "pace", history.recent_quotes), 14
            if history.previous_jump is not None:
                yield (cost, time, activity, "pace_jump", history.recent_quotes, history.previous_jump), 20

    def probability(self, price: int, seconds: int | None, bidders: int, history: LeadHistory | None = None) -> float:
        probability = .5
        for key, strength in self.keys(price, seconds, bidders, history):
            total, replied = self.counts.get(key, (0, 0))
            probability = (replied + strength*probability)/(total + strength)
        return probability

    def draw(self, price: int, seconds: int | None, bidders: int, roll: float,
             history: LeadHistory | None = None) -> CounterofferSample | None:
        probability = self.probability(price, seconds, bidders, history)
        if roll >= probability:
            return None
        for key, _ in reversed(tuple(self.keys(price, seconds, bidders, history))):
            replies = self.replies.get(key, ())
            if replies:
                return replies[min(len(replies)-1, int(roll/probability*len(replies)))]
        return None


def verified_cases(path: Path, last: int):
    from mumu_auction_sim import STEP, read_samples
    from mumu_bid_windows import market_offer_trace

    for profile in read_samples([path]):
        folder = profile.id.split("/", 1)[1]
        number = match_order(folder)[0]
        if number > last or profile.market_offers is None or type(profile.own_final_bid) is not int:
            continue
        raw = (path/folder/"events.jsonl").read_text(encoding="utf-8").splitlines()
        offers = market_offer_trace([json.loads(row) for row in raw], profile.opening, STEP, include_own=True)
        if offers is None or tuple(offer for offer in offers if offer.seat != 0) != profile.market_offers:
            continue
        if max((offer.price for offer in offers if offer.seat == 0), default=0) != profile.own_final_bid:
            continue
        yield number, bool(profile.own_final_bid), market_cases(profile.id, offers, step=STEP, opening=profile.opening)


def score(model: ReplyProfile, baseline: ReplyProfile, cases: list[ReplyCase], *, reference_name="只看价格") -> dict:
    by_match = defaultdict(list)
    probabilities, outcomes = [], []
    for case in cases:
        actual = float(case.reply is not None)
        predicted = model.probability(case.price, case.clock, case.bidders, case.history)
        reference = baseline.probability(case.price, case.clock, case.bidders, case.history)
        probabilities.append(predicted)
        outcomes.append(actual)
        by_match[case.recording].append((predicted-actual)**2-(reference-actual)**2)
    per_round = [fmean(deltas) for deltas in by_match.values()]
    rng = Random(70813)
    interval = sorted(fmean(rng.choices(per_round, k=len(per_round))) for _ in range(2000)) if per_round else [0]*2000
    return {"报价时点":len(cases), "录像数":len(by_match), "实录跟价率":round(fmean(outcomes), 4) if cases else None,
            "平均预测跟价率":round(fmean(probabilities), 4) if cases else None,
            "Brier误差":round(fmean((p-y)**2 for p,y in zip(probabilities,outcomes,strict=True)), 5) if cases else None,
            f"相对{reference_name}的每局平均误差变化":round(fmean(per_round), 5) if per_round else None,
            "误差变化95%区间":[round(interval[50], 5),round(interval[1949], 5)] if per_round else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument("--train-through", type=int, default=97, help="拟合只用该局及之前的录像")
    parser.add_argument("--recent-from", type=int, default=120, help="单列近期留出的起始局号")
    parser.add_argument("--compare-history", action="store_true", help="比较报价频率与上次跳价对跟价判断的影响")
    args = parser.parse_args()
    if not 1 <= args.train_through < args.last:
        parser.error("拟合阶段之后须留下实盘录像")
    records = list(verified_cases(args.data, args.last))
    training = [case for number, own_played, cases in records if number <= args.train_through and not own_played for case in cases]
    if not training:
        raise ValueError("较早录像缺少可验证且本席未出价的对局")
    profiles = {name:ReplyProfile(training, mode) for name, mode in (
        ("固定跟价率", "global"), ("只看价格", "price"), ("价格与时间", "price_clock"),
        ("价格、时间与已出价人数", "price_clock_bidders"))}
    reference = "只看价格"
    if args.compare_history:
        reference = "价格与时间"
        profiles.update({name:ReplyProfile(training, HISTORY_MODES[mode]) for mode,name in (
            ("pace", "加入最近加价次数"), ("jump", "加入上次跳价"), ("both", "加入次数和跳价"))})
    results = {}
    split = max(args.train_through+1, args.recent_from)
    for low, high in ((args.train_through+1, min(split-1,args.last)), (split, args.last)):
        if low > high:
            continue
        name = f"第{low}至{high}局"
        periods = [(own, cases) for number, own, cases in records if low <= number <= high]
        groups = {"本席全程未出价":[case for own, cases in periods if not own for case in cases],
                  "本席可见领先报价":[case for _, cases in periods for case in cases if case.lead_seat == 0]}
        if args.compare_history:
            groups["其他席的可见领先报价"] = [case for _, cases in periods for case in cases if case.lead_seat != 0]
        results[name] = {group:{name:score(model, profiles[reference], cases, reference_name=reference)
                                for name,model in profiles.items()}
                         for group, cases in groups.items() if cases}
    pools = {}
    for cost, price in enumerate((120_000,240_000,300_000)):
        for clock in (None, 7, 15, 30):
            cases = [case for case in training if price_band(case.price)==cost and clock_band(case.clock)==clock_band(clock)]
            delays = [case.reply.delay for case in cases if case.reply is not None]
            pools[f"{price}/{clock}"] = {"报价时点":len(cases),"有跟价":len(delays),
                                          "可见跟价中位秒数":median(delays) if delays else None,
                                          "估计跟价率":round(profiles["价格与时间"].probability(price,clock,2),4)}
    report = {"拟合至":args.train_through,"验证至":args.last,"拟合报价时点":len(training),"配对基线":reference,
              "拟合对局数":len({case.recording for case in training}),"池":pools,"结果":results}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    for window, groups in results.items():
        for name, group in groups.items():
            print(window,name,{key:(value["报价时点"],value["实录跟价率"],value["Brier误差"])
                              for key,value in group.items()},flush=True)


if __name__ == "__main__":
    main()
