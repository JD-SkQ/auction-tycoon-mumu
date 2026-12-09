"""CPU auction model fitted to observed public-room logs. No emulator dependencies."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from random import Random
from statistics import fmean, median, pstdev, stdev
from typing import Callable

from mumu_box_value import CATALOG_PATH, PER_CELL_VALUE, clue_metric, complete_settlement, read_catalog
from mumu_bid_windows import AUCTION_CARD_LABELS, MarketOffer, clue_auction_openings, clue_bid_slot, market_offer_trace
from mumu_catalog_box import CatalogPrior, read_layouts
from mumu_clue_sim import ClueBook, CluePrior, ClueRule, answer, public_clue_reads


ROOT = Path(__file__).resolve().parent
STEP = 20_000
DEFAULT_OPENING = 80_000
SEATS = 4
FINAL_ATTEMPTS = 5
UNSOLD_PENALTY = 100_000
SIMULATED_ENTRY_FEE = 300_000 // 80
FREE_CLUE_LIMIT = 3
CLUES_PER_OFFER = 3
CLUE_STAGES = ("线索购买", "公共线索", "线索拍卖", "抢拍阶段")
CLUE_SIGNAL_NOISE = (3.7, 2.8, 2.1)


@dataclass(frozen=True)
class Aggression:
    level: int = 50

    def __post_init__(self) -> None:
        if type(self.level) is not int or not 0 <= self.level <= 100:
            raise ValueError("激进度须为 0 到 100 的整数")

    @property
    def valuation_adjustment(self) -> int:
        return (self.level - 50) * 1000

    @property
    def clue_budget(self) -> int:
        return max(0, (self.level - 50) * 200)

    def loss_adjusted_profit(self, profit: float) -> float:
        return profit + max(0., -profit) * (self.level - 50) / 100


@dataclass(frozen=True)
class ClueLot:
    round: int
    slot: int
    opening: int
    observed_bids: tuple[int, ...]
    rule: ClueRule | None = None
    rival_bids_by_seat: tuple[int, int, int] | None = None
    panel_rule: ClueRule | None = None
    rival_bid_timing: tuple[tuple[tuple[float, int], ...], ...] | None = None
    opening_visibility: tuple[float | None, float | None] | None = None


@dataclass(frozen=True)
class ClueOffer:
    round: int
    slot: int
    tier: int
    rule: ClueRule | None = None


@dataclass(frozen=True)
class ClueObservation:
    seat: int
    round: int
    free_left: int
    estimate: float
    precision: float
    price: int
    affordable: bool
    offers: tuple[ClueOffer, ...]

    def legal(self) -> tuple[int, ...]:
        return (0, *(offer.slot for offer in self.offers if self.affordable))

    def state(self, legal: tuple[int, ...]) -> tuple[int, ...]:
        strengths = {offer.slot: offer.tier for offer in self.offers}
        return (-100, self.round, self.free_left, self.price//1_000, min(3, int(self.precision*2)),
                min(7, max(0, int(self.estimate//60_000))), sum(1 << action for action in legal),
                *(strengths.get(slot, -1) for slot in range(1, CLUES_PER_OFFER+1)))


@dataclass(frozen=True)
class MarketView:
    round: int
    phase: str
    estimate: float
    precision: float
    paid: int
    free_left: int
    balance: int | None


@dataclass(frozen=True)
class MarketPolicy:
    purchase: Callable[[ClueObservation], int] | None = None
    auction: Callable[[MarketView, tuple[ClueLot, ...]], tuple[int, int] | None] | None = None
    blitz: Callable[[MarketView, int], bool] | None = None
    blitz_signal_noise: float | None = 1.6
    same_phase_blitz_chance: float = .5


@dataclass(frozen=True)
class MatchSample:
    id: str
    value: int
    rounds: int
    opening: int
    rival_bids: tuple[int, ...]
    winner_cost: int | None
    winner_net: int | None
    my_delta: int | None
    rush_fee: int
    phase_trace: tuple[tuple[int, str], ...] = ()
    clue_lots: tuple[ClueLot, ...] = ()
    ordinary_price: int | None = None
    rush_seat: int | None = None
    free_offers: int = 0
    free_picks: int = 0
    own_final_bid: int | None = None
    own_opening_wallet: int | None = None
    clue_offers: tuple[ClueOffer, ...] = ()
    public_clues: tuple[tuple[int, ClueRule], ...] = ()
    market_offers: tuple[MarketOffer, ...] | None = None
    recorded_entry_fee: int | None = 0


def clue_tier(clue: dict) -> int:
    reveals = clue.get("reveals", [])
    metric = clue_metric(clue)
    if "完整信息" in reveals or metric in ("总价值", "最高单件价值", "价值"):
        return 2
    if (len(reveals) >= 2 or (clue.get("random_items") or 0) >= 3
            or metric in ("平均单件价值", PER_CELL_VALUE, "最高品质")):
        return 1
    return 0


def clue_auction_timing(events, openings, rules):
    """Time rival bids and the first verifiable opening price on each stable card."""
    starts = {}
    readings = defaultdict(list)
    empty_prices = {}
    displayed_at, derived_at = {}, {}
    earlier_highest = {}
    for event in events:
        turn, seconds, clock = event.get("round"), event.get("seconds"), event.get("timer")
        if (event.get("phase") != "线索拍卖" or turn is None or type(seconds) not in (int, float)
                or type(clock) is not int or clock <= 0 or event.get("model_clue")):
            continue
        cards = event.get("clues", ())
        matched = [(slot, card) for card in cards if (slot := clue_bid_slot(event, card["slot"])) is not None
                   and (rule := rules.get((turn, slot))) is not None and ClueRule.read(card["clue"]) == rule]
        if len(matched) == CLUES_PER_OFFER:
            starts.setdefault(turn, seconds)
        for slot, card in matched:
            key = turn, slot
            step = openings.get(key)
            if not step:
                continue
            visible = card.get("visible_bids", ())
            shown = card.get("displayed_price")
            if clock >= 3 and card.get("button") == "竞价" and type(shown) is int:
                if not visible and shown == step:
                    frame = event.get("capture_ns") or event.get("video_frame") or seconds
                    seen_at, earlier_frame = empty_prices.setdefault(key, (seconds, frame))
                    if frame != earlier_frame and seconds-seen_at >= .10:
                        displayed_at.setdefault(key, seconds)
                amounts = [bid.get("amount") for bid in visible]
                if (amounts and all(type(amount) is int and amount >= step and amount % step == 0 for amount in amounts)
                        and shown-max(amounts) == step):
                    highest = max(amounts)
                    prior = earlier_highest.setdefault(key, (highest, seconds))
                    if highest > prior[0] and seconds-prior[1] >= .10:
                        derived_at.setdefault(key, seconds)
            for bid in visible:
                seat, amount = bid.get("seat"), bid.get("amount")
                if seat not in ("2P", "3P", "4P") or type(amount) is not int or amount < step or amount % step:
                    continue
                bids = readings[turn, slot, seat]
                if not bids or amount > bids[-1][1]:
                    bids.append((seconds, amount))
    def relative(turn, seconds):
        return round(max(0, seconds-starts[turn]), 2) if seconds is not None else None

    timed_bids, opening_times = {}, {}
    for turn, slot in rules:
        if turn in starts:
            key = turn, slot
            timed_bids[key] = tuple(tuple((relative(turn, seconds), amount) for seconds, amount in readings[turn, slot, seat])
                                    for seat in ("2P", "3P", "4P"))
            opening_times[key] = relative(turn, displayed_at.get(key)), relative(turn, derived_at.get(key))
    return timed_bids, opening_times


def observed_market(events: list[dict], summary: dict, *, max_clue_increment: int | None = 1000):
    openings = {key: data["price"] for key, data in clue_auction_openings(events, max_increment=max_clue_increment).items()}
    paid = []
    free_offers = set()
    offers = {}
    auction_rules = {}
    full_panels = defaultdict(dict)
    for event in events:
        round_no, phase = event.get("round"), event["phase"]
        if not isinstance(round_no, int) or phase not in ("线索购买", "线索拍卖"):
            continue
        visible_panel = {}
        for card in event.get("clues", []):
            slot = clue_bid_slot(event, card.get("slot"))
            if not isinstance(slot, int) or not 1 <= slot <= CLUES_PER_OFFER:
                continue
            clue = card.get("clue") or {}
            rule = ClueRule.read(clue)
            key = (round_no, slot)
            if phase == "线索拍卖" and rule and (card.get("button") in AUCTION_CARD_LABELS or card.get("visible_bids")):
                auction_rules.setdefault(key, rule)
                visible_panel[slot] = rule
            if phase == "线索购买" and card.get("button") in ("免费", "购买") and clue:
                if key not in offers or (offers[key].rule is None and rule):
                    offers[key] = ClueOffer(*key, clue_tier(clue), rule)
            if phase == "线索购买" and card.get("button") == "购买":
                price = card.get("displayed_price")
                if isinstance(price, int) and 100 <= price <= 10_000:
                    paid.append(price)
            if phase == "线索购买" and card.get("button") == "免费" and card.get("displayed_price") == 0:
                free_offers.add((round_no, card["slot"]))
        if (len(visible_panel) == CLUES_PER_OFFER and "tab" not in event and not event.get("auction_reordered_slot")
                and not event.get("model_clue") and not event.get("action")):
            frame = ("video", event["video_frame"]) if type(event.get("video_frame")) is int else ("time", event.get("seconds"))
            if frame[1] is not None:
                full_panels[round_no].setdefault(frame, tuple(visible_panel[slot] for slot in range(1, CLUES_PER_OFFER+1)))
    verified_panels = {}
    for round_no, frames in full_panels.items():
        panel, count = Counter(frames.values()).most_common(1)[0]
        if count >= 2 and count*2 > len(frames):
            verified_panels.update({(round_no, slot):rule for slot,rule in enumerate(panel, 1)})
    timing, opening_times = clue_auction_timing(events, openings, verified_panels)
    bids: dict[tuple[int, int], dict[str, int]] = {}
    for bid in summary.get("visible_clue_bids", []):
        key = bid.get("round"), bid.get("slot")
        step = openings.get(key)
        price = bid.get("amount")
        if (step and bid.get("seat") in ("2P", "3P", "4P") and isinstance(price, int)
                and price >= step and price % step == 0):
            seats = bids.setdefault(key, {})
            seat = bid["seat"]
            seats[seat] = max(seats.get(seat, 0), price)
    lots = []
    for key, price in sorted(openings.items()):
        seat_bids = bids.get(key, {})
        rule = verified_panels.get(key) or auction_rules.get(key)
        lots.append(ClueLot(*key, price, tuple(seat_bids.values()), rule,
                            tuple(seat_bids.get(seat, 0) for seat in ("2P", "3P", "4P")),
                            verified_panels.get(key), timing.get(key), opening_times.get(key)))
    free_picks = {(trial.get("round"), trial.get("slot")) for trial in summary.get("clue_trials", [])}
    public_clues = tuple((read.round_number, rule) for read in public_clue_reads(events)
                        if read.samples and (rule := ClueRule.read(read.samples[0][1])) is not None)
    return (tuple(lots), round(median(paid)) if paid else None, len(free_offers), len(free_picks & free_offers),
            tuple(offer for _, offer in sorted(offers.items())),
            tuple(sorted(public_clues)))


def read_samples(folders: list[Path], *, bid_step: int = STEP, default_opening: int = DEFAULT_OPENING,
                 max_clue_increment: int | None = 1000, room: str = "大众场", final_attempts: int = FINAL_ATTEMPTS) -> list[MatchSample]:
    from mumu_elite_rollout import recorded_events, recorded_rounds

    samples = []
    for parent in folders:
        for path, summary, continuation in recorded_rounds(parent):
            if summary.get("room", room) != room:
                continue
            result = summary.get("settlement") or {}
            value, cost, net = (result.get(k) for k in ("box_value", "winner_cost", "winner_net"))
            if not complete_settlement(result) or value <= 0:
                continue
            ranking = {entry.get("seat"): entry.get("amount")
                       for entry in summary.get("last_visible_final_ranking", [])}
            opponents = tuple(ranking.get(seat) for seat in ("2P", "3P", "4P"))
            if any(not isinstance(bid, int) or bid < 0 for bid in opponents):
                continue
            if result.get("outcome") == "无人问津" and (ranking.get("1P") != 0 or any(opponents)):
                continue
            try:
                events = recorded_events(path, continuation)
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            rounds = max((row.get("round") or 0 for row in events), default=0)
            if not 1 <= rounds <= 4:
                continue
            bids = [row["my_bid_panel"] for row in events if "my_bid_panel" in row]
            openings = [panel["amount"] for panel in bids
                        if panel.get("highest") == 0 and panel.get("attempts_left") == final_attempts
                        and panel.get("amount")
                        and (panel["amount"]-default_opening) % bid_step == 0]
            opening = min(openings, default=default_opening)
            final_offers = market_offer_trace(events, opening, bid_step)
            if final_offers is not None and any(
                max((offer.price for offer in final_offers if offer.seat == seat), default=0) != amount
                for seat, amount in enumerate(opponents, 1)
            ):
                final_offers = None
            rush = next((rush for rush in summary.get("rushes", []) if rush.get("fee")), {})
            fee = rush.get("fee", 0)
            seat = rush.get("seat")
            rush_seat = int(seat[0])-1 if seat in ("1P", "2P", "3P", "4P") else None
            phases = tuple(dict.fromkeys((row["round"], row["phase"]) for row in events
                                         if row.get("round") and row.get("phase") in CLUE_STAGES))
            lots, ordinary_price, free_offers, free_picks, offers, public = observed_market(
                events, summary, max_clue_increment=max_clue_increment)
            wallets = [e["wallet"] for e in events if e.get("phase") in CLUE_STAGES
                       and isinstance(e.get("wallet"), int) and e["wallet"] >= 0]
            wallet = next((balance for balance in wallets[:8] if wallets.count(balance) >= 2), None)
            lobby = summary.get("lobby_bankroll_start") or {}
            entry_fee = lobby.get("shown_entry_fee")
            if type(entry_fee) is not int or entry_fee < 0:
                entry_fee = 0 if room == "大众场" else None
            before_entry = lobby.get("wallet")
            if type(before_entry) is int and before_entry >= 0:
                wallet = before_entry
            elif wallet is not None and entry_fee is not None:
                wallet += entry_fee
            samples.append(MatchSample(f"{parent.name}/{path.parent.name}", value, rounds,
                                       opening, opponents,
                                       cost, net, result.get("my_delta"), fee, phases, lots, ordinary_price, rush_seat,
                                       free_offers, free_picks, ranking.get("1P"), wallet, offers, public, final_offers,
                                       entry_fee))
    return samples


@dataclass(frozen=True)
class Model:
    samples: tuple[MatchSample, ...]
    mean: float
    deviation: float
    loss_rebate: float
    typical_fees: float
    ordinary_price: int = 1_000
    free_pick_rate: float = .25
    catalog_prior: CatalogPrior | None = None
    clue_prior: CluePrior | None = None
    valuation_priors: dict[str, float] | None = None
    recorded_semantic_clues: bool = False
    uniform_box_value: tuple[int, int] | None = None


def with_uniform_box_value(model: Model, bounds: list[int] | tuple[int, int] | None) -> Model:
    if bounds is None:
        return model
    low, high = bounds
    if not 0 < low < high:
        raise ValueError("均匀盒值范围须满足 0 < 最低价 < 最高价")
    return replace(model, uniform_box_value=(low, high))


def with_catalog_prior(model: Model, audit: Path, *, semantic_clues: bool = False,
                       recorded_semantic_clues: bool = False) -> Model:
    catalog = read_catalog(CATALOG_PATH)
    prior = CatalogPrior(read_layouts(audit), {sample.id for sample in model.samples}, catalog)
    return replace(model, catalog_prior=prior, clue_prior=CluePrior(prior, catalog) if semantic_clues else None,
                   recorded_semantic_clues=recorded_semantic_clues)


def rival_fee_residual(sample: MatchSample) -> int | None:
    leader = max(range(1, SEATS), key=lambda seat: sample.rival_bids[seat-1])
    high = sample.rival_bids[leader-1]
    rush_fee = sample.rush_fee if sample.rush_seat == leader else 0
    if sample.winner_cost is not None and sample.recorded_entry_fee is not None and high > (sample.own_final_bid or 0):
        residual = sample.winner_cost - high - rush_fee - sample.recorded_entry_fee
        if residual >= 0:
            return residual
    return None


def fit(samples: list[MatchSample]) -> Model:
    if len(samples) < 3:
        raise ValueError("至少需要三局含完整结算和可见出价的录像")
    values = [s.value for s in samples]
    free_offers = sum(sample.free_offers for sample in samples)
    free_picks = sum(sample.free_picks for sample in samples)
    ratios = [s.my_delta / -s.winner_net for s in samples
              if s.winner_net is not None and s.winner_net < 0 and s.my_delta is not None and 0 < s.my_delta < -s.winner_net]
    extras = [amount for sample in samples if (amount := rival_fee_residual(sample)) is not None]
    ordinary_prices = [s.ordinary_price for s in samples if s.ordinary_price is not None]
    return Model(tuple(samples), fmean(values), stdev(values),
                 round(median(ratios), 4) if ratios else .25,
                 median(extras) if extras else 0, round(median(ordinary_prices)) if ordinary_prices else 1_000,
                 (free_picks + 1) / (free_offers + 4))


@dataclass(frozen=True)
class Policy:
    fraction: float = 0.85
    buffer: int = 20_000
    fixed_cap: int | None = None
    single_bid: bool = False

    def cap(self, expected: float, fees: int, wallet: int | None = None) -> int:
        amount = self.fixed_cap if self.fixed_cap is not None else int(expected * self.fraction - fees - self.buffer)
        if wallet is not None and amount > wallet - fees:
            amount = 0 if self.single_bid else wallet - fees
        return max(0, amount)


@dataclass(frozen=True)
class Scenario:
    value: int
    rounds: int
    opening: int
    expected: tuple[float, ...]
    fees: tuple[int, ...]
    rival_bids: tuple[int, ...]
    order: tuple[int, ...]
    rebate: float
    phase_trace: tuple[tuple[int, str], ...] = ()
    clue_actions: tuple[dict, ...] = ()
    wallets: tuple[int | None, ...] = (None,) * SEATS
    recording_id: str = ""
    box_source: str = "provided"
    semantic_clues: int = 0
    market_offers: tuple[MarketOffer, ...] | None = None
    recorded_rival_cost: tuple[int, int, int] | None = None
    counteroffer_roll: float | None = None
    own_blitz: bool = False
    no_sale_penalty: int = UNSOLD_PENALTY
    entry_fee: int = SIMULATED_ENTRY_FEE

    def available_wallet(self, seat: int) -> int | None:
        return wallet_after_entry(self.wallets[seat], self.entry_fee)


def wallet_after_entry(wallet: int | None, entry_fee: int) -> int | None:
    return max(0, wallet-entry_fee) if wallet is not None else None


def clue_auction(lots: tuple[ClueLot, ...], rng: Random, *,
                 own_bid: tuple[int, int] | None = None) -> list[tuple[int, int, int]]:
    caps = {}
    for lot in lots:
        opponents = [*lot.observed_bids, *([0] * (SEATS-1-len(lot.observed_bids)))]
        rng.shuffle(opponents)
        own_cap = own_bid[1] if own_bid is not None and lot.slot == own_bid[0] else 0
        caps[lot.slot] = (own_cap, *opponents)
    leads: dict[int, tuple[int, int]] = {}
    order = rng.sample(range(SEATS), SEATS)
    while True:
        changed = False
        for seat in order:
            if any(leader == seat for leader, _ in leads.values()):
                continue
            offers = []
            for lot in lots:
                _, current = leads.get(lot.slot, (None, 0))
                price = current + lot.opening
                headroom = caps[lot.slot][seat] - price
                if headroom >= 0:
                    offers.append((headroom, -price, lot.slot))
            if offers:
                _, neg_price, slot = max(offers)
                leads[slot] = seat, -neg_price
                changed = True
        if not changed:
            return [(slot, leader, cost) for slot, (leader, cost) in sorted(leads.items())]


def draw(model: Model, rng: Random, *, log: bool = False,
         clue_picker: Callable[[ClueObservation], int | None] | None = None,
         equal_clue_strength: bool = False, observed_box_value: bool = False,
         market_policy: MarketPolicy | None = None, entry_fee: int = SIMULATED_ENTRY_FEE) -> Scenario:
    profile = rng.choice(model.samples)
    own_wallet = wallet_after_entry(profile.own_opening_wallet, entry_fee)
    recorded_rival_cost = None
    if (observed_box_value and profile.winner_cost is not None and profile.recorded_entry_fee is not None
            and type(profile.own_final_bid) is int):
        rival_price = max(profile.rival_bids, default=0)
        bill_before_entry = profile.winner_cost-profile.recorded_entry_fee
        if (bill_before_entry >= rival_price > profile.own_final_bid
                and profile.rival_bids.count(rival_price) == 1):
            recorded_rival_cost = (profile.rival_bids.index(rival_price)+1, rival_price, bill_before_entry)
    if model.uniform_box_value is None:
        generated_value = profile.value
        generated_source = "empirical_value"
    else:
        generated_value = rng.randint(*model.uniform_box_value)
        generated_source = "uniform"
    board_seed = rng.getrandbits(64) if model.catalog_prior else 0
    items = None
    recorded_layout = False
    if model.catalog_prior:
        if not observed_box_value:
            if model.uniform_box_value is None:
                items = model.catalog_prior.sample(profile.id, Random(board_seed))
            else:
                items = model.catalog_prior.sample_in_range(profile.id, Random(board_seed), model.uniform_box_value)
        elif model.clue_prior and model.recorded_semantic_clues:
            layout = model.catalog_prior.layouts.get(profile.id)
            if layout is not None and layout.value == profile.value:
                items = model.catalog_prior.sample_at_settlement(profile.id, Random(board_seed))
                recorded_layout = items is not None
    if observed_box_value:
        value, box_source = profile.value, "recorded_layout" if recorded_layout else "recorded_value"
    elif items:
        value = sum(item.price for item in items)
        box_source = "catalog_uniform" if model.uniform_box_value is not None else "catalog_layout"
    else:
        value, box_source = generated_value, generated_source
    noise = model.deviation or 1
    valuation_base = model.valuation_priors.get(profile.id, model.mean) if model.valuation_priors else model.mean
    weighted = [valuation_base] * SEATS
    precision = [1.0] * SEATS
    fees = [0] * SEATS
    free = FREE_CLUE_LIMIT
    actions = []
    has_semantic_items = model.clue_prior is not None and items is not None
    semantic = model.clue_prior if has_semantic_items and not equal_clue_strength else None
    private_rng = Random(rng.getrandbits(64)) if clue_picker or semantic or market_policy is not None else None
    books = tuple(ClueBook() for _ in range(SEATS)) if semantic else ()
    slots = model.catalog_prior.layouts[profile.id].slots if semantic else ()
    semantic_rng = Random(board_seed ^ 0x5A41FA20) if semantic else None
    clue_noise = Random(board_seed ^ 0xE4C2B187) if has_semantic_items else rng
    semantic_count = 0
    market_seed = rng.getrandbits(64) if market_policy is not None else 0
    own_blitz = False
    recorded_blitz = next((i for i, (_, phase) in enumerate(profile.phase_trace) if phase == "抢拍阶段"), None)
    played_phases = []

    def reveal(seats, uncertainty: float, signal: float | None = None) -> None:
        if signal is None:
            signal = value + clue_noise.gauss(0, noise * uncertainty)
        information = 1 / uncertainty**2
        for seat in seats:
            weighted[seat] += information * signal
            precision[seat] += information

    def teach(seats, rule: ClueRule | None, seed: int, *, round_no: int, phase: str) -> bool:
        nonlocal semantic_count
        if semantic is None or rule is None:
            return False
        disclosure = answer(rule, slots, items, semantic.categories, Random(seed))
        for seat in seats:
            books[seat].learn(disclosure)
        semantic_count += 1
        if log:
            actions.append({"round": round_no, "phase": phase, "visible_to": [seat+1 for seat in seats],
                            "source": "simulated_clue", "answer": asdict(disclosure)})
        return True

    def belief(seat: int) -> tuple[float, float]:
        base = weighted[seat] / precision[seat]
        if semantic:
            center, extra = books[seat].estimate(base, semantic)
            return center, precision[seat] + extra
        return base, precision[seat]

    for phase_index, (round_no, phase) in enumerate(profile.phase_trace):
        if own_blitz:
            break
        played_phases.append((round_no, phase))
        if market_policy is not None:
            estimate, certainty = belief(0)
            balance = own_wallet - fees[0] if own_wallet is not None else None
            view = MarketView(round_no, phase, estimate, certainty, fees[0], free, balance)
            if market_policy.blitz and phase != "抢拍阶段" and 2 <= round_no <= 4:
                fee = (5-round_no)*10_000
                affordable = balance is None or balance >= fee
                simultaneous = recorded_blitz == phase_index + 1
                wins_race = (not simultaneous or Random(market_seed ^ phase_index).random()
                             < market_policy.same_phase_blitz_chance)
                if affordable and market_policy.blitz(view, fee) and wins_race:
                    own_blitz = True
                    fees[0] += fee
                    break
        if phase == "线索购买":
            if private_rng:
                offered = tuple(card for card in profile.clue_offers if card.round == round_no)
                for seat in range(SEATS):
                    deck = {card.slot: (
                        2.8 if equal_clue_strength else CLUE_SIGNAL_NOISE[card.tier],
                        private_rng.gauss(0, noise),
                        semantic_rng.getrandbits(64) if semantic_rng else 0,
                    ) for card in offered}
                    # Every candidate has a fixed private signal whether bought or skipped.
                    fallback = [(private_rng.random(), private_rng.random()) for _ in offered]
                    remaining = list(offered)
                    price = model.ordinary_price if seat else 0
                    while remaining:
                        paid_offer = seat == 0 and free == 0
                        if paid_offer and (market_policy is None or market_policy.purchase is None):
                            break
                        if paid_offer:
                            price = model.ordinary_price
                        estimate, certainty = belief(seat)
                        wallet = own_wallet if seat == 0 else None
                        view = ClueObservation(seat, round_no, free if not seat else 0,
                            estimate, certainty, price, wallet is None or wallet-fees[seat] >= price, tuple(remaining))
                        if not view.affordable:
                            break
                        pick = market_policy.purchase(view) if paid_offer else clue_picker(view) if clue_picker else None
                        if pick is None:
                            opt_in, slot_fraction = fallback[len(offered)-len(remaining)]
                            selected = remaining[min(len(remaining)-1, int(slot_fraction*len(remaining)))]
                            pick = selected.slot if opt_in < (.20 if seat else model.free_pick_rate) else 0
                        if pick == 0:
                            break
                        if pick not in view.legal():
                            raise ValueError(f"线索策略选择了不可用槽位 {pick}")
                        uncertainty, noise_draw, clue_seed = deck[pick]
                        rule = next(card.rule for card in remaining if card.slot == pick)
                        if not teach((seat,), rule, clue_seed, round_no=round_no, phase=phase):
                            reveal((seat,), uncertainty, value + uncertainty*noise_draw)
                        fees[seat] += price
                        free -= seat == 0 and price == 0
                        if log:
                            actions.append({"round": round_no, "phase": phase, "seat": seat+1,
                                            "slot": pick, "cost": price, "free_remaining": free if not seat else None})
                        if seat or paid_offer:
                            break
                        remaining = [card for card in remaining if card.slot != pick]
                continue
            picks = min(free, sum(rng.random() < model.free_pick_rate for _ in range(CLUES_PER_OFFER)))
            free -= picks
            for _ in range(picks):
                reveal((0,), 2.5)
                if log:
                    actions.append({"round": round_no, "phase": phase, "seat": 1, "cost": 0})
            for seat in range(SEATS):
                if seat == 0 or rng.random() >= .20:
                    continue
                price = model.ordinary_price
                fees[seat] += price
                reveal((seat,), 2.5)
                if log:
                    actions.append({"round": round_no, "phase": phase, "seat": seat+1, "cost": price})
        elif phase == "公共线索":
            available = [rule for round_seen, rule in profile.public_clues if round_seen == round_no]
            if semantic and available:
                for rule in available:
                    teach(range(SEATS), rule, semantic_rng.getrandbits(64), round_no=round_no, phase=phase)
            else:
                reveal(range(SEATS), 3.0)
            if log:
                actions.append({"round": round_no, "phase": phase, "seats": [1, 2, 3, 4], "cost": 0})
        elif phase == "线索拍卖":
            lots = tuple(lot for lot in profile.clue_lots if lot.round == round_no
                         and (market_policy is not None or lot.observed_bids))
            rules = {lot.slot: lot.rule for lot in lots}
            own_bid = None
            if market_policy and market_policy.auction:
                public_lots = tuple(replace(lot, observed_bids=(), rival_bids_by_seat=None) for lot in lots)
                own_bid = market_policy.auction(view, public_lots)
                if own_bid and view.balance is not None:
                    own_bid = own_bid[0], min(own_bid[1], view.balance)
            auction_seed = market_seed ^ (round_no << 8)
            auction_rng = Random(auction_seed) if market_policy is not None else rng
            awards = clue_auction(lots, auction_rng, own_bid=own_bid)
            if own_bid and recorded_rival_cost is not None:
                rival, price, bill = recorded_rival_cost
                unchallenged = clue_auction(lots, Random(auction_seed))
                change = (sum(cost for _, winner, cost in awards if winner == rival)
                          - sum(cost for _, winner, cost in unchallenged if winner == rival))
                recorded_rival_cost = rival, price, max(price, bill+change)
            for slot, winner, price in awards:
                fees[winner] += price
                clue_seed = (market_seed ^ (round_no << 20) ^ slot if market_policy is not None
                             else semantic_rng.getrandbits(64) if semantic_rng else 0)
                if not teach((winner,), rules[slot], clue_seed,
                             round_no=round_no, phase=phase):
                    reveal((winner,), 2.0)
                if log:
                    actions.append({"round": round_no, "phase": phase, "slot": slot,
                                    "seat": winner+1, "cost": price})
        elif phase == "抢拍阶段" and profile.rush_fee:
            seat = profile.rush_seat if profile.rush_seat in range(1, SEATS) else rng.randrange(1, SEATS)
            fees[seat] += profile.rush_fee
            reveal((seat,), 1.6)
            if log:
                actions.append({"round": round_no, "phase": phase, "seat": seat+1, "cost": profile.rush_fee})
            break
    offers = profile.market_offers
    if own_blitz:
        blitz_round = played_phases[-1][0]
        if market_policy.blitz_signal_noise is not None:
            signal_noise = market_policy.blitz_signal_noise
            signal = value + Random(market_seed).gauss(0, noise*signal_noise)
            reveal((0,), signal_noise, signal)
        if log:
            actions.append({"round": blitz_round, "phase": "抢拍阶段", "seat": 1, "cost": fee})
        recorded_rival_cost = None
    estimates = tuple(belief(i)[0] for i in range(SEATS))
    rounds = played_phases[-1][0] if own_blitz else profile.rounds
    return Scenario(value, rounds, profile.opening, estimates, tuple(fees), profile.rival_bids,
                    tuple(rng.sample(range(SEATS), SEATS)), model.loss_rebate,
                    tuple(played_phases) if own_blitz else profile.phase_trace,
                    tuple(actions), (profile.own_opening_wallet, None, None, None),
                    profile.id, box_source, semantic_count, offers, recorded_rival_cost, own_blitz=own_blitz, entry_fee=entry_fee)


def ascending_bid(opening: int, step: int, caps: tuple[int, ...], order: tuple[int, ...],
                  max_attempts: int | None, *, log: bool, single_bid_seats: tuple[int, ...] = ()):
    leader, price = None, 0
    actions = []
    attempts = [0] * SEATS
    active = set(order)
    while active:
        progressed = False
        for seat in order:
            if seat not in active or seat == leader:
                continue
            offer = price + step if price else opening
            if offer > caps[seat]:
                active.remove(seat)
                continue
            if seat in single_bid_seats:
                offer = caps[seat]
            attempts[seat] += 1
            if seat in single_bid_seats or attempts[seat] == max_attempts:
                active.remove(seat)
            leader, price = seat, offer
            progressed = True
            if log:
                actions.append({"seat": seat+1, "bid": price, "attempt": attempts[seat]})
        if not progressed:
            break
    return leader, price, actions


def settlement_profit(scenario: Scenario, leader: int | None, price: int) -> list[int]:
    if leader is None:
        return [-fee - scenario.no_sale_penalty - scenario.entry_fee for fee in scenario.fees]
    rewards = [-fee-scenario.entry_fee for fee in scenario.fees]
    rewards[leader] += scenario.value - price
    # The recorded bill is only valid for the same rival winning at the same price.
    if (bill := scenario.recorded_rival_cost) and (leader, price) == bill[:2]:
        rewards[leader] = scenario.value - bill[2] - scenario.entry_fee
    rebate = int(max(0, -rewards[leader]) * scenario.rebate)
    for i in range(SEATS):
        if i != leader:
            rewards[i] += rebate
    return rewards


def play(scenario: Scenario, policies: tuple[Policy, ...], *, log: bool = False) -> dict:
    if len(policies) != SEATS:
        raise ValueError("单局须有四个机器人")
    caps = tuple(policy.cap(scenario.expected[i], scenario.fees[i], scenario.available_wallet(i))
                 for i, policy in enumerate(policies))
    leader, price, actions = ascending_bid(
        scenario.opening, STEP, caps, scenario.order, FINAL_ATTEMPTS, log=log,
        single_bid_seats=tuple(i for i, policy in enumerate(policies) if policy.single_bid),
    )
    return {"winner": leader+1 if leader is not None else None, "price": price,
            "profit": settlement_profit(scenario, leader, price), "actions": actions, "caps": caps}


FOLD = Policy(fixed_cap=0)
V2 = Policy(fixed_cap=120_000, single_bid=True)
BASELINES = (FOLD, V2, Policy(.72, 20_000), Policy(.88, 10_000), Policy(1.04, 0))
GRID = tuple(Policy(scale/100, reserve) for scale in range(62, 111, 8)
             for reserve in range(0, 40_001, 10_000))


def exercises(model: Model, count: int, rng: Random, population: list[Policy]):
    for _ in range(count):
        world = draw(model, rng)
        rivals = tuple(Policy(fixed_cap=cap) if rng.random() < .65 else rng.choice(population)
                       for cap in world.rival_bids)
        yield world, rivals


def evaluate(policy: Policy, worlds: list) -> dict:
    net, wins = [], 0
    for scenario, rivals in worlds:
        result = play(scenario, (policy, *rivals))
        net.append(result["profit"][0])
        wins += result["winner"] == 1
    return {"mean_net": round(fmean(net), 2), "std_net": round(pstdev(net), 2),
            "win_rate": round(wins/len(net), 5), "loss_rate": round(sum(x < 0 for x in net)/len(net),5),
            "worst_net": min(net)}


def train(model: Model, held_out: list[MatchSample], seed: int, iterations: int, count: int) -> dict:
    rng = Random(seed)
    population = list(BASELINES)
    history = []
    best = V2
    for generation in range(iterations):
        worlds = list(exercises(model, count, rng, population))
        scores = [(evaluate(policy, worlds), policy) for policy in (*BASELINES, *GRID)]
        metrics, best = max(scores, key=lambda entry: entry[0]["mean_net"] - .20 * entry[0]["std_net"])
        history.append({"generation": generation+1, "policy": asdict(best), "training": metrics})
        # Keep the previous opponents while adding the latest best response.
        population.append(best)
    test = replace(model, samples=tuple(held_out))
    test_worlds = list(exercises(test, count * 2, Random(seed + 1_000_003), list(BASELINES)))
    return {"policy": asdict(best), "training_history": history, "validation": evaluate(best, test_worlds),
            "validation_v2": evaluate(V2, test_worlds), "validation_no_bid": evaluate(FOLD, test_worlds)}


def main() -> int:
    parser = argparse.ArgumentParser(description="用 CPU 模拟四机器人竞价和训练出价策略")
    parser.add_argument("--data", type=Path, action="append")
    parser.add_argument("--seed", type=int, default=565)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--games", type=int, default=1500)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--layout-audit", type=Path, help="可选。用已核对的结算盘面和图鉴生成盒值")
    parser.add_argument("--uniform-box-value", nargs=2, type=int, metavar=("MIN", "MAX"),
                        help="在指定区间内均匀抽取盘面可实现的盒值")
    parser.add_argument("--semantic-clues", action="store_true", help="按线索实际属性和数字做模拟，需指定 --layout-audit")
    parser.add_argument("--single", action="store_true", help="输出四个机器人一局的阶段、出价和结算")
    parser.add_argument("--recorded-box-value", action="store_true", help="单局用录像总价和匹配的藏品生成线索")
    args = parser.parse_args()
    if args.games < 1 or args.iterations < 1:
        parser.error("模拟对局数和迭代数须大于零")
    if args.semantic_clues and not args.layout_audit:
        parser.error("--semantic-clues 需要 --layout-audit")
    if args.recorded_box_value and not (args.single and args.semantic_clues):
        parser.error("--recorded-box-value 需要 --single 和 --semantic-clues")
    if args.uniform_box_value and not 0 < args.uniform_box_value[0] < args.uniform_box_value[1]:
        parser.error("均匀盒值范围须满足 0 < 最低价 < 最高价")
    samples = read_samples(args.data or [ROOT/"outputs"/"对局统计", ROOT/"outputs"/"大众场-50场-2026-12-03"])
    if args.single:
        model = with_uniform_box_value(fit(samples), args.uniform_box_value)
        if args.layout_audit:
            model = with_catalog_prior(model, args.layout_audit, semantic_clues=args.semantic_clues,
                                       recorded_semantic_clues=args.recorded_box_value)
        scenario = draw(model, Random(args.seed), log=True, observed_box_value=args.recorded_box_value)
        policies = (V2, Policy(.75, 10_000), Policy(.9, 0), Policy(1.06, 0))
        report = {"samples": len(samples), "scenario": asdict(scenario), "result": play(scenario, policies, log=True)}
        save_report(report, args.output)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if len(samples) < 4:
        parser.error("至少需要四局能读取结算和最终排名的对局")
    split = samples.copy()
    Random(args.seed).shuffle(split)
    size = max(1, len(split)//4)
    held_out, training = split[:size], split[size:]
    model = with_uniform_box_value(fit(training), args.uniform_box_value)
    if args.layout_audit:
        model = with_catalog_prior(model, args.layout_audit, semantic_clues=args.semantic_clues)
    policy_report = train(model, held_out, args.seed, args.iterations, args.games)
    scenario = draw(model, Random(args.seed), log=True)
    policies = (Policy(**policy_report["policy"]), V2, Policy(.92, 0), Policy(1.15, 0))
    report = {"samples": len(samples), "training_ids": [s.id for s in training],
              "validation_ids": [s.id for s in held_out], "seed": args.seed,
              "price_prior": ({"family": "uniform", "bounds": model.uniform_box_value} if model.uniform_box_value
                              else {"family": "empirical", "samples": len(model.samples), "mean": model.mean,
                                    "min": min(s.value for s in model.samples), "max": max(s.value for s in model.samples)}),
              "observed_rounds": [s.rounds for s in samples],
              "rush_observed": sum(bool(s.rush_fee) for s in samples),
              "samples_with_own_bid": sum((s.own_final_bid or 0) > 0 for s in samples),
              "observed_opening_wallets": [s.own_opening_wallet for s in samples if s.own_opening_wallet is not None],
              "loss_rebate": model.loss_rebate, "unknown_rival_fee_residual": model.typical_fees,
              "clue_market": {"ordinary_price": model.ordinary_price,
                              "observed_lots": sum(len(s.clue_lots) for s in samples),
                              "lots_with_visible_bids": sum(bool(lot.observed_bids)
                                                           for s in samples for lot in s.clue_lots),
                              "observed_free_offers": sum(s.free_offers for s in training),
                              "confirmed_free_picks": sum(s.free_picks for s in training),
                              "perlois_pick_rate_per_offer": model.free_pick_rate},
              "simulation_assumptions": {"opponent_paid_clue_probability_per_phase": .20,
                          "observer_joins_paid_clue_auctions": False,
                          "signal_noise_multipliers": {"private": 2.5, "public": 3.0, "auction": 2.0, "rush": 1.6},
                          "regular_final_bid_increments": STEP, "final_bids_per_player": FINAL_ATTEMPTS,
                          "no_sale_penalty_per_seat": UNSOLD_PENALTY,
                          "entry_fee_per_seat": SIMULATED_ENTRY_FEE},
              "example": {"scenario": asdict(scenario), "result": play(scenario, policies, log=True)},
              **policy_report}
    if model.catalog_prior:
        report["catalog_prior"] = {"training_layouts": list(model.catalog_prior.training_ids),
                                   "price_scale": round(model.catalog_prior.scale),
                                   "semantic_clues": bool(model.clue_prior)}
    save_report(report, args.output)
    print(json.dumps({k: report[k] for k in ("samples", "price_prior", "validation", "validation_v2", "validation_no_bid")},
                     ensure_ascii=False, indent=2))
    return 0


def save_report(report: dict, path: Path | None) -> None:
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
