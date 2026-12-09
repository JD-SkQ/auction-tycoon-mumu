"""Offline four-seat model for the auction mechanics."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from copy import copy
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from itertools import permutations
import json
from math import ceil
from os import cpu_count
from pathlib import Path
from random import Random
from statistics import fmean
from typing import Callable, Sequence

from mumu_auction_opponent_styles import apply_clue_competition, recorded_clue_competition
from mumu_auction_sim import (
    FINAL_ATTEMPTS, SEATS, SIMULATED_ENTRY_FEE, STEP, UNSOLD_PENALTY, Aggression, Scenario, fit, read_samples,
    settlement_profit,
)
from mumu_box_value import CATALOG_PATH, GRADES, PER_CELL_VALUE, CatalogItem, match_order, read_catalog
from mumu_catalog_box import CatalogPrior, Slot, empirical_value_ranges, layouts_from_audit, read_layouts
from mumu_clue_sim import METRICS, REVEALS, ClueAnswer, ClueBook, CluePrior, ClueRule, SeenItem, answer
from mumu_value_prior import BOX_BOUNDS, simulated_totals


PHASES = ("线索购买", "公共线索", "线索拍卖", "最终竞拍")
ACTIONS = ("等待", "购买1", "购买2", "购买3", "线索竞价1", "线索竞价2", "线索竞价3",
           "提前竞拍", "最低报价", "最低价加2万", "最低价加10万")
PASS, RUSH, FINAL = 0, 7, 8
FINAL_OFFSETS = (0, STEP, 100_000)
MIN_RECORDED_AUCTION_PANELS = 4
SINGLE_GAME_BONUS_FLOOR = 1_000_000


def single_game_score(profit: int, enabled: bool) -> int:
    return 2 * profit if enabled and profit >= SINGLE_GAME_BONUS_FLOOR else profit


def rush_pattern(profile):
    phases = profile.phase_trace
    if not phases or phases[0][0] != 1:
        return False
    if profile.rush_fee:
        for index, (round_, phase) in enumerate(phases):
            if phase == "抢拍阶段" and index and 2 <= round_ <= 4:
                before_round, before_phase = phases[index-1]
                if before_round == round_ and before_phase in PHASES[:3]:
                    return round_, PHASES.index(before_phase)
        return False
    return None if phases[-1] == (4, "线索拍卖") else False


@dataclass(frozen=True)
class RoomRules:
    bid_step: int = STEP
    jump: int = FINAL_OFFSETS[-1]
    attempts: int = FINAL_ATTEMPTS
    rush_fees: tuple[int | None, ...] = (None, 30_000, 20_000, 10_000)
    purchase_limit: int = 3
    unsold_penalty: int = UNSOLD_PENALTY


@dataclass(frozen=True)
class Card:
    rule: ClueRule
    price: int
    stars: int | None = None


@dataclass
class PurchaseWindow:
    cards: tuple[tuple[Card, ClueAnswer], ...]
    prices: dict[int, int]
    paid_left: int
    seconds_left: int | None = None


@dataclass(frozen=True)
class PurchaseTiming:
    first: int
    last: int
    receipt: int


def clue_rule_identity(rule: ClueRule) -> ClueRule:
    if len(rule.categories) > 1:
        return replace(rule, categories=tuple(sorted(rule.categories)))
    return rule


def deterministic_clue(rule: ClueRule) -> ClueRule | None:
    """Return a comparable identity when the rule reveals a fixed result."""
    if rule.count is not None or rule.random_categories is not None:
        return None
    return clue_rule_identity(rule)


@dataclass(frozen=True)
class Event:
    round: int
    phase: int
    seat: int
    action: int
    price: int
    final_seconds: float | None = None


def has_large_bid_jump(events: Sequence[Event], opening: int, step: int, large_raise: int) -> bool:
    minimum = opening
    for event in events:
        if event.action >= FINAL:
            if event.price >= minimum + large_raise:
                return True
            minimum = event.price + step
    return False


def submitted_actions(events: Sequence[Event]) -> tuple[Event, ...]:
    return tuple(event for event in events if event.action != PASS)


@dataclass(frozen=True)
class View:
    seat: int
    phase: int
    round: int
    turns_left: int
    estimate: float
    evidence: float
    cash: int
    spent: int
    attempts_left: int
    leader: int | None
    board: tuple[SeenItem, ...]
    public_clues: tuple[ClueAnswer, ...]
    private_clues: tuple[ClueAnswer, ...]
    public_actions: tuple[Event, ...]
    own_actions: tuple[Event, ...]
    cards: tuple[Card, ...]
    legal_prices: dict[int, int]
    free_left: int = 0
    opening_price: int = 80_000
    role: str = "通用角色"
    aggression: int = 50
    timer_seconds: float | None = None
    seconds_since_offer: float | None = None
    prioritize_free_clues: bool = False
    clue_seconds_elapsed: float | None = None
    revealed_price_floor: int = 0


def without_paid_outlines(view: View, *, auction: bool = False) -> View:
    phase, first_action = (2, 4) if auction else (0, 1)
    if view.phase != phase:
        return view
    skipped = {slot for slot, card in enumerate(view.cards[:3], first_action)
               if card.rule.reveals == ("轮廓",) and view.legal_prices.get(slot, 0) > 0}
    if not skipped:
        return view
    return replace(view, legal_prices={action: price for action, price in view.legal_prices.items()
                                       if action not in skipped})


def prefer_free_clue(view: View, choice: int) -> int:
    if not view.prioritize_free_clues:
        return choice
    free = [slot for slot, price in view.legal_prices.items() if 1 <= slot <= 3 and price == 0]
    return min(free) if free and choice not in free else choice


def rerank_free_clue(view: View, choice: int, pick: Callable[[View], int]) -> int:
    if view.phase != 0 or not 1 <= choice <= 3 or view.legal_prices.get(choice) != 0:
        return choice
    free = {slot: 0 for slot, price in view.legal_prices.items() if 1 <= slot <= 3 and price == 0}
    if len(free) < 2:
        return choice
    alternative = pick(replace(view, legal_prices={PASS: 0, **free}))
    return alternative if alternative in free else choice


def purchase_card_identity(view: View, slot: int) -> tuple:
    card = view.cards[slot-1]
    history = tuple(index for index, event in enumerate(view.own_actions)
                    if (event.phase, event.round, event.action) == (0, view.round, slot))
    return (json.dumps(asdict(clue_rule_identity(card.rule)), ensure_ascii=False, sort_keys=True),
            card.price, card.stars or 0, view.legal_prices.get(slot, -1), history)


def normalized_purchase(view: View, policy, original: int, *, mode: str,
                        keep_purchase_decision: bool = False, scores_out: dict | None = None) -> int:
    """Translate each menu to content order, then map its decision back to the physical button."""
    if view.phase != 0 or len(view.cards) != 3 or not any(slot in view.legal_prices for slot in (1, 2, 3)):
        return original
    if keep_purchase_decision and not 1 <= original <= 3:
        return original

    canonical = tuple(sorted((1, 2, 3), key=lambda slot: purchase_card_identity(view, slot)))
    totals = defaultdict(list)
    purchases = 0
    for order in (canonical,) if mode == "canonical" else permutations(canonical):
        inverse = {slot: new for new, slot in enumerate(order, 1)}
        history = tuple(replace(event, action=inverse[event.action])
                        if event.phase == 0 and event.round == view.round and event.action in inverse else event
                        for event in view.own_actions)
        legal = {inverse.get(action, action): price for action, price in view.legal_prices.items()}
        reordered = replace(view, cards=tuple(view.cards[slot-1] for slot in order),
                            own_actions=history, legal_prices=dict(sorted(legal.items())))
        scores = {}
        choice = policy(reordered, scores_out=scores)
        purchases += choice in (1, 2, 3)
        if not scores:
            scores = {choice: 0.}
        for slot, score in scores.items():
            source = order[slot-1] if 1 <= slot <= 3 else slot
            totals[source].append(score)

    # Ties choose a content identity, including when the model gives two cards identical scores.
    ranked = (PASS, *canonical, *(action for action in sorted(totals) if action > 3))
    if keep_purchase_decision:
        ranked = tuple(action for action in canonical if view.legal_prices.get(action) == view.legal_prices[original])
    elif mode == "vote" and purchases != 3:
        ranked = canonical if purchases > 3 else (PASS,)
    if view.prioritize_free_clues and (free := tuple(slot for slot in canonical if view.legal_prices.get(slot) == 0)):
        ranked = free
    averages = {action: fmean(values) for action, values in totals.items()}
    if scores_out is not None:
        scores_out.update({action: round(score, 6) for action, score in averages.items()})
    return max((action for action in ranked if action in averages), key=averages.__getitem__, default=original)


@dataclass
class Player:
    cash: int
    book: ClueBook = field(default_factory=ClueBook)
    private: list[ClueAnswer] = field(default_factory=list)
    own: list[Event] = field(default_factory=list)
    spent: int = 0
    attempts: int = 0
    free_left: int = 0
    purchased_clues: list[ClueAnswer] = field(default_factory=list)
    acquired_rules: set[ClueRule] = field(default_factory=set)
    selected_categories: list[str] = field(default_factory=list)

    def learn(self, clue: ClueAnswer, *, public: bool = False) -> None:
        self.book.learn(clue)
        if not public:
            self.private.append(clue)

    def acquire(self, card: Card, clue: ClueAnswer) -> None:
        self.learn(clue)
        self.purchased_clues.append(clue)
        if identity := deterministic_clue(card.rule):
            self.acquired_rules.add(identity)


@dataclass(frozen=True)
class Board:
    slots: tuple[Slot, ...]
    items: tuple[CatalogItem, ...]

    @property
    def total(self) -> int:
        return sum(item.price for item in self.items)


def observed_auction_panels(sample):
    by_round = defaultdict(dict)
    for lot in sample.clue_lots:
        if lot.panel_rule:
            by_round[lot.round][lot.slot] = Card(lot.panel_rule, lot.opening)
    return {round_:tuple(cards[slot] for slot in (1, 2, 3))
            for round_, cards in by_round.items() if set(cards) == {1, 2, 3}}


class Decks:
    def __init__(self, samples, private_stars=None, private_roles=None):
        stars = private_stars or {}
        roles = private_roles or {}
        draws = {"private":defaultdict(list), "public":defaultdict(list), "auction":defaultdict(list)}
        restricted = defaultdict(list)
        auction_panels = defaultdict(list)
        for sample in samples:
            for clue in sample.clue_offers:
                if clue.rule:
                    deck = restricted if roles.get(sample.id) == "挽昼" else draws["private"]
                    deck[clue.round].append(Card(clue.rule, sample.ordinary_price or 1000,
                                               stars.get((sample.id,clue.round,clue.slot))))
            for round_, rule in sample.public_clues:
                draws["public"][round_].append(rule)
            for clue in sample.clue_lots:
                if clue.rule:
                    draws["auction"][clue.round].append(Card(clue.rule,clue.opening))
            for round_, cards in observed_auction_panels(sample).items():
                auction_panels[round_].append(cards)
        self.role_separated = sum(len(cards) for cards in draws["private"].values()) >= 3 and bool(restricted)
        if not self.role_separated:
            for round_, cards in restricted.items():
                draws["private"][round_].extend(cards)
        high = {round_:tuple(card for card in cards if card.stars is not None and card.stars >= 4)
                for round_,cards in restricted.items()}
        if sum(map(len,high.values())) < 3:
            high = {round_:tuple(card for card in cards if card.stars is not None and card.stars >= 4)
                    for round_,cards in draws["private"].items()}
        self.by_round = {phase:{round_:tuple(values) for round_,values in rounds.items()}
                         for phase, rounds in draws.items()}
        self.by_round["private_high"] = high
        self.private = tuple(card for values in self.by_round["private"].values() for card in values)
        self.private_high = tuple(card for values in high.values() for card in values)
        self.public = tuple(rule for values in self.by_round["public"].values() for rule in values)
        self.auction = tuple(card for values in self.by_round["auction"].values() for card in values)
        self.recorded_auction_panels = {round_:tuple(panels) for round_,panels in auction_panels.items()}
        self.repeated_auction_panels = {}
        self.auction_cards_by_rule = {}
        for round_, panels in self.recorded_auction_panels.items():
            groups = defaultdict(list)
            repeated = []
            for panel in panels:
                identities = tuple(clue_rule_identity(card.rule) for card in panel)
                if len(set(identities)) < len(panel):
                    repeated.append(panel)
                for key, card in zip(identities, panel, strict=True):
                    groups[key].append(card)
            self.auction_cards_by_rule[round_] = tuple(tuple(cards) for cards in groups.values())
            self.repeated_auction_panels[round_] = tuple(repeated)
        if not (self.private and self.public and self.auction):
            raise ValueError("训练录像缺少可解析的个人、公共或竞价线索")

    def pool(self, phase, round_):
        cards = self.by_round[phase].get(round_, ())
        required = 4 if phase == "public" else 9
        return cards if len(cards) >= required else getattr(self, phase)

    def sample_auction_panel(self, round_: int, rng: Random, *, recombine: bool = False) -> tuple[Card, ...] | None:
        panels = self.recorded_auction_panels.get(round_, ())
        if len(panels) < MIN_RECORDED_AUCTION_PANELS:
            return None
        groups = self.auction_cards_by_rule[round_]
        if not recombine or len(groups) < 3:
            return rng.choice(panels)
        repeated = self.repeated_auction_panels[round_]
        if repeated and rng.randrange(len(panels)) < len(repeated):
            return rng.choice(repeated)
        available = list(groups)
        panel = []
        for _ in range(3):
            index = rng.choices(range(len(available)), weights=[len(group) for group in available])[0]
            panel.append(rng.choice(available.pop(index)))
        return tuple(panel)

    def with_reference_rules(self, report: Path):
        frequencies = json.loads(report.read_text(encoding="utf-8"))["场次规则"]["线索出现频率"]
        decks = copy(self)
        decks.by_round = {phase: dict(rounds) for phase, rounds in self.by_round.items()}
        for phase, label in (("private", "个人选购"), ("public", "公共线索"), ("auction", "线索竞价")):
            mixed = {}
            for round_ in range(1, 5):
                observed = self.by_round[phase].get(round_) or getattr(self, phase)
                rules = []
                for entry in frequencies.get(label, {}).get(str(round_), {}).get("线索", ()):
                    fields = entry["规则"]
                    rule = ClueRule(**{**fields, "categories": tuple(fields["categories"]),
                                       "reveals": tuple(fields["reveals"]),
                                       "scope": tuple(fields["scope"]) if fields["scope"] else None})
                    rules.append(rule if phase == "public" else replace(observed[len(rules) % len(observed)], rule=rule))
                weight = max(1, round(2 * len(rules) / len(observed)))
                mixed[round_] = observed * weight + tuple(rules)
            decks.by_round[phase] = mixed
            setattr(decks, phase, tuple(card for cards in mixed.values() for card in cards))
        return decks

    def frequency(self):
        report = {}
        for phase, label in (("private","个人选购"),("public","公共线索"),("auction","线索竞价"),("private_high","高星个人选购")):
            for round_, cards in sorted(self.by_round[phase].items()):
                if not cards:
                    continue
                counts = Counter(card.rule if isinstance(card, Card) else card for card in cards)
                report.setdefault(label,{})[round_] = {"已解析出现次数":len(cards),"独立规则数":len(counts),
                    "抽取来源":"同阶段同回合" if self.pool(phase,round_) is cards else "同阶段合并",
                    "线索":[{"规则":asdict(rule),"次数":count,"相对频率":round(count/len(cards),4)}
                            for rule,count in counts.most_common()]}
        return report


@dataclass(frozen=True)
class ScheduleQuote:
    price: int


Policy = Callable[[View], int | ScheduleQuote]


def bid_at_or_below(view: View, maximum: int, *, bid_step: int | None = None) -> int | ScheduleQuote:
    if bid_step is not None:
        minimum = view.legal_prices.get(FINAL)
        maximum = min(maximum, view.cash)
        if minimum is None or maximum < minimum:
            return PASS
        return ScheduleQuote(minimum+(maximum-minimum)//bid_step*bid_step)
    affordable = (action for action, price in view.legal_prices.items() if action >= FINAL and price <= maximum)
    return max(affordable, key=view.legal_prices.__getitem__, default=PASS)


@dataclass(frozen=True)
class Result:
    profit: tuple[int, ...]
    actions: tuple[Event, ...]
    leader: int | None
    final_price: int
    fees: tuple[int, ...]


@dataclass(frozen=True)
class FinalTurn:
    index: int = 0
    passes: int = 0
    elapsed: float = 0.
    time_left: float | None = None
    last_offer: float | None = None


@dataclass(frozen=True)
class RoleSkills:
    free_clues: int = 0
    opening_clues: tuple[tuple[ClueRule, ...], ...] = ()
    high_star_deck: bool = False
    steal_rounds: tuple[int, ...] = ()
    auction_reveal: int = 0
    category_rounds: tuple[int, ...] = ()
    category_fields: tuple[str, ...] = ()
    unique_categories: bool = False
    known_rarity_outline_round: int = 0
    category_fraction: tuple[int, str, int] | None = None
    extra_first_round_purchase: int = 0
    additional_rush_clues: int = 0
    name: str = "通用角色"


class Match:
    clue_auction_wait_until_deadline = False
    observed_clue_own_actions = False

    def __init__(self, board: Board, decks: Decks, prior: CluePrior, mean: float, rebate: float,
                 opening: int, wallet: int | tuple[int, ...], seed: int, *,
                 entry_fee: int = SIMULATED_ENTRY_FEE, artwork_prices: bool = False, rules: RoomRules = RoomRules()):
        self.board, self.prior, self.decks = board, prior, decks
        self.mean, self.rebate, self.opening = mean, rebate, opening
        self.seed = seed
        self.entry_fee = entry_fee
        self.rules = rules
        self.artwork_prices = artwork_prices
        self.wallets = (wallet,) * SEATS if type(wallet) is int else tuple(wallet)
        if len(self.wallets) != SEATS or any(type(value) is not int or value < 0 for value in self.wallets):
            raise ValueError("四个席位都需要非负整数初始资金")
        self.reset_players()
        self.roles = (RoleSkills(),) * SEATS
        self.purchase_limit = rules.purchase_limit
        self.purchase_waiters: frozenset[int] = frozenset()
        self.purchase_timing: dict[tuple[int, int], PurchaseTiming] = {}
        self.observed_purchase_windows: frozenset[tuple[int, int]] = frozenset()
        self.purchase_rechecks = False
        self.exclude_acquired_clues = True
        self.final_timing: tuple[float, float, float] | None = None
        self.clue_auction_turns: dict[int, int] = {}
        self.clue_auction_seconds: int | None = None
        # Pair the initial deals across policies. Replacements use a separate seat and round seed.
        rng = Random(seed)
        self.orders = tuple(tuple(rng.sample(range(SEATS), SEATS)) for _ in range(4))
        self.private = tuple(tuple(self.deal(rng, decks.pool("private", round_)) for _ in range(SEATS)) for round_ in range(1,5))
        self.auction = tuple(self.deal(rng, decks.pool("auction", round_)) for round_ in range(1,5))
        public = []
        for round_ in range(1,5):
            rule = rng.choice(decks.pool("public", round_))
            public.append((rule, self.disclose(rule, rng)))
        self.public = tuple(public)
        self.rush_bonus = tuple(self.disclose(rng.choice(decks.private).rule, rng) for _ in range(4))

    def reset_players(self) -> None:
        self.players = [Player(max(0, wallet-self.entry_fee)) for wallet in self.wallets]
        self.purchase_answer_override: tuple[int, int, int, ClueAnswer] | None = None
        self.public_clues: list[ClueAnswer] = []
        self.disclosed_rules: set[ClueRule] = set()
        self.public_actions: list[Event] = []
        self.all_actions: list[Event] = []
        self.rush_seat: int | None = None
        self.leader: int | None = None
        self.final_price = 0

    def replay(self, *, roles: tuple[RoleSkills, ...] | None = None, purchase_limit: int | None = None,
               exclude_acquired_clues: bool | None = None,
               purchase_waiters: frozenset[int] | None = None, recorded_auction_panels: bool = False,
               recombine_auction_panels: bool = False) -> Match:
        """Share the fixed deal while giving a different policy fresh player state."""
        match = copy(self)
        match.reset_players()
        match.clue_auction_turns = self.clue_auction_turns.copy()
        match.roles = self.roles if roles is None else roles
        if purchase_limit is not None:
            match.purchase_limit = purchase_limit
        if exclude_acquired_clues is not None:
            match.exclude_acquired_clues = exclude_acquired_clues
        if purchase_waiters is not None:
            match.purchase_waiters = purchase_waiters
        if recorded_auction_panels or recombine_auction_panels:
            match.auction = tuple(self.recorded_auction_deal(round_, recombine=recombine_auction_panels) for round_ in range(1, 5))
        for player, skills in zip(match.players, match.roles, strict=True):
            player.free_left = skills.free_clues
        return match

    def branch_final(self) -> Match:
        """Keep the final bidding position and copy state that bids can change."""
        match = copy(self)
        match.players = [replace(player, own=player.own.copy()) for player in self.players]
        match.public_actions = self.public_actions.copy()
        match.all_actions = self.all_actions.copy()
        return match

    def disclose(self, rule: ClueRule, rng: Random) -> ClueAnswer:
        return answer(rule, self.board.slots, self.board.items, self.prior.categories, rng,
                      artwork_prices=self.artwork_prices)

    def deal(self, rng: Random, deck: tuple[Card, ...]) -> tuple[tuple[Card, ClueAnswer], ...]:
        return tuple((card, self.disclose(card.rule, rng)) for card in rng.sample(deck, min(3, len(deck))))

    def recorded_auction_deal(self, round_: int, *, recombine: bool = False) -> tuple[tuple[Card, ClueAnswer], ...]:
        rng = self.skill_rng(0, round_, 8)
        cards = self.decks.sample_auction_panel(round_, rng, recombine=recombine)
        return tuple((card, self.disclose(card.rule, rng)) for card in cards) if cards is not None else self.auction[round_-1]

    def use_observed_auction_panels(self, panels):
        dealt = list(self.auction)
        for round_, cards in panels.items():
            rng = self.skill_rng(0, round_, 8)
            dealt[round_-1] = tuple((card, self.disclose(card.rule, rng)) for card in cards)
        self.auction = tuple(dealt)

    def use_observed_purchase_panels(self, seat: int, panels: dict[int, tuple[int, tuple[Card, ...]]]) -> None:
        dealt = list(self.private)
        timing = self.purchase_timing.copy()
        for round_, (clock, cards) in panels.items():
            previous = list(dealt[round_-1])
            rng = self.skill_rng(seat, round_, 9)
            previous[seat] = tuple((card, self.disclose(card.rule, rng)) for card in cards)
            dealt[round_-1] = tuple(previous)
            timing[seat, round_] = PurchaseTiming(clock, clock, 1)
        self.private = tuple(dealt)
        self.purchase_timing = timing
        self.observed_purchase_windows |= frozenset((seat, round_) for round_ in panels)

    def skill_rng(self, seat: int, round_: int, event: int, slot: int = 0) -> Random:
        return Random(((self.seed*SEATS+seat)*4+round_-1)*64 + event*4 + slot)

    def open_round(self, seat: int, round_: int) -> None:
        player, skills = self.players[seat], self.roles[seat]
        if round_ <= len(skills.opening_clues):
            rng = self.skill_rng(seat, round_, 0)
            for rule in skills.opening_clues[round_-1]:
                player.learn(self.disclose(rule, rng))
        if round_ in skills.category_rounds:
            categories = [kind for kind in self.prior.categories
                          if not skills.unique_categories or kind not in player.selected_categories]
            if categories:
                rng = self.skill_rng(seat, round_, 1)
                category = rng.choice(categories)
                player.selected_categories.append(category)
                rule = ClueRule(skills.category_fields, None, (category,), None, None, None, None, None, None)
                player.learn(replace(self.disclose(rule, rng), selected_categories=(category,)))
        if round_ == skills.known_rarity_outline_round:
            known = player.book.items
            player.learn(ClueAnswer(tuple(SeenItem(anchor, (item.width, item.height))
                                          for slot,item in zip(self.board.slots, self.board.items, strict=True)
                                          if (anchor := (slot.top, slot.left)) in known and known[anchor].rarity)))
        if skills.category_fraction and round_ == skills.category_fraction[0]:
            _, category, divisor = skills.category_fraction
            count = sum(item.category == category for item in self.board.items)//divisor
            if count:
                rule = ClueRule(REVEALS, None, (category,), None, None, count, None, None, None, full_artwork=True)
                player.learn(self.disclose(rule, self.skill_rng(seat, round_, 2)))

    def finish_private_purchase(self, seat: int, round_: int) -> None:
        if round_ in self.roles[seat].steal_rounds:
            sources = [other.purchased_clues for rival,other in enumerate(self.players) if rival != seat and other.purchased_clues]
            if sources:
                rng = self.skill_rng(seat, round_, 3)
                self.players[seat].learn(rng.choice(rng.choice(sources)))

    def rush_price(self, seat: int, round_: int, reserved: int = 0) -> int | None:
        fee = self.rules.rush_fees[round_-1]
        player = self.players[seat]
        if fee is not None and self.rush_seat is None and player.cash-player.spent-reserved >= fee:
            return fee
        return None

    def choose(self, seat: int, phase: int, round_: int, left: int, legal: dict[int, int],
               policy: Policy, cards: tuple[Card, ...] = (), reserved: int = 0, *, timer_seconds=None,
               seconds_since_offer=None, estimate_hint: tuple[float, float] | None = None,
               final_seconds: float | None = None, prioritize_free_clues: bool = False,
               clue_seconds_elapsed: float | None = None) -> int:
        player = self.players[seat]
        if phase in (0, 1, 2) and (rush_fee := self.rush_price(seat, round_, reserved)) is not None:
            legal[RUSH] = rush_fee
        estimate, evidence = (player.book.estimate(self.mean, self.prior) if estimate_hint is None else estimate_hint)
        own_actions = (submitted_actions(player.own) if self.observed_clue_own_actions and phase in (0, 2)
                       else tuple(player.own))
        view = View(seat, phase, round_, left, estimate, evidence, player.cash-player.spent, player.spent,
                    self.rules.attempts-player.attempts, self.leader, tuple(player.book.items.values()),
                    tuple(self.public_clues), tuple(player.private), tuple(self.public_actions), own_actions,
                    cards, legal.copy(), player.free_left, self.opening, self.roles[seat].name,
                    timer_seconds=timer_seconds, seconds_since_offer=seconds_since_offer,
                    prioritize_free_clues=prioritize_free_clues, clue_seconds_elapsed=clue_seconds_elapsed,
                    revealed_price_floor=player.book.revealed_price_floor(self.prior))
        decision = policy(view)
        if isinstance(decision, ScheduleQuote):
            minimum = legal.get(FINAL) if phase == 3 else None
            price = decision.price
            if (minimum is None or type(price) is not int or not minimum <= price <= view.cash
                    or (price-minimum) % self.rules.bid_step):
                raise ValueError(f"席位 {seat} 的录像报价不可用：{price}")
            action = next((action for action, amount in legal.items() if amount == price), FINAL+2)
            legal[action] = price
        else:
            action = prefer_free_clue(view, decision)
        if action not in legal:
            raise ValueError(f"席位 {seat} 选择了非法动作 {action}")
        event = Event(round_, phase, seat, action, legal[action], final_seconds if action >= FINAL else None)
        player.own.append(event)
        self.all_actions.append(event)
        if action >= 4:
            self.public_actions.append(event)
        if action == RUSH:
            player.spent += event.price
            self.rush_seat = seat
            player.learn(self.rush_bonus[round_-1])
            if extra := self.roles[seat].additional_rush_clues:
                rng = self.skill_rng(seat, round_, 4)
                for card in rng.sample(self.decks.private, min(extra, len(self.decks.private))):
                    player.learn(self.disclose(card.rule, rng))
        return action

    def private_deal(self, round_: int, seat: int) -> tuple[tuple[Card, ClueAnswer], ...]:
        dealt = self.private[round_-1][seat]
        if (seat, round_) in self.observed_purchase_windows:
            return dealt
        deck = self.decks.pool("private", round_)
        if self.roles[seat].high_star_deck:
            deck = self.decks.pool("private_high", round_)
            if len(deck) < 3:
                raise ValueError("挽昼至少需要三条已从截图核实的四星以上线索")
            dealt = self.deal(self.skill_rng(seat, round_, 5), deck)
        if not self.exclude_acquired_clues:
            return dealt
        known = self.disclosed_rules | self.players[seat].acquired_rules
        kept = []
        for pair in dealt:
            key = deterministic_clue(pair[0].rule)
            if key in known:
                kept.append(None)
                continue
            kept.append(pair)
            if key is not None:
                known.add(key)
        if None not in kept:
            return dealt
        dealt_cards = {id(pair[0]) for pair in kept if pair is not None}
        replacements = [(card, deterministic_clue(card.rule)) for card in deck if id(card) not in dealt_cards]
        replacements = [(card, key) for card, key in replacements if key not in known]
        rng = self.skill_rng(seat, round_, 7)
        for slot, pair in enumerate(kept):
            if pair is None and replacements:
                card, key = replacements.pop(rng.randrange(len(replacements)))
                kept[slot] = card, self.disclose(card.rule, rng)
                if key is not None:
                    replacements = [(candidate, identity) for candidate, identity in replacements if identity != key]
        return tuple(pair for pair in kept if pair is not None)

    def purchase_window(self, round_: int, seat: int) -> PurchaseWindow:
        cards = self.private_deal(round_, seat)
        paid_left = self.purchase_limit + (self.roles[seat].extra_first_round_purchase if round_ == 1 else 0)
        timing = self.purchase_timing.get((seat, round_))
        return PurchaseWindow(cards, {slot:pair[0].price for slot,pair in enumerate(cards, 1)}, paid_left,
                              timing.first if timing is not None else None)

    def buy(self, round_: int, seat: int, policy: Policy, window: PurchaseWindow | None = None, *,
            recheck_until: int | None = None) -> None:
        player = self.players[seat]
        window = self.purchase_window(round_, seat) if window is None else window
        timing = self.purchase_timing.get((seat, round_))
        if recheck_until is not None:
            window.seconds_left -= 1
        minimum = max(3, recheck_until or 0)
        cards = tuple(card for card, _ in window.cards)
        rush_purchases = (round_ >= 2 and seat in self.purchase_waiters
                          and self.rush_seat is not None and self.rush_seat != seat)
        while window.seconds_left is None or window.seconds_left >= minimum:
            prices = ({slot: 0 if player.free_left else price for slot, price in window.prices.items()}
                      if window.paid_left or player.free_left else {})
            legal = {PASS: 0, **{slot: price for slot, price in prices.items() if price <= player.cash-player.spent}}
            if len(legal) == 1 and self.rush_price(seat, round_) is None:
                return
            seconds = window.seconds_left
            turns_left = len(window.prices) if seconds is None else min(24, ceil(seconds * 24 / 30))
            action = self.choose(seat, 0, round_, turns_left, legal, policy, cards,
                                 timer_seconds=seconds, prioritize_free_clues=rush_purchases)
            if action == PASS and recheck_until is not None:
                window.seconds_left -= 1
                continue
            if action in (PASS, RUSH):
                return
            if player.free_left:
                player.free_left -= 1
            else:
                window.paid_left -= 1
            player.spent += legal[action]
            del window.prices[action]
            card, clue = window.cards[action-1]
            if (override := self.purchase_answer_override) and override[:3] == (seat, round_, action):
                clue = override[3]
                self.purchase_answer_override = None
            player.acquire(card, clue)
            if timing is not None:
                window.seconds_left -= timing.receipt

    def private_purchase_round(self, round_: int, order: tuple[int, ...], policies: tuple[Policy, ...]) -> None:
        waiting = []
        for seat in order:
            timing = self.purchase_timing.get((seat, round_))
            recheck = self.purchase_rechecks and timing is not None and timing.last < timing.first
            waits_for_rush = seat in self.purchase_waiters and seat != order[-1]
            if round_ >= 2 and (waits_for_rush or recheck) and self.rush_seat is None:
                window = self.purchase_window(round_, seat)
                self.buy(round_, seat, policies[seat], window)
                if self.rush_seat is None and window.prices and (window.paid_left or self.players[seat].free_left):
                    waiting.append((seat, window))
                    continue
            else:
                self.buy(round_, seat, policies[seat])
            self.finish_private_purchase(seat, round_)
        for seat, window in waiting:
            if self.rush_seat is not None:
                self.buy(round_, seat, policies[seat], window)
            elif self.purchase_rechecks and (timing := self.purchase_timing.get((seat, round_))) is not None:
                self.buy(round_, seat, policies[seat], window, recheck_until=timing.last)
            self.finish_private_purchase(seat, round_)

    def auction_window(self, round_: int, order: tuple[int, ...], policies: tuple[Policy, ...]) -> None:
        dealt = self.auction[round_-1]
        cards = tuple(pair[0] for pair in dealt)
        leads: dict[int, tuple[int, int]] = {}
        passes = 0
        default_turns = 6*SEATS
        turn_limit = self.clue_auction_turns.get(round_, default_turns)
        # Players learn the won clues after this window, so bid decisions share the same estimates.
        estimates = tuple(player.book.estimate(self.mean, self.prior) for player in self.players)
        for turn in range(turn_limit):
            seat = order[turn % SEATS]
            player = self.players[seat]
            legal = {PASS: 0}
            reserved = sum(price for owner, price in leads.values() if owner == seat)
            if not reserved:
                for slot, card in enumerate(cards):
                    minimum = leads.get(slot, (-1, 0))[1]+card.price
                    if minimum <= player.cash-player.spent:
                        legal[4+slot] = minimum
            seconds_left = None
            elapsed = None
            decisions_left = min(default_turns, turn_limit-turn)
            if self.clue_auction_seconds is not None:
                elapsed = self.clue_auction_seconds * turn / turn_limit
                seconds_left = ceil(self.clue_auction_seconds * (turn_limit - turn) / turn_limit)
                decisions_left = min(default_turns, ceil(seconds_left * 24 / 30))
            action = self.choose(seat, 2, round_, decisions_left, legal, policies[seat], cards, reserved,
                                 timer_seconds=seconds_left, clue_seconds_elapsed=elapsed, estimate_hint=estimates[seat])
            if action == RUSH:
                break
            if action == PASS:
                passes += 1
                if passes == SEATS and not self.clue_auction_wait_until_deadline:
                    break
            else:
                leads[action-4] = seat, legal[action]
                passes = 0
        for slot, (seat, price) in sorted(leads.items()):
            player = self.players[seat]
            player.spent += price
            card, clue = dealt[slot]
            player.acquire(card, clue)
            if count := self.roles[seat].auction_reveal:
                rule = ClueRule(REVEALS, None, (), None, None, count, None, None, None, full_artwork=True)
                player.learn(self.disclose(rule, self.skill_rng(seat, round_, 6, slot)))

    def final(self, round_: int, order: tuple[int, ...], policies: tuple[Policy, ...], *,
              start: FinalTurn = FinalTurn(), first_action: int | None = None,
              observe: Callable[[View, FinalTurn], None] | None = None) -> None:
        passes = start.passes
        turn_limit = SEATS*(self.rules.attempts+1)
        elapsed, last_offer, deadline = start.elapsed, start.last_offer, None
        if self.final_timing:
            initial_seconds, extension, tick = self.final_timing
            deadline = elapsed+(initial_seconds if start.time_left is None else start.time_left)
            turn_limit = max(turn_limit, start.index+int((initial_seconds+extension*SEATS*self.rules.attempts)/tick)+2)
        offsets = (0, self.rules.bid_step, self.rules.jump)
        # Terminal actions change bids but reveal no new private or public clues.
        estimates = tuple(player.book.estimate(self.mean, self.prior) for player in self.players)
        for turn in range(start.index, turn_limit):
            if deadline is not None and elapsed >= deadline:
                return
            left = deadline-elapsed if deadline is not None else None
            seat = order[turn % SEATS]
            player = self.players[seat]
            minimum = self.final_price+self.rules.bid_step if self.leader is not None else self.opening
            legal = {PASS: 0}
            if seat != self.leader and player.attempts < self.rules.attempts:
                legal.update({a: minimum+offset for a, offset in enumerate(offsets, FINAL)
                              if minimum+offset <= player.cash-player.spent})
            def choose(view):
                if observe is not None:
                    observe(view, FinalTurn(turn, passes, elapsed, left, last_offer))
                return first_action if turn == start.index and first_action is not None else policies[seat](view)

            turns_left = min(24, max(0, round(left*24/30))) if left is not None else turn_limit-turn
            action = self.choose(seat, 3, round_, turns_left, legal, choose, timer_seconds=left,
                                 seconds_since_offer=elapsed-last_offer if last_offer is not None else None,
                                 estimate_hint=estimates[seat], final_seconds=elapsed if deadline is not None else None)
            if action == PASS:
                passes += 1
                if deadline is None and passes == SEATS:
                    return
            else:
                self.leader, self.final_price = seat, legal[action]
                player.attempts += 1
                passes = 0
                if deadline is not None:
                    last_offer = elapsed
                    deadline = max(deadline, elapsed+extension)
            if deadline is not None:
                elapsed += tick

    def play_clue_rounds(self, policies: tuple[Policy, ...]) -> tuple[int, tuple[int, ...]]:
        for round_, order in enumerate(self.orders, 1):
            for seat in range(SEATS):
                self.open_round(seat, round_)
            self.private_purchase_round(round_, order, policies)
            # A rush skips the later clue phases, while the purchase screen remains available.
            if self.rush_seat is not None:
                break
            rule, clue = self.public[round_-1]
            self.public_clues.append(clue)
            if identity := deterministic_clue(rule):
                self.disclosed_rules.add(identity)
            for player in self.players:
                player.learn(clue, public=True)
            for seat in order:
                self.choose(seat, 1, round_, 1, {PASS: 0}, policies[seat])
                if self.rush_seat is not None:
                    break
            if self.rush_seat is not None:
                break
            self.auction_window(round_, order, policies)
            if self.rush_seat is not None:
                break
        fees = tuple(player.spent for player in self.players)
        if any(fee > player.cash for fee, player in zip(fees, self.players, strict=True)):
            raise RuntimeError("抢拍与线索花费合计超出余额")
        return round_, order

    def run(self, policies: tuple[Policy, ...], *,
            observe_final: Callable[[View, FinalTurn], None] | None = None) -> Result:
        round_, order = self.play_clue_rounds(policies)
        self.final(round_, order, policies, observe=observe_final)
        return self.settle(round_, order)

    def settle(self, round_: int, order: tuple[int, ...]) -> Result:
        fees = tuple(player.spent for player in self.players)
        scenario = Scenario(self.board.total, round_, self.opening, (), fees, (), order, self.rebate,
                            no_sale_penalty=self.rules.unsold_penalty, entry_fee=self.entry_fee)
        return Result(tuple(settlement_profit(scenario, self.leader, self.final_price)),
                      tuple(self.all_actions), self.leader, self.final_price, fees)


class Encoder:
    SIZE = 13
    METRIC_NAMES = tuple(dict.fromkeys(name for name in METRICS.values() if name != PER_CELL_VALUE))
    SCOPE_TYPES = ("全箱", "品质", "品类", "占格数", "组合")

    def __init__(self, categories, coin_scale: float = 1.):
        self.categories = dict(zip(categories, range(1, len(categories)+1), strict=True))
        self.coin_scale = coin_scale

    @staticmethod
    def code(value, values):
        return (values.index(value)+1)/len(values) if value in values else 0.

    def metric_code(self, metric: str | None) -> float:
        # New clue codes must preserve the feature values used to train existing checkpoints.
        if metric == PER_CELL_VALUE:
            return (len(self.METRIC_NAMES)+1)/len(self.METRIC_NAMES)
        return self.code(metric, self.METRIC_NAMES)

    def answer_row(self, clue: ClueAnswer) -> tuple[float, ...]:
        scope = clue.scope or ()
        scale = 100_000*self.coin_scale if "价值" in (clue.metric or "") else 24
        amount = clue.number/scale if isinstance(clue.number, (int, float)) else self.code(clue.number, GRADES)
        group = scope[1] if len(scope) == 2 else None
        return (self.metric_code(clue.metric), amount, len(clue.items)/12,
                self.code(scope[0] if scope else None, self.SCOPE_TYPES), self.code(group, GRADES),
                self.categories.get(group, 0)/6, (group/12 if isinstance(group, int) else 0))

    def card_row(self, card: Card) -> tuple[float, ...]:
        rule = card.rule
        return (card.price/5000, *(label in rule.reveals for label in REVEALS),
                self.metric_code(rule.metric), self.code(rule.grade, GRADES),
                *(name in rule.categories for name in self.categories), (rule.cells or 0)/12,
                (rule.count or 0)/8, (rule.random_categories or 0)/6)

    @staticmethod
    def recent(events, limit, width, encode):
        tail = events[-limit:]
        return [0.]*(width*(limit-len(tail))) + [entry for event in tail for entry in encode(event)]

    def __call__(self, view: View):
        import numpy as np

        board = np.zeros((self.SIZE, self.SIZE, 5), dtype=np.float32)
        for item in view.board:
            top, left = item.anchor
            width, height = item.shape or (0, 0)
            board[top, left] = (1., width/4, height/4, self.code(item.rarity, GRADES),
                                self.categories.get(item.category, 0)/6)
        summary = [*(view.phase == phase for phase in range(len(PHASES))), view.round/4, view.turns_left/24,
                   view.estimate/(300_000*self.coin_scale), view.evidence/8,
                   view.cash/(600_000*self.coin_scale), view.spent/(60_000*self.coin_scale),
                   view.attempts_left/FINAL_ATTEMPTS]
        summary.extend(view.leader is not None and (view.leader-view.seat) % SEATS == seat for seat in range(SEATS))
        for action in range(len(ACTIONS)):
            summary.extend((action in view.legal_prices, view.legal_prices.get(action, 0)/(300_000*self.coin_scale)))

        def event_row(event):
            return (event.round/4, event.phase/3, (event.seat-view.seat) % SEATS/3,
                    event.action/(len(ACTIONS)-1), event.price/(300_000*self.coin_scale))

        summary += self.recent(view.public_actions, 8, 5, event_row)
        summary += self.recent(view.own_actions, 8, 5, event_row)
        summary += self.recent(view.public_clues, 4, 7, self.answer_row)
        summary += self.recent(view.private_clues, 12, 7, self.answer_row)
        summary += self.recent(view.cards, 3, 9+len(self.categories), self.card_row)
        return np.concatenate((np.asarray(summary, dtype=np.float32), board.ravel()))


def fixed_policy(reserve: int, *, trade: bool = False, clue_limit: int = 1600) -> Policy:
    def choose(view):
        bids = view.legal_prices
        if FINAL in bids and bids[FINAL] <= view.estimate-view.spent-reserve:
            return FINAL
        if trade and view.phase in (0, 2) and view.evidence < 1.4:
            candidates = [action for action, price in bids.items() if 1 <= action <= 6 and price <= clue_limit]
            if candidates:
                def priority(action):
                    rule = view.cards[(action-1) % 3].rule
                    return rule.metric == "总价值", len(rule.reveals), -bids[action]
                return max(candidates, key=priority)
        return PASS
    return choose


def seat_aggressions(seed: int, count: int = SEATS) -> tuple[Aggression, ...]:
    return tuple(Aggression(level) for level in Random(seed ^ 0xA975).sample(range(101), count))


def styled_rule(style: Aggression, coin_scale: float, *, trade: bool, clue_limit: int) -> Policy:
    reserve = round((40_000-style.valuation_adjustment)*coin_scale)
    return fixed_policy(reserve, trade=trade, clue_limit=clue_limit)


class ValuePolicy:
    def __init__(self, encoder: Encoder, rng: Random, epsilon: float, weights: tuple, *,
                 blocked: frozenset[int] = frozenset(), final_policy: Policy | None = None,
                 quote_reserve: int | None = None, aggression: Aggression | None = None):
        self.encoder, self.rng, self.epsilon, self.weights = encoder, rng, epsilon, weights
        self.blocked, self.final_policy = blocked, final_policy
        self.quote_reserve = quote_reserve
        self.bid_style = aggression
        self.trajectory = []

    def quote_limit(self, view: View) -> float:
        limits = [float("inf")]
        if self.quote_reserve is not None:
            limits.append(view.estimate-view.spent-self.quote_reserve)
        if self.bid_style is not None:
            limits.append(view.estimate-view.spent+self.bid_style.valuation_adjustment*self.encoder.coin_scale)
        return min(limits)

    def features(self, view: View):
        if self.bid_style is not None:
            view = replace(view, aggression=self.bid_style.level)
        return self.encoder(view)

    def available_actions(self, view: View) -> tuple[int, ...]:
        cap = self.quote_limit(view)
        return tuple(action for action, price in view.legal_prices.items()
                     if action not in self.blocked and (action < FINAL or price <= cap))

    def __call__(self, view: View, *, scores_out: dict | None = None) -> int:
        import numpy as np

        if view.phase == 3 and self.final_policy is not None:
            return self.final_policy(view)
        legal = self.available_actions(view)
        if len(legal) == 1:
            return prefer_free_clue(view, legal[0])
        features = self.features(view)
        if self.epsilon > 0 and self.rng.random() < self.epsilon:
            action = self.rng.choice(legal)
        else:
            incoming, bias, outgoing, output_bias = self.weights
            values = np.maximum(features @ incoming + bias, 0) @ outgoing + output_bias
            if scores_out is not None:
                scores_out.update((option, round(float(values[option]-values[PASS]), 6)) for option in legal)
            action = max(legal, key=values.__getitem__)
        action = prefer_free_clue(view, action)
        self.trajectory.append((features, action))
        return action


@dataclass(frozen=True)
class ClueNetworkWeights:
    parameters: tuple
    phases: tuple[int, ...]


def clue_bid_is_contested(view: View, action: int) -> bool:
    if view.phase != 2 or not 4 <= action <= 6:
        return False
    rival_offers = {(bid.seat, bid.price) for bid in view.public_actions
                    if (bid.round, bid.phase, bid.action) == (view.round, 2, action)
                    and bid.seat != view.seat and bid.price > 0}
    return len(rival_offers) >= 2


class BargainValuePolicy(ValuePolicy):
    def __init__(self, encoder: Encoder, rng: Random, epsilon: float, weights: tuple, cap: int | None, *,
                 allow_paid_clues: bool = False, allow_clue_auction: bool = False,
                 allow_rush: bool = False, box_floor: int | None = None, entry_fee: int = 0,
                 clue_weights: tuple | ClueNetworkWeights | None = None,
                 aggression: Aggression | None = None, paid_margin_factor: float = 0.,
                 paid_margin_on_contested_clues: bool = False,
                 rush_window: tuple[int, int] | None = None):
        super().__init__(encoder, rng, epsilon, weights, aggression=aggression)
        self.cap = cap
        self.allow_paid_clues = allow_paid_clues
        self.allow_clue_auction = allow_clue_auction
        self.allow_rush = allow_rush
        self.rush_window = rush_window
        self.box_floor, self.entry_fee = box_floor, entry_fee
        self.clue_phases = clue_weights.phases if isinstance(clue_weights, ClueNetworkWeights) else (0, 2)
        self.clue_weights = clue_weights.parameters if isinstance(clue_weights, ClueNetworkWeights) else clue_weights
        self.paid_margin_factor = paid_margin_factor
        self.paid_margin_on_contested_clues = paid_margin_on_contested_clues

    def available_actions(self, view: View) -> tuple[int, ...]:
        can_rush = self.allow_rush and (self.rush_window is None or self.rush_window == (view.round, view.phase))
        if view.phase == 0:
            return tuple(action for action, price in view.legal_prices.items()
                         if action == PASS or 1 <= action <= 3 and (price == 0 or self.allow_paid_clues)
                         or (action == RUSH and can_rush and self.cap is None))
        if view.phase == 2 and self.allow_clue_auction:
            return tuple(action for action in view.legal_prices if action == PASS or 4 <= action <= 6
                         or action == RUSH and can_rush)
        limit = self.quote_limit(view)
        if self.cap is None:
            return tuple(action for action, price in view.legal_prices.items()
                         if action == PASS or (action == RUSH and can_rush and view.phase in (1, 2))
                         or (action >= FINAL and view.phase == 3 and price <= limit))
        quote = view.legal_prices.get(FINAL, self.cap+1)
        if (view.phase == 3 and quote <= min(self.cap, limit)
                and (self.box_floor is None or quote+view.spent+self.entry_fee < self.box_floor)
                and not any(event.action >= FINAL for event in view.own_actions)):
            return PASS, FINAL
        return (PASS,)

    def __call__(self, view: View, *, scores_out: dict | None = None) -> int:
        use_head = self.clue_weights is not None and view.phase in self.clue_phases
        use_margin = self.paid_margin_factor and (view.phase in self.clue_phases
                                                   or self.paid_margin_on_contested_clues and view.phase == 2)
        if not use_head and not use_margin:
            return super().__call__(view, scores_out=scores_out)
        legal = self.available_actions(view)
        paid = {action for action in legal if 1 <= action < RUSH and view.legal_prices[action] > 0}
        if not paid or self.epsilon:
            return super().__call__(view, scores_out=scores_out)
        scores = self.paid_clue_scores(view, paid, use_head=use_head, use_margin=use_margin)
        if scores_out is not None:
            scores_out.update((action, round(float(scores[action]), 6)) for action in legal)
        chosen = max(legal, key=scores.__getitem__)
        return prefer_free_clue(view, chosen)

    def paid_clue_scores(self, view: View, paid: set[int], *, use_head: bool, use_margin: bool):
        import numpy as np

        features = self.features(view)
        incoming, bias, outgoing, output_bias = self.weights
        scores = np.maximum(features @ incoming + bias, 0) @ outgoing + output_bias
        scores -= scores[PASS]
        if use_head:
            incoming, bias, outgoing, output_bias = self.clue_weights
            gains = np.maximum(features @ incoming + bias, 0) @ outgoing + output_bias
            for action in paid:
                scores[action] = gains[action-1]
        per_coin = self.paid_margin_factor/(STEP*self.encoder.coin_scale) if use_margin else 0.
        for action in paid:
            if self.paid_margin_on_contested_clues and not clue_bid_is_contested(view, action):
                continue
            scores[action] -= per_coin*view.legal_prices[action]
        return scores


def paired_interval(by_profile):
    rng = Random(42201)
    interval = sorted(fmean(rng.choices(by_profile, k=len(by_profile))) for _ in range(2000))
    return [round(interval[50], 2), round(interval[1949], 2)]


def rank_summary(differences, means, by_profile, actions) -> dict:
    return {"配对局数":len(differences), "留出盘面数":len(by_profile), "模型平均净收益":round(fmean(means), 2),
            "规则平均净收益":round(fmean(means)-fmean(differences), 2), "平均净增量":round(fmean(differences), 2),
            "按盘面重采样95%区间":paired_interval(by_profile), "模型动作":dict(actions)}


def evaluation_scores(indexed_samples, make_match, make_policies, repeat, *, rivals, seed_base,
                      roles, purchase_limit, baseline, action_names, rush_patterns, clue_windows, single_game_rank):
    scores = {name: {"differences":[], "means":[], "by_profile":[], "actions":Counter(),
                     "wins":0, "unsold":0, "spend":0, "rush_fees":0, "paid_clues":0, "free_clues":0, "win_prices":[],
                     "rank_by_profile":[]}
              for name in make_policies}
    for index, profile in indexed_samples:
        profile_differences = {name: [] for name in scores}
        for replay in range(repeat):
            seed = seed_base + index*52673 + replay
            seat = replay % SEATS
            opponents = rivals(seed) if callable(rivals) else rivals
            world = make_match(profile, seed, recorded=True)
            if world is None:
                continue
            control = (*opponents[:seat], baseline, *opponents[seat:])
            control = apply_clue_competition(world, control, seat, clue_windows, seed)
            reference = world.replay(purchase_limit=purchase_limit).run(add_recorded_rush(control, seat, rush_patterns, seed))
            for name, make_policy in make_policies.items():
                policy = make_policy(seed)
                role = (roles or {}).get(name)
                skills = tuple(role if player == seat else RoleSkills() for player in range(SEATS)) if role else None
                team = (*control[:seat], policy, *control[seat+1:])
                learned = world.replay(roles=skills, purchase_limit=purchase_limit).run(add_recorded_rush(team, seat, rush_patterns, seed))
                difference = learned.profit[seat]-reference.profit[seat]
                score = scores[name]
                score["differences"].append(difference)
                score["means"].append(learned.profit[seat])
                profile_differences[name].append(difference)
                own_events = [e for e in learned.actions if e.seat == seat]
                score["actions"].update(action_names[e.action] for e in own_events)
                score["spend"] += learned.fees[seat]
                score["rush_fees"] += sum(e.price for e in own_events if e.action == RUSH)
                score["paid_clues"] += sum(e.price for e in own_events if 1 <= e.action <= 3)
                score["free_clues"] += sum(1 <= e.action <= 3 and e.price == 0 for e in own_events)
                score["unsold"] += learned.leader is None
                if learned.leader == seat:
                    score["wins"] += 1
                    score["win_prices"].append(learned.final_price)
        for name, values in profile_differences.items():
            if values:
                score = scores[name]
                score["by_profile"].append(fmean(values))
                if single_game_rank:
                    score["rank_by_profile"].append(fmean(single_game_score(p, True) for p in score["means"][-len(values):]))
    return scores


def evaluation_worker(task):
    from joblib.externals import cloudpickle
    from threadpoolctl import threadpool_limits

    payload, samples = task
    args, options = cloudpickle.loads(payload)
    with threadpool_limits(limits=1):
        return evaluation_scores(samples, *args, **options)


def evaluate(make_match, samples, make_policies, repeat, *, second_reference=None, rivals=None, seed_base=91401,
             roles=None, comparisons=None, purchase_limit=None, baseline=None, action_names=ACTIONS,
             rush_patterns=(), clue_windows=None, workers: int = 1, single_game_rank=False) -> dict:
    if rivals is None:
        rivals = (fixed_policy(20_000, trade=True), fixed_policy(40_000), fixed_policy(60_000))
    args = (make_match, make_policies, repeat)
    options = {"rivals":rivals, "seed_base":seed_base, "roles":roles, "purchase_limit":purchase_limit,
               "baseline":baseline or fixed_policy(40_000, trade=True), "action_names":action_names,
               "rush_patterns":rush_patterns, "clue_windows":clue_windows, "single_game_rank":single_game_rank}
    indexed = list(enumerate(samples))
    workers = min(workers, len(indexed))
    if workers < 2:
        scores = evaluation_scores(indexed, *args, **options)
    else:
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import get_context

        from joblib.externals import cloudpickle

        payload = cloudpickle.dumps((args, options))
        chunk_size = ceil(len(indexed)/workers)
        tasks = [(payload, indexed[start:start+chunk_size]) for start in range(0, len(indexed), chunk_size)]
        # Each chunk retains the original sample indices and consecutive seeds.
        with ProcessPoolExecutor(max_workers=len(tasks), mp_context=get_context("spawn")) as executor:
            chunks = executor.map(evaluation_worker, tasks)
            scores = next(chunks)
            for more in chunks:
                for name, score in scores.items():
                    for key in ("differences", "means", "by_profile", "win_prices", "rank_by_profile"):
                        score[key].extend(more[name][key])
                    score["actions"].update(more[name]["actions"])
                    for key in ("wins", "unsold", "spend", "rush_fees", "paid_clues", "free_clues"):
                        score[key] += more[name][key]
    if not all(score["differences"] for score in scores.values()):
        raise ValueError("留出录像中没有能按结算总价生成的盘面")
    report = {}
    for name, score in scores.items():
        row = rank_summary(score["differences"], score["means"], score["by_profile"], score["actions"])
        count = row["配对局数"]
        row.update({"胜率":round(score["wins"]/count, 4),
                    "流拍率":round(score["unsold"]/count, 4),
                    "亏损率":round(sum(value < 0 for value in score["means"])/count, 4),
                    "最差10%对局平均净收益":round(fmean(sorted(score["means"])[:max(1, count//10)]), 2),
                    "每局免费线索":round(score["free_clues"]/count, 2),
                    "平均中标价":round(fmean(score["win_prices"]), 2) if score["win_prices"] else None,
                    "每局抢拍费":round(score["rush_fees"]/count, 2),
                    "每局买线索费用":round(score["paid_clues"]/count, 2),
                    "每局线索竞价费用":round((score["spend"]-score["rush_fees"]-score["paid_clues"])/count, 2)})
        if single_game_rank:
            profits = score["means"]
            row["机器人平均冲榜得分"] = round(fmean(single_game_score(p, True) for p in profits), 2)
            row["单局净赚至少100万局数"] = sum(p >= SINGLE_GAME_BONUS_FLOOR for p in profits)
            row["单局净赚至少100万比例"] = round(row["单局净赚至少100万局数"] / count, 4)
            row["最大单局净收益"], row["最大单局亏损"] = max(profits), max(0, -min(profits))
        if second_reference is not None:
            other = scores[second_reference]
            paired = [own-base for own, base in zip(score["by_profile"], other["by_profile"], strict=True)]
            row["相对零支出规则增量"] = round(fmean(score["means"])-fmean(other["means"]), 2)
            row["相对零支出规则95%区间"] = paired_interval(paired)
        for title, reference in (comparisons or {}).get(name, {}).items():
            other = scores[reference]
            paired = [own-base for own, base in zip(score["by_profile"], other["by_profile"], strict=True)]
            row[title] = {"平均净增量":round(fmean(score["means"])-fmean(other["means"]),2),
                          "按盘面重采样95%区间":paired_interval(paired)}
            if single_game_rank:
                rank_delta = [own-base for own, base in zip(score["rank_by_profile"], other["rank_by_profile"], strict=True)]
                row[title]["平均冲榜得分增量"] = round(fmean(rank_delta), 2)
                row[title]["冲榜得分按盘面重采样95%区间"] = paired_interval(rank_delta)
        report[name] = row
    return report


def match_number(profile) -> int:
    return match_order(profile.id.split("/", 1)[1])[0]


def recorded_private_stars(data: Path, samples) -> dict[tuple[str, int, int], int]:
    import cv2
    import numpy as np
    from mumu_clue_observer import CARD_Y, clue_stars
    from mumu_live_batch import read_journal

    observed = {}
    for sample in samples:
        folder = data / sample.id.split("/", 1)[1]
        rules = {(c.round,c.slot):c.rule for c in sample.clue_offers if c.rule}
        for event in read_journal(folder/"events.jsonl"):
            if event.get("phase") != PHASES[0]:
                continue
            frame = None
            for card in event.get("clues", []):
                slot = card.get("slot")
                key = event.get("round"), slot
                if (key not in rules or card.get("button") not in ("购买", "免费")
                        or ClueRule.read(card.get("clue") or {}) != rules[key]):
                    continue
                stars = card.get("stars")
                if stars is None and (picture := event.get("image")) and (path := folder/picture).is_file():
                    if frame is None:
                        frame = cv2.imdecode(np.fromfile(path, np.uint8),cv2.IMREAD_COLOR)
                    if frame is not None:
                        stars = clue_stars(frame, CARD_Y[slot-1])
                if type(stars) is int and 1 <= stars <= 6:
                    observed.setdefault((sample.id,*key), set()).add(stars)
    return {key:next(iter(values)) for key,values in observed.items() if len(values) == 1}


def match_context(data: Path, audit: Path, additional_audit: Path | None, *,
                  synthetic_bounds: tuple[int, int] | None = BOX_BOUNDS, read_card_stars: bool = False):
    samples = read_samples([data])
    training = [sample for sample in samples if match_number(sample) <= 90]
    prior = fit(training)
    decks = Decks(training, recorded_private_stars(data, training) if read_card_stars else None)
    catalog = read_catalog(CATALOG_PATH)
    layouts = read_layouts(audit)
    if additional_audit is not None:
        existing = {layout.recording for layout in layouts}
        layouts.extend(layout for layout in read_layouts(additional_audit) if layout.recording not in existing
                       and match_order(layout.recording.split("/", 1)[1])[0] > 119)
    boxes = CatalogPrior(layouts, {profile.id for profile in training}, catalog)
    clues = CluePrior(boxes, catalog)
    test = [sample for sample in samples if match_number(sample) > 90 and sample.id in boxes.layouts]
    training_boards = [sample for sample in training if sample.id in boxes.layouts
                       and (synthetic_bounds is None or boxes.supports_value_range(sample.id, synthetic_bounds))]
    encoder = Encoder(clues.categories)

    def make_match(profile, seed, *, recorded=False, wallet: int | tuple[int, ...] = 600_000, artwork_prices: bool = False):
        board_rng = Random(seed ^ 0x4120)
        if recorded:
            items = boxes.sample_at_settlement(profile.id, board_rng)
        elif synthetic_bounds is not None:
            items = boxes.sample_in_range(profile.id, board_rng, synthetic_bounds)
        else:
            items = boxes.sample(profile.id, board_rng)
        if items is None:
            return None
        board = Board(boxes.layouts[profile.id].slots, items)
        return Match(board, decks, clues, prior.mean, prior.loss_rebate, profile.opening, wallet, seed,
                     artwork_prices=artwork_prices)

    return make_match, training_boards, test, encoder


def recorded_room_context(folders: list[Path], prices: Path, prior_audit: Path | None, *, read_card_stars: bool = False,
                          coin_scale: float | None = None, empirical_mean: bool = False, sample_training_boxes: bool = False,
                          seat_roles=None, training_ids: set[str] | None = None, validation_ids: set[str] | None = None,
                          royal_scenarios: bool = False, clue_reference: Path | None = None,
                          purchase_wait_sampling: bool = False, recombine_auction_panels: bool = False,
                          record_average_counts: bool = False, reuse_audits: bool = False,
                          dataset: Path | None = None):
    from mumu_clue_observer import audit_settlements

    info = json.loads(prices.read_text(encoding="utf-8"))
    room = info["room"]
    opening, entry, recommended = (info[key] for key in ("final_opening", "entry_fee", "room_recommended_bankroll"))
    limits = info["simulation_assumptions"]
    rules = RoomRules(bid_step=info["bid_step"], jump=info["large_raise"], attempts=info.get("bid_attempts", FINAL_ATTEMPTS),
                      rush_fees=tuple(info["rush_fees"].get(str(round_)) for round_ in range(1, 5)),
                      purchase_limit=info["purchase_limit_seen"], unsold_penalty=limits["unsold_penalty"])
    released_roles = {}
    if dataset is not None:
        from mumu_training_data import load_training_data

        samples, layouts, released_roles = load_training_data(dataset, room)
    else:
        samples = read_samples(folders, room=room, bid_step=rules.bid_step, default_opening=opening,
                               max_clue_increment=None, final_attempts=rules.attempts)
        matches_by_folder = defaultdict(set)
        for sample in samples:
            folder_name, match_name = sample.id.split("/", 1)
            matches_by_folder[folder_name].add(match_name)
        timestamps = {f"{folder.name}/{path.parent.name}":path.stat().st_mtime_ns
                      for folder in folders for path in folder.glob("*/summary.json")}
        layouts = []
        for folder in folders:
            if match_names := matches_by_folder.get(folder.name):
                layouts.extend(layouts_from_audit(audit_settlements(folder, match_names=match_names,
                                                                   reuse_verified=reuse_audits)))
        available = {layout.recording for layout in layouts}
        samples = sorted((sample for sample in samples if sample.id in available), key=lambda sample: timestamps[sample.id])
    layouts_by_id = {layout.recording:layout for layout in layouts}
    if len(samples) < 2:
        raise ValueError("同一场次至少需要两局可复算盘面，分别用于训练和留出验证")
    if training_ids is None and validation_ids is None:
        hold_out = max(1, len(samples)//4)
        training, test = samples[:-hold_out], samples[-hold_out:]
    else:
        if not training_ids or not validation_ids or training_ids & validation_ids:
            raise ValueError("训练和独立验收录像必须分别指定且互不重叠")
        training = [sample for sample in samples if sample.id in training_ids]
        test = [sample for sample in samples if sample.id in validation_ids]
        if not training or not test:
            raise ValueError("指定的训练或独立验收录像没有可复算盘面")
    value_center = fmean(sample.value for sample in training) if empirical_mean else recommended
    stars = {}
    private_roles = {**released_roles, **{key:roster[0] for key,roster in (seat_roles or {}).items()
                                         if roster and roster[0]}}
    source = {folder.name:folder for folder in folders}
    if dataset is None:
        for sample in training:
            if sample.id not in private_roles:
                folder, match = sample.id.split("/",1)
                summary = json.loads((source[folder]/match/"summary.json").read_text(encoding="utf-8"))
                private_roles[sample.id] = summary.get("lobby_role")
    if read_card_stars:
        for folder in folders:
            stars.update(recorded_private_stars(folder, (sample for sample in training if sample.id.startswith(folder.name+"/"))))
    decks = Decks(training, stars, private_roles)
    if len(training) < 3 and prior_audit is None:
        raise ValueError("至少需要三个训练盘面来估计藏品分布")
    fallback = read_layouts(prior_audit)[:8] if len(training) < 3 else []
    prior_ids = {layout.recording for layout in fallback} if fallback else {sample.id for sample in training}
    catalog = read_catalog(CATALOG_PATH)
    boxes = CatalogPrior(layouts+fallback, prior_ids, catalog, category_prior=empirical_mean, item_prior=empirical_mean)
    clues = CluePrior(boxes, catalog, record_average_counts=record_average_counts)
    training = [sample for sample in training if boxes.supports_value_range(sample.id, (sample.value, sample.value))]
    observed_values = {sample.id:sample.value for sample in training}
    value_ranges = empirical_value_ranges(observed_values) if sample_training_boxes else {}
    sampler, randomized_decks = None, decks
    if royal_scenarios:
        from mumu_royal_sampling import RoyalBoardSampler

        if room != "富豪场" or not training:
            raise ValueError("富豪场随机盘面需要至少一局可复算的训练录像")
        sampler = RoyalBoardSampler(catalog, [layouts_by_id[sample.id] for sample in training], recommended, boxes)
        if clue_reference:
            randomized_decks = decks.with_reference_rules(clue_reference)

    def make_match(profile, seed, *, recorded=False, scenario_seed=None, stress_board=False):
        if sampler is not None and (scenario_seed is not None or not recorded and seed % 8):
            board_seed = seed if scenario_seed is None else scenario_seed
            draw = sampler.draw_stress if stress_board else sampler.draw
            slots, items = draw(board_seed ^ 0x4120)
            world = Match(Board(slots, items), randomized_decks, clues, value_center, limits["loser_rebate_fraction"],
                          opening, sampler.wallets(board_seed ^ 0x6113), seed, entry_fee=entry, rules=rules)
            world.final_timing = (30., 5., .75)
            return world.replay(recombine_auction_panels=True) if recombine_auction_panels else world
        layout = layouts_by_id[profile.id]
        board_rng = Random(seed ^ 0x4120)
        bounds = value_ranges.get(profile.id) if not recorded else None
        items = (boxes.sample_in_range(profile.id, board_rng, bounds) if bounds is not None
                 else boxes.sample_at_settlement(profile.id, board_rng))
        if items is None:
            return None
        world = Match(Board(layout.slots, items), decks, clues, value_center, limits["loser_rebate_fraction"],
                      opening, recommended, seed, entry_fee=entry, rules=rules)
        if purchase_wait_sampling and room == "新贵场":
            seats = Random(seed ^ 0x621853).getrandbits(SEATS)
            world.purchase_waiters = frozenset(seat for seat in range(SEATS) if seats & (1 << seat))
        return world.replay(recombine_auction_panels=True) if recombine_auction_panels else world

    box_values = sorted(observed_values.values())
    occurrence, draws = boxes.item_frequencies(observed_values, ranges=value_ranges) if empirical_mean else ({},0)
    varying = sum(low < high for low, high in value_ranges.values())
    return make_match, training, test, Encoder(clues.categories, coin_scale=coin_scale or recommended/300_000), {
        "场次":room, "盲盒估值先验":value_center, "盘面先验来源":"大众场备用" if fallback else room,
        "训练录像":[sample.id for sample in training], "留出录像":[sample.id for sample in test],
        "初始本金模拟值":recommended, "入场费":entry, "最终起拍":opening, "最小加价":rules.bid_step,
        "大额加价":rules.jump, "抢拍费用":rules.rush_fees, "普通购买次数":rules.purchase_limit,
        "流拍罚金假设":rules.unsold_penalty, "亏损补贴比例假设":limits["loser_rebate_fraction"],
        "线索出现频率":decks.frequency(),
        "同屏核实三张竞价卡的训练轮数":{round_:len(panels) for round_,panels in decks.recorded_auction_panels.items()},
        "按实录频数重组竞价卡":recombine_auction_panels,
        "随机等待抢拍席位":purchase_wait_sampling and room == "新贵场",
        "挽昼专属线索与通用池分开":decks.role_separated,
        "价值分布":{"训练盒值":box_values,
                    "盒值采样":"沿用盘面轮廓与品质，在实测总价附近重新抽取兼容藏品" if varying else
                                "复用观测总价和布局，按图鉴补全单件",
                    "可在总价区间抽取的训练盘面":varying,
                    "训练盘面抽样范围":value_ranges,
                    "单件候选格数":boxes.training_slots,"单件唯一可确认数":sum(boxes.item_observations.values()),
                    "单件价值出现":[{**asdict(item),"次数":count} for item,count in boxes.item_observations.most_common()],
                    "单件频率抽样箱数":draws,
                    "每箱单件出现期望":[{**asdict(item),"每箱估计件数":round(occurrence.get(item,0.),5)}
                                      for item in dict.fromkeys(item for pool in catalog.values() for item in pool)]
                                      if draws else []},
    }


def weight_arrays(model) -> tuple | ClueNetworkWeights:
    left, right = model[0], model[2]
    weights = (left.weight.detach().numpy().T.copy(), left.bias.detach().numpy().copy(),
               right.weight.detach().numpy().T.copy(), right.bias.detach().numpy().copy())
    if phases := getattr(model, "clue_phases", ()):
        return ClueNetworkWeights(weights, phases)
    return weights


def value_network(features: int):
    from torch import nn
    return nn.Sequential(nn.Linear(features, 64), nn.ReLU(), nn.Linear(64, len(ACTIONS)))


def sampled_seat_roles(role_pool, roster, seed: int, salt: int):
    random_roles = Random(seed ^ salt).choices(role_pool, k=SEATS)
    if roster and len(roster) == SEATS and seed & 1:
        available = {role.name:role for role in role_pool}
        return tuple(available.get(name, fallback) for name,fallback in zip(roster,random_roles,strict=True))
    return tuple(random_roles)


def sample_recorded_rush(patterns, seats, seed: int):
    if not patterns:
        return None
    rng = Random(seed ^ 0xBB7219)
    pattern = rng.choice(patterns)
    return (rng.choice(seats), pattern) if pattern is not None else None


def add_recorded_rush(policies, focus: int, patterns, seed: int):
    scheduled = sample_recorded_rush(patterns, [seat for seat in range(SEATS) if seat != focus], seed)
    if scheduled is None:
        return policies
    seat, pattern = scheduled
    base = policies[seat]

    def choose(view: View) -> int:
        if (view.round, view.phase) == pattern and RUSH in view.legal_prices:
            return RUSH
        return base(view)

    return (*policies[:seat], choose, *policies[seat+1:])


def train_bargain_pairs(model, encoder, make_match, profiles, count, rng, agent_policy, role_pool, clue_limit,
                        *, stress=False, role_rosters=None, rush_patterns=(), clue_windows=None, single_game_rank=False):
    import numpy as np
    import torch
    from torch import nn

    states, differences = [], []
    compared_actions = []
    weights = weight_arrays(model)
    coin_unit = STEP*encoder.coin_scale
    if stress:
        from mumu_auction_opponent_styles import extreme_assignments, extreme_opponent

    for i in range(count):
        seed = rng.getrandbits(64)
        focus = i % SEATS
        profile = rng.choice(profiles)
        world = make_match(profile, seed)
        if role_pool:
            roster = role_rosters.get(profile.id) if role_rosters else None
            world = world.replay(roles=sampled_seat_roles(role_pool, roster, seed, 8217))
        styles = seat_aggressions(seed)
        bidder = agent_policy(seed, 0., weights, aggression=styles[focus])
        players = [bidder if seat == focus else styled_rule(style, encoder.coin_scale,
                                                            trade=bool(seat % 2), clue_limit=clue_limit)
                   for seat, style in enumerate(styles)]
        if stress:
            world.final_timing = (30., 5., .75)
            extremes = extreme_assignments(seed, [seat for seat in range(SEATS) if seat != focus], i//SEATS % SEATS)
            for seat, archetype in extremes.items():
                players[seat] = extreme_opponent(players[seat], archetype, seed, seat, focus)
        team = apply_clue_competition(world, tuple(players), focus, clue_windows, seed)
        team = add_recorded_rush(team, focus, rush_patterns, seed)
        follow_up = team if bidder.cap is None else (*team[:focus], lambda view: PASS, *team[focus+1:])
        seen_prices = set()

        def collect(view: View, turn: FinalTurn):
            if view.seat != focus or FINAL not in bidder.available_actions(view):
                return
            price = view.legal_prices[FINAL]
            if turn.time_left is not None and not 1 < turn.time_left <= 10:
                return
            key = (price, turn.time_left <= 5) if turn.time_left is not None else price
            if key in seen_prices:
                return
            seen_prices.add(key)
            order = world.orders[view.round-1]
            risk = styles[focus].loss_adjusted_profit

            def outcome(action, policies):
                branch = world.branch_final()
                branch.final(view.round, order, policies, start=turn, first_action=action)
                return branch.settle(view.round, order).profit[focus]

            def wait_for_change(current):
                return follow_up[focus](current) if current.legal_prices.get(FINAL, 0) > price else PASS

            wait_team = (*follow_up[:focus], wait_for_change, *follow_up[focus+1:]) if stress else follow_up
            waiting = outcome(PASS, wait_team)
            choices = tuple(action for action in bidder.available_actions(view) if action >= FINAL) if stress else (FINAL,)
            features = bidder.features(view)
            for action in choices:
                net = outcome(action, follow_up)
                states.append(features)
                compared_actions.append(action)
                differences.append((net-waiting, risk(single_game_score(net, single_game_rank))
                                     -risk(single_game_score(waiting, single_game_rank))))

        world.run(team, observe_final=collect)
        if (i+1) % 600 == 0 or i+1 == count:
            print(f"已模拟出价与弃权 {i+1}/{count} 局，得到 {len(differences)} 个同盘面对比",flush=True)
    if states:
        inputs = torch.from_numpy(np.stack(states))
        actions = torch.tensor(compared_actions)
        targets = torch.tensor([adjusted/coin_unit for _, adjusted in differences], dtype=torch.float32)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
        for _ in range(8):
            for batch in torch.randperm(len(states)).split(256):
                scores = model(inputs[batch])
                chosen_scores = scores.gather(1, actions[batch, None]).squeeze(1)
                loss = nn.functional.smooth_l1_loss(chosen_scores-scores[:, PASS], targets[batch])
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.)
                optimizer.step()
    return {"模拟局数":count, "同盘面出价与弃权配对":len(differences),
            "对比出价动作":{ACTIONS[action]:number for action, number in Counter(compared_actions).items()},
            "出价净收益更高的配对":sum(gain > 0 for gain, _ in differences),
            "出价相对弃权的平均净增量":round(fmean(gain for gain, _ in differences)) if differences else None}


def clue_value_network(features: int):
    from torch import nn

    return nn.Sequential(nn.Linear(features, 48), nn.ReLU(), nn.Linear(48, RUSH-1))


def checkpoint_clue_model(checkpoint: dict, *, free_order: bool = False):
    key = "free_clue_value_state" if free_order else "clue_value_state"
    if (state := checkpoint.get(key)) is None:
        return None
    model = clue_value_network(checkpoint["features"])
    model.load_state_dict(state)
    if "clue_value_phases" in checkpoint and not free_order:
        phases = tuple(checkpoint["clue_value_phases"])
        if not phases or any(phase not in (0, 2) for phase in phases):
            raise ValueError("线索收益模型的阶段必须是选购或拍卖")
        model.clue_phases = phases
    return model


@dataclass(frozen=True)
class ClueWithdrawal:
    net: int
    bid_fee_difference: int
    final_quotes: tuple[int, ...]
    rebid_after_pass: bool
    awards: tuple[Event | None, Event | None, Event | None]


@dataclass(frozen=True)
class CluePair:
    recording: str
    view: View
    offer: int
    bid_net: int
    wait_net: int
    fee_change: int
    bid_quotes: tuple[int, ...] = ()
    wait_quotes: tuple[int, ...] = ()
    chosen_in_baseline: bool = False
    reference_action: int = PASS
    bid_quote_margin: int | None = None
    wait_quote_margin: int | None = None
    withdrawal: ClueWithdrawal | None = None
    reference_chosen_in_baseline: bool = False

    @property
    def gain(self) -> int:
        return self.bid_net - self.wait_net


def collect_clue_pairs(make_match, profiles, count, rng, agent, role_pool, clue_limit, scale, *,
                       role_rosters=None, rush_patterns=(), phases=(0, 2), match_setup=None, prepare_view=None,
                       clue_windows=None, compare_free_orders=False, options_per_world=1, review_auction_withdrawal=False,
                       compare_same_price_orders=False, pair_purchase_draws=False):
    for index in range(count):
        seed = rng.getrandbits(64)
        focus = index % SEATS
        phase = phases[(index + index//SEATS) % len(phases)]
        profile = rng.choice(profiles)
        world = make_match(profile, seed)
        if world is None:
            continue
        baseline_world = world
        if match_setup is None:
            roster = role_rosters.get(profile.id) if role_rosters else None
            skills = sampled_seat_roles(role_pool, roster, seed, 8217) if role_pool else None
            styles = seat_aggressions(seed)
            rivals = tuple(styled_rule(style, scale, trade=bool(seat % 2), clue_limit=clue_limit)
                           for seat, style in enumerate(styles))
            rivals = apply_clue_competition(world, rivals, focus, clue_windows, seed)
            rivals = add_recorded_rush(rivals, focus, rush_patterns, seed)
            aggression = styles[focus]
        else:
            baseline_world = world.replay()
            skills, rivals, aggression = match_setup(baseline_world, profile, seed, focus)
        learner = agent(seed, aggression=aggression)
        positions = []
        calls = 0

        def observe(view):
            nonlocal calls
            if prepare_view is not None:
                view = prepare_view(view)
            chosen = learner(view)
            if view.phase == phase:
                legal = learner.available_actions(view)
                reference = PASS
                if compare_same_price_orders:
                    paid = defaultdict(list)
                    for action in legal:
                        if view.phase == 0 and 1 <= action <= 3 and view.legal_prices[action] > 0:
                            paid[view.legal_prices[action]].append(action)
                    for group in paid.values():
                        if len(group) < 2:
                            continue
                        reference = chosen if chosen in group else Random(seed ^ calls).choice(group)
                        if pair_purchase_draws and reference != chosen:
                            continue
                        options = tuple(action for action in group if action != reference and (not pair_purchase_draws
                                        or view.cards[reference-1].rule.shares_random_draw(view.cards[action-1].rule)))
                        if options:
                            positions.append((calls, view, chosen, options, reference))
                    calls += 1
                    return chosen
                if compare_free_orders:
                    free = tuple(action for action in legal if 1 <= action <= 3 and view.legal_prices[action] == 0)
                    offers = tuple(action for action in free if action != chosen) if chosen in free else ()
                    reference = chosen
                else:
                    offers = tuple(action for action in legal if 1 <= action < RUSH and view.legal_prices[action] > 0)
                if review_auction_withdrawal:
                    prior_bids = {event.action for event in view.own_actions
                                  if (event.round, event.phase) == (view.round, 2)}
                    offers = tuple(action for action in offers if view.phase == 2 and action in prior_bids)
                if offers:
                    positions.append((calls, view, chosen, offers, reference))
            calls += 1
            return chosen

        baseline = baseline_world.replay(roles=skills).run((*rivals[:focus], observe, *rivals[focus+1:]))
        if not positions:
            continue
        initial = rng.choice(positions)
        primary_offer = rng.choice(initial[3])
        selections = [(initial, primary_offer)]
        if options_per_world > 1:
            extra = [(state, action) for state in positions for action in state[3]
                     if (state[0], action) != (initial[0], primary_offer)]
            selections.extend(Random(seed ^ 0x13C3FA).sample(extra, min(options_per_world-1, len(extra))))
        outcomes = {}
        for (position, view, chosen, _, reference), offer in selections:
            reveal_seed = seed ^ (position << 16) ^ 0xB427 if pair_purchase_draws else None

            def play(action, *, withdrawn=None):
                if action == chosen and withdrawn is None and reveal_seed is None:
                    return baseline
                key = position, action, withdrawn, reveal_seed
                if key in outcomes:
                    return outcomes[key]
                policy = agent(seed, aggression=aggression)
                calls = 0

                def replace_action(current):
                    nonlocal calls
                    calls += 1
                    if prepare_view is not None:
                        current = prepare_view(current)
                    if calls == position+1:
                        if current != view:
                            raise RuntimeError("线索配对在指定决策前已分叉")
                    if calls >= position+1 and withdrawn is not None and (current.round, current.phase) == (view.round, 2):
                        return policy(replace(current, legal_prices={option:price for option, price in current.legal_prices.items()
                                                                    if option != withdrawn}))
                    if calls == position+1:
                        if reveal_seed is not None:
                            shared = branch.disclose(view.cards[action-1].rule, Random(reveal_seed))
                            branch.purchase_answer_override = focus, view.round, action, shared
                        return action
                    return policy(current)

                alternative = world
                branch_skills, branch_rivals = skills, rivals
                if match_setup is not None:
                    alternative = world.replay()
                    branch_skills, branch_rivals, _ = match_setup(alternative, profile, seed, focus)
                branch = alternative.replay(roles=branch_skills)
                result = branch.run((*branch_rivals[:focus], replace_action, *branch_rivals[focus+1:]))
                if calls <= position:
                    raise RuntimeError("线索配对未到达指定决策")
                outcomes[key] = result
                return result

            if aggression is not None:
                view_for_training = replace(view, aggression=aggression.level)
            else:
                view_for_training = view
            bid, wait = play(offer), play(reference)
            bid_quotes, wait_quotes = (tuple(event.price for event in result.actions if event.seat == focus and event.action >= FINAL)
                                       for result in (bid, wait))
            # Hidden settlement value is used only to label the risk of a possible win at an actual simulated quote.
            bid_margin, wait_margin = (
                world.board.total-quotes[-1]-result.fees[focus]-baseline_world.entry_fee if quotes else None
                for result, quotes in ((bid, bid_quotes), (wait, wait_quotes)))
            withdrawal = None
            if review_auction_withdrawal:
                withdrawn = play(PASS, withdrawn=offer)

                def own_actions_after_target(result):
                    return tuple(event for event in result.actions if event.seat == focus)[position:]

                def uses_offer(event):
                    return (event.round, event.phase, event.action) == (view.round, 2, offer)

                if any(uses_offer(event) for event in own_actions_after_target(withdrawn)):
                    raise RuntimeError("已退出的线索竞价再次报价")
                # The last bid on this lot is charged at the end of the window. Earlier bids are only reservations.
                awards = tuple(next((event for event in reversed(result.actions) if uses_offer(event)), None)
                               for result in (bid, wait, withdrawn))
                withdrawal = ClueWithdrawal(
                    withdrawn.profit[focus], bid.fees[focus]-withdrawn.fees[focus],
                    tuple(event.price for event in withdrawn.actions if event.seat == focus and event.action >= FINAL),
                    any(uses_offer(event) for event in own_actions_after_target(wait)), awards,
                )
            yield CluePair(profile.id, view_for_training, offer, bid.profit[focus], wait.profit[focus],
                           bid.fees[focus]-wait.fees[focus], bid_quotes, wait_quotes, offer == chosen, reference,
                           bid_margin, wait_margin, withdrawal, reference == chosen)


def train_clue_pairs(encoder, make_match, profiles, count, rng, agent, role_pool, clue_limit, *,
                     role_rosters=None, rush_patterns=(), phases=(0, 2), match_setup=None, prepare_view=None,
                     gain_loss: str = "huber", clue_windows=None, compare_free_orders=False, loss_tail=None,
                     options_per_world=1, quote_tail=None, single_game_rank=False):
    import numpy as np
    import torch
    from torch import nn

    if gain_loss not in ("huber", "mse"):
        raise ValueError("线索收益损失函数必须是 huber 或 mse")
    observations = list(collect_clue_pairs(make_match, profiles, count, rng, agent, role_pool, clue_limit,
                                           encoder.coin_scale, role_rosters=role_rosters, rush_patterns=rush_patterns,
                                           phases=phases, match_setup=match_setup, prepare_view=prepare_view,
                                           clue_windows=clue_windows, compare_free_orders=compare_free_orders,
                                           options_per_world=options_per_world))
    stats = {"模拟盘数":count, "收益拟合损失":gain_loss}
    if options_per_world > 1:
        stats["每个模拟盘面最多对照动作"] = options_per_world
    if compare_free_orders:
        stats["免费线索改选配对数"] = len(observations)
        stats["同盘改选后净收益更高的配对数"] = sum(pair.gain > 0 for pair in observations)
    else:
        stats.update({"付费动作与等待配对数":len(observations), "按线索阶段":{}})
        for label, phase in (("付费购买", 0), ("竞价线索", 2)):
            gains = [pair.gain for pair in observations if pair.view.phase == phase]
            stats["按线索阶段"][label] = {"配对数":len(gains), "花费净收益更高的配对数":sum(gain > 0 for gain in gains),
                                           "花费相对等待的平均净增量":round(fmean(gains), 2) if gains else None}
    if not observations:
        return None, stats
    x = torch.from_numpy(np.stack([encoder(pair.view) for pair in observations]))
    actions = torch.tensor([pair.offer-1 for pair in observations])
    references = torch.tensor([pair.reference_action-1 for pair in observations]) if compare_free_orders else None
    gains = [single_game_score(pair.bid_net, single_game_rank)-single_game_score(pair.wait_net, single_game_rank)
             for pair in observations]
    if loss_tail is not None:
        knee, weight = loss_tail
        penalties = [weight * (max(0, -pair.bid_net-knee) - max(0, -pair.wait_net-knee)) for pair in observations]
        gains = [gain-penalty for gain, penalty in zip(gains, penalties, strict=True)]
        stats["尾部目标"] = {"亏损起点":knee, "额外权重":weight, "受到影响的配对":sum(penalty != 0 for penalty in penalties)}
    if quote_tail is not None:
        knee, weight = quote_tail
        deficits = [(max(0, -(pair.bid_quote_margin or 0)-knee), max(0, -(pair.wait_quote_margin or 0)-knee))
                    for pair in observations]
        gains = [gain-weight*(buy-wait) for gain, (buy, wait) in zip(gains, deficits, strict=True)]
        stats["报价潜在尾部目标"] = {"假设":"对手停手且本席以本分支最后一笔合法报价成交",
                            "亏损起点":knee, "额外权重":weight,
                            "受到影响的配对":sum(buy != wait for buy, wait in deficits),
                            "买线索后潜在亏损超过阈值":sum(buy > 0 for buy, _ in deficits),
                            "等待后潜在亏损超过阈值":sum(wait > 0 for _, wait in deficits),
                            "影响盘面数":len({p.recording for p, (buy, wait) in zip(observations, deficits, strict=True) if buy != wait})}
    gain = torch.tensor([value/(STEP*encoder.coin_scale) for value in gains], dtype=torch.float32)
    model = clue_value_network(x.shape[1])
    if phases != (0, 2):
        model.clue_phases = tuple(phases)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0006)
    for _ in range(12):
        for batch in torch.randperm(len(gain)).split(128):
            scores = model(x[batch])
            predicted = scores.gather(1, actions[batch, None]).squeeze(1)
            if references is not None:
                predicted = predicted - scores.gather(1, references[batch, None]).squeeze(1)
            loss = (nn.functional.mse_loss(predicted, gain[batch]) if gain_loss == "mse"
                    else nn.functional.smooth_l1_loss(predicted, gain[batch], beta=.1))
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
    return model, stats


def select_clue_model(make_match, profiles, repeat, rivals, roles, agent_policy, weights, current, fitted, *, clue_windows=None):
    candidates = {"自博弈":None, **({"上一版配对":current} if current is not None else {}), "本次配对":fitted}
    factories = {name:(lambda seed, optional=head: agent_policy(seed, 0, weights, optional))
                 for name, model in candidates.items() for head in (weight_arrays(model) if model is not None else None,)}
    validation = {role.name:evaluate(make_match, profiles, factories, repeat, rivals=rivals, clue_windows=clue_windows,
                                     roles=dict.fromkeys(factories, role),
                                     comparisons={name:{"相对自博弈":"自博弈"} for name in factories if name != "自博弈"})
                  for role in roles}
    selected = max(candidates, key=lambda name:fmean(results[name]["模型平均净收益"] for results in validation.values()))
    return candidates[selected], {"采用":selected,"留出同盘面比较":validation}


def compare_roles(make_match, profiles, encoder, weights, repeat, rivals, *, cap=2_000_000,
                  allow_paid=False, box_floor=None, entry_fee=0, clue_weights=None, clue_windows=None, workers=1,
                  single_game_rank=False):
    from mumu_role_strategy_eval import ROLES

    first = next((world for profile in profiles if (world := make_match(profile, 0, recorded=True)) is not None), None)
    if first is None:
        raise ValueError("没有可用于角色对照的留出盘面")
    roles = {name:skills for name,skills in ROLES.items() if not skills.high_star_deck or len(first.decks.private_high) >= 3}

    def factory(seed):
        return BargainValuePolicy(encoder, Random(seed), 0, weights, cap, allow_paid_clues=allow_paid,
                                  allow_clue_auction=allow_paid,
                                  box_floor=box_floor, entry_fee=entry_fee, clue_weights=clue_weights)

    return {"每个角色采用的策略":"同一模型，比较合法动作的平均净收益" if cap is None else
            "同一模型，按对应技能处理线索，最终只允许单笔最低报价",
            "允许付费买线索":allow_paid, "报价上限":cap,
            "缺少可核实技能输入":[name for name in ROLES if name not in roles],
            "结果":evaluate(make_match, profiles, dict.fromkeys(roles, factory), repeat, rivals=rivals, roles=roles,
                          clue_windows=clue_windows, workers=workers, single_game_rank=single_game_rank,
                          comparisons={name:{title:reference for title,reference in (
                              ("相对通用角色","通用角色"), ("相对佩洛伊斯","佩洛伊斯")) if name != reference}
                                       for name in roles})}


def compare_spending(make_match, profiles, encoder, weights, repeat, rivals, role, *, cap, box_floor, entry_fee,
                     auctions=False, clue_weights=None, clue_windows=None, workers=1):
    from mumu_role_strategy_eval import ROLES

    limits = {"仅免费线索，最终不报价":(0, False), "仅免费线索，允许最低报价":(cap, False),
              "允许自选付费线索和最低报价":(cap, True)}
    passive, free, paid = limits

    def factory(limit, allow_paid, allow_auction=False, allow_rush=False):
        def choose(seed):
            return BargainValuePolicy(encoder, Random(seed), 0, weights, limit, allow_paid_clues=allow_paid,
                                      allow_clue_auction=allow_auction, allow_rush=allow_rush,
                                      box_floor=box_floor, entry_fee=entry_fee, clue_weights=clue_weights)
        return choose

    comparisons = {free:{"相对完全不报价":passive}, paid:{"相对仅领免费线索":free, "相对完全不报价":passive}}
    if auctions:
        name = "允许自选付费线索、线索竞价和最低报价"
        limits[name] = cap, True, True
        comparisons[name] = {"相对只允许购买线索":paid, "相对完全不报价":passive}
        if cap is None:
            rushed = "也允许提前竞拍"
            limits[rushed] = cap, True, True, True
            comparisons[rushed] = {"相对只允许最终报价":name}
    return evaluate(make_match, profiles, {name:factory(*limit) for name,limit in limits.items()},
                    repeat, rivals=rivals, roles=dict.fromkeys(limits, ROLES[role]),
                    comparisons=comparisons, clue_windows=clue_windows, workers=workers)


def load_weights(path: Path, encoder: Encoder, room: str, features: int | None = None):
    import torch

    saved = torch.load(path, map_location="cpu", weights_only=True)
    roles = ()
    if hasattr(encoder, "show_role"):
        from mumu_role_strategy_eval import ROLES

        roles = tuple(ROLES)
    if (saved["schema"] != (2 if roles else 1) or tuple(saved.get("roles", ())) != roles
            or tuple(saved["actions"]) != ACTIONS or tuple(saved["categories"]) != tuple(encoder.categories)
            or saved.get("room", "大众场") != room or saved.get("coin_scale", 1.) != encoder.coin_scale
            or (features is not None and saved["features"] != features)):
        raise ValueError("已有模型的场次、动作或盘面编码与当前模拟不符")
    network = value_network(saved["features"])
    network.load_state_dict(saved["state"])
    return network


def audit_model(args, make_match, test, encoder, room_info=None) -> dict:
    network = load_weights(args.model, encoder, room_info["场次"] if room_info else "大众场")
    weights = weight_arrays(network)

    def learner(blocked=(), final_rule=None, reserve=None):
        return lambda seed: ValuePolicy(encoder, Random(seed), 0, weights, blocked=frozenset(blocked),
                                        final_policy=final_rule, quote_reserve=reserve)

    variants = {"原模型":learner(), "停用提前竞拍":learner((RUSH,)),
                "停用购买线索":learner((1, 2, 3)), "停用线索竞价":learner((4, 5, 6)),
                "只允许最低最终报价":learner((9, 10)),
                "最终改用规则":learner(final_rule=fixed_policy(40_000)),
                "停用抢拍且最终改用规则":learner((RUSH,), fixed_policy(40_000)),
                "只由模型控制最终竞拍":learner(range(1, 8)),
                "零支出模型且预留4万":learner(range(1, 8), reserve=40_000),
                "零支出模型且预留6万":learner(range(1, 8), reserve=60_000),
                "零支出规则":lambda seed: fixed_policy(40_000),
                "规则":lambda seed: fixed_policy(40_000, trade=True)}
    groups = {"原留出": [p for p in test if match_number(p) <= 119],
              "新留出": [p for p in test if match_number(p) > 119]}
    return {"动作筛除不改变神经网络输入":True, "每盘面配对次数":args.repeat,
            "结果":{name:evaluate(make_match, profiles, variants, args.repeat, second_reference="零支出规则")
                   for name, profiles in groups.items() if profiles}}


def with_final_timing(make_match):
    """Use the same clock for training deals, their paired branches and held-out evaluation."""
    def timed_match(profile, seed, **options):
        match = make_match(profile, seed, **options)
        if match is not None and match.final_timing is None:
            match.final_timing = (30., 5., .75)
        return match
    return timed_match


def main() -> None:
    import numpy as np
    import torch
    from torch import nn

    parser = argparse.ArgumentParser(description="无角色技能的四人拍卖离线自博弈")
    parser.add_argument("--data", type=Path, action="append", default=[])
    parser.add_argument("--dataset", type=Path, help="直接使用匿名盘面、线索和报价 JSON")
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--additional-audit", type=Path, help="追加第 120 局起的留出盘面")
    parser.add_argument("--room-prices", type=Path, help="使用指定场次的实测规则，每个 --data 对应同场次录像目录")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--initial-model", type=Path, help="沿用同场次已有权重继续训练")
    parser.add_argument("--transfer-room", help="从另一场次现有模型迁移权重，沿用其硬币编码比例")
    parser.add_argument("--compare-roles", action="store_true", help="在留出新贵场盘面配对比较不同角色")
    parser.add_argument("--evaluation-workers", type=int, help="留出盘面和角色对照使用的 CPU 进程数")
    parser.add_argument("--bargain-cap", type=int, help="只训练免费线索和上限以内的单笔最低报价")
    parser.add_argument("--maximize-profit", action="store_true", help="训练平均净收益，不使用历史盒值或成交价上限")
    parser.add_argument("--single-game-rank", action="store_true", help="富豪场单席净赚满100万时，整笔净收益按双倍机器人得分训练")
    parser.add_argument("--skills-and-clue-purchases", action="store_true", help="使用角色技能，允许购买和竞价线索")
    parser.add_argument("--below-recorded-box", action="store_true", help="总花费须低于已有真机录像核实的最低盒值")
    parser.add_argument("--bargain-paired-episodes", type=int, default=0, help="按同盘面的出价和结束出价收益细调模型")
    parser.add_argument("--clue-paired-episodes", type=int, help="配对比较花费线索与等待，默认使用自博弈局数的四分之一")
    parser.add_argument("--audit-model", action="store_true", help="重载已有模型并比较限制动作后的效果")
    parser.add_argument("--legacy-layout-sampling", action="store_true", help="复现实验时沿用不限制总价的藏品组合")
    parser.add_argument("--sample-training-boxes", action="store_true", help="按本场次总价分布生成训练盲盒")
    parser.add_argument("--training-snapshot", type=Path, help="本次训练录像的固定清单")
    parser.add_argument("--validation-snapshot", type=Path, help="本次留出录像的固定清单")
    parser.add_argument("--royal-scenarios", action="store_true", help="加入随机组合的富豪场训练盘面，另做跨盘面检验")
    parser.add_argument("--royal-recorded-rush", action="store_true", help="富豪场随机盘面从实录抽取对手抢拍时段")
    parser.add_argument("--clue-reference", type=Path, help="富豪场随机情景可借用其他场次的真实线索规则")
    parser.add_argument("--stress-opponents", action="store_true", help="自博弈各用四分之一对局加入0至3名激进对手")
    parser.add_argument("--timed-auction", action="store_true", help="按实盘倒计时模拟常规自博弈")
    parser.add_argument("--recorded-clue-competition", action="store_true", help="从真机录像抽取对手的线索竞价预算")
    parser.add_argument("--observed-clue-own-actions", action="store_true",
                        help="线索训练只将已实际提交的本人操作作为历史输入")
    parser.add_argument("--recombine-auction-panels", action="store_true", help="使用同屏核实的竞价卡频数重新搭配三张牌")
    parser.add_argument("--seat-roles", type=Path, help="从录像恢复同桌公开角色组合，用于部分训练局")
    parser.add_argument("--episodes", type=int, default=1800)
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--seed", type=int, default=3091)
    args = parser.parse_args()
    if bool(args.data) == bool(args.dataset):
        parser.error("请选择 --data 或 --dataset")
    if args.dataset and not args.room_prices:
        parser.error("--dataset 需要对应的 --room-prices")
    if args.data and not args.audit:
        parser.error("本地录像训练需要 --audit")
    if args.evaluation_workers is None:
        large_role_review = args.compare_roles and args.repeat >= 80
        args.evaluation_workers = 4 if large_role_review and (cpu_count() or 1) >= 8 else 1
    if args.evaluation_workers < 1:
        parser.error("评估进程数须为正整数")
    if args.evaluation_workers > 1:
        print(f"留出评估最多使用 {args.evaluation_workers} 个 CPU 进程", flush=True)
    observed_roles = json.loads(args.seat_roles.read_text(encoding="utf-8"))["席位角色"] if args.seat_roles else {}
    if args.clue_paired_episodes is None:
        args.clue_paired_episodes = args.episodes//4 if args.skills_and_clue_purchases else 0
    if args.initial_model and (args.audit_model or args.initial_model.resolve() == args.model.resolve()):
        parser.error("续训须指定独立的模型输出路径")
    if args.transfer_room and (not args.room_prices or not args.initial_model):
        parser.error("跨场训练需要场次规则和来源模型")
    if args.sample_training_boxes and not args.room_prices:
        parser.error("按场次分布生成训练盲盒需要实测场次规则")
    if bool(args.training_snapshot) != bool(args.validation_snapshot):
        parser.error("训练和留出录像须同时指定")
    if args.training_snapshot and not args.room_prices:
        parser.error("固定录像划分需要指定实测场次规则")
    if (args.royal_scenarios and not args.room_prices) or (args.clue_reference and not args.royal_scenarios):
        parser.error("富豪场随机情景需要实测规则，线索参考只用于随机情景")
    if args.royal_recorded_rush and not (args.royal_scenarios and args.maximize_profit):
        parser.error("富豪场抢拍校准须启用随机盘面和平均净收益模式")
    if args.compare_roles and not args.room_prices:
        parser.error("角色捡漏对照须提供对应场次的实测规则")
    if args.bargain_cap is not None and args.bargain_cap <= 0:
        parser.error("捡漏报价上限须为正数")
    if args.maximize_profit and (not args.room_prices or args.bargain_cap is not None or args.below_recorded_box):
        parser.error("平均净收益模式需要实测场次，并排除捡漏报价条件")
    if args.single_game_rank and (not args.maximize_profit or not args.skills_and_clue_purchases
                                  or args.audit_model or not args.validation_snapshot):
        parser.error("冲榜续训须指定富豪场规则和独立留出录像")
    if args.skills_and_clue_purchases and (not args.room_prices or args.bargain_cap is None and not args.maximize_profit):
        parser.error("角色与付费线索训练需要实测场次和最终竞拍策略")
    if args.below_recorded_box and (not args.room_prices or args.bargain_cap is None):
        parser.error("历史盒值限价需要实测场次和捡漏报价上限")
    if args.bargain_paired_episodes < 0 or (args.bargain_paired_episodes and args.bargain_cap is None and not args.maximize_profit):
        parser.error("出价配对训练需要最终竞拍策略和正数局数")
    if args.clue_paired_episodes < 0 or (args.clue_paired_episodes and not args.skills_and_clue_purchases):
        parser.error("线索配对训练需要启用角色和付费线索")
    if (not args.audit_model and args.episodes < 24) or args.repeat < 4:
        parser.error("至少训练 24 局，且每个留出盘面至少测试 4 次")
    if not args.room_prices and len(args.data) != 1:
        parser.error("多个录像目录请指定 --room-prices")
    if args.recorded_clue_competition and not args.room_prices:
        parser.error("真人线索竞价预算需要对应场次的真机录像")
    if args.recombine_auction_panels and not args.room_prices:
        parser.error("重组竞价牌需要对应场次的实测规则和同屏录像")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = Random(args.seed)
    bounds = None if args.legacy_layout_sampling or args.audit_model else BOX_BOUNDS
    room_info = None
    verified_rounds = []
    last_role = None
    box_floor, entry_fee = None, 0
    if args.room_prices:
        scale = (torch.load(args.initial_model, map_location="cpu", weights_only=True).get("coin_scale")
                 if args.initial_model else None)
        split = {key:set(json.loads(path.read_text(encoding="utf-8"))) for key,path in (
            ("training_ids", args.training_snapshot), ("validation_ids", args.validation_snapshot)) if path is not None}
        make_match, training_boards, test, encoder, room_info = recorded_room_context(
            args.data, args.room_prices, args.audit, read_card_stars=args.compare_roles or args.skills_and_clue_purchases,
            coin_scale=scale, empirical_mean=args.maximize_profit, sample_training_boxes=args.sample_training_boxes,
            seat_roles=observed_roles, royal_scenarios=args.royal_scenarios, clue_reference=args.clue_reference,
            purchase_wait_sampling=args.maximize_profit, recombine_auction_panels=args.recombine_auction_panels,
            dataset=args.dataset, **split)
        if args.bargain_cap is not None or args.maximize_profit:
            entry_fee = room_info["入场费"]
            if args.dataset:
                verified_rounds = [sample.id for sample in (*training_boards, *test)]
                if args.below_recorded_box:
                    box_floor = min(sample.value for sample in training_boards)
            else:
                from mumu_elite_rollout import lowest_verified_box, verified_room_rounds

                receipts = verified_room_rounds(tuple(args.data), room_info["场次"])
                verified_rounds = [round_.key for round_ in receipts]
                last_role = next((row.summary["lobby_role"] for row in reversed(receipts)
                                  if row.summary.get("lobby_role")), None)
                if args.below_recorded_box:
                    box_floor = lowest_verified_box(tuple(args.data))
                    if box_floor is None:
                        parser.error("真机录像中缺少已复核的盒值")
        bounds = None
    else:
        make_match, training_boards, test, encoder = match_context(args.data[0], args.audit, args.additional_audit,
                                                                  synthetic_bounds=bounds)
    if args.timed_auction:
        make_match = with_final_timing(make_match)
    if args.observed_clue_own_actions:
        base_make = make_match

        def make_match(*args, **kwargs):
            world = base_make(*args, **kwargs)
            if world is not None:
                world.observed_clue_own_actions = True
            return world
    if args.audit_model:
        report = audit_model(args, make_match, test, encoder, room_info)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        for name, rows in report["结果"].items():
            print(name, {policy: score["平均净增量"] for policy, score in rows.items()}, flush=True)
        return

    if not training_boards:
        raise ValueError("没有可用于生成训练盲盒的已核对盘面")
    example = make_match(training_boards[0], args.seed)
    role_pool = ()
    if args.skills_and_clue_purchases:
        from mumu_role_learning import RoleEncoder, expand_checkpoint
        from mumu_role_strategy_eval import ROLES

        encoder = RoleEncoder(encoder.categories, coin_scale=encoder.coin_scale)
        role_pool = tuple(skills for name, skills in ROLES.items() if name != "通用角色"
                          and (not skills.high_star_deck or len(example.decks.private_high) >= 3))
    inputs = []
    example.run((lambda view: inputs.append(view) or PASS,)*SEATS)
    features = len(encoder(inputs[0]))
    room = room_info["场次"] if room_info else "大众场"
    if args.single_game_rank and room != "富豪场":
        parser.error("单局收益冲榜模式仅适用于富豪场")
    calibrate_rush = room == "新贵场" or (room == "富豪场" and args.royal_recorded_rush)
    rush_patterns = (tuple(pattern for sample in training_boards if (pattern := rush_pattern(sample)) is not False)
                     if calibrate_rush and args.maximize_profit else ())
    if args.royal_recorded_rush and not rush_patterns:
        parser.error("富豪场抢拍校准缺少可以判断抢拍阶段的训练录像")
    source_room = args.transfer_room or room
    if args.initial_model and role_pool:
        model, _, _ = expand_checkpoint(args.initial_model, encoder, inputs[0], room=source_room)
    else:
        model = load_weights(args.initial_model, encoder, source_room, features) if args.initial_model else value_network(features)
    initial_weights = weight_arrays(model) if args.initial_model else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0007)
    replay = deque(maxlen=48_000)
    counts = Counter()
    role_counts = Counter()
    paid_purchases = Counter()
    totals = []
    coin_scale = encoder.coin_scale
    display_actions = (ACTIONS[:-2] + (f"最低价加{room_info['最小加价']:,}", f"最低价加{room_info['大额加价']:,}")
                       if room_info else ACTIONS)
    clue_limit = max((sample.ordinary_price or 1600 for sample in training_boards), default=1600) if room_info else 1600
    clue_windows = recorded_clue_competition(training_boards) if args.recorded_clue_competition else None
    if clue_windows is not None and not any(clue_windows.values()):
        parser.error("训练录像没有完整的三条线索竞价窗口")

    def agent_policy(seed, epsilon, weights, clue_weights=None, *, aggression=None, rush_window=None):
        if args.bargain_cap is not None or args.maximize_profit:
            return BargainValuePolicy(encoder, Random(seed), epsilon, weights, args.bargain_cap,
                                      allow_paid_clues=args.skills_and_clue_purchases, allow_clue_auction=args.skills_and_clue_purchases,
                                      allow_rush=args.maximize_profit and (not rush_patterns or rush_window is not None),
                                      box_floor=box_floor, entry_fee=entry_fee, clue_weights=clue_weights,
                                      aggression=aggression, rush_window=rush_window)
        return ValuePolicy(encoder, Random(seed), epsilon, weights, aggression=aggression)

    def optimize():
        train_rows = rng.sample(replay, min(256, len(replay)))
        x, a, target = zip(*train_rows, strict=True)
        values = model(torch.from_numpy(np.stack(x))).gather(1, torch.tensor(a)[:, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(values, torch.tensor(target, dtype=torch.float32))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    weights = weight_arrays(model)
    styles_seen = Counter()
    stress_groups, stress_styles, stress_jumps, stress_rushes = Counter(), Counter(), Counter(), Counter()
    training_rushes = Counter()
    simulated_layouts, simulated_boxes = set(), set()
    simulated_grades, simulated_wallets = Counter(), Counter()
    observed_roster_draws = 0
    bonus_seats = 0
    if args.stress_opponents:
        from mumu_auction_opponent_styles import extreme_assignments, extreme_opponent

    for episode in range(args.episodes):
        seed = rng.getrandbits(64)
        profile = rng.choice(training_boards)
        world = make_match(profile, seed, stress_board=seed % 8 == 1) if args.royal_scenarios else make_match(profile, seed)
        if role_pool:
            roster = observed_roles.get(profile.id)
            roles = sampled_seat_roles(role_pool, roster, seed, 7291)
            observed_roster_draws += bool(roster and len(roster) == SEATS and seed & 1)
            world = world.replay(roles=roles)
            role_counts.update(role.name for role in roles)
        totals.append(world.board.total)
        if args.royal_scenarios and seed % 8:
            simulated_layouts.add(hash(tuple(sorted(slot.rectangle for slot in world.board.slots))))
            simulated_boxes.add(hash(world.board))
            simulated_grades.update(item.rarity for item in world.board.items)
            simulated_wallets.update(world.wallets)
        epsilon = max(.13, .62*(1-episode/args.episodes))
        styles = seat_aggressions(seed)
        styles_seen.update(style.level for style in styles)
        stress_count = episode % SEATS if args.stress_opponents else 0
        scripted_rivals = bool(stress_count or episode % 2)
        rush_plan = None if scripted_rivals else sample_recorded_rush(rush_patterns, range(SEATS), seed)
        agents = [agent_policy(seed ^ (seat+100), epsilon, weights, aggression=style,
                               rush_window=rush_plan[1] if rush_plan and seat == rush_plan[0] else None)
                  for seat, style in enumerate(styles)]
        if args.stress_opponents:
            world.final_timing = (30., 5., .75)
        if scripted_rivals:
            focus = rng.randrange(SEATS)
            policies = [agent if seat == focus else styled_rule(styles[seat], coin_scale,
                                                                 trade=bool(seat % 2), clue_limit=clue_limit)
                        for seat, agent in enumerate(agents)]
            if stress_count:
                assigned = extreme_assignments(seed, [seat for seat in range(SEATS) if seat != focus], stress_count)
                stress_styles.update(assigned.values())
                for seat, archetype in assigned.items():
                    policies[seat] = extreme_opponent(policies[seat], archetype, seed, seat, focus)
            policies = apply_clue_competition(world, tuple(policies), focus, clue_windows, seed)
            policies = add_recorded_rush(policies, focus, rush_patterns, seed)
        else:
            policies = agents
        result = world.run(tuple(policies))
        if rush_patterns:
            rush = next((event for event in result.actions if event.action == RUSH), None)
            training_rushes[f"第{rush.round}轮{PHASES[rush.phase]}" if rush else "不抢拍"] += 1
        if args.stress_opponents:
            stress_groups[stress_count] += 1
            stress_jumps[stress_count] += any(event.action >= FINAL+2 for event in result.actions)
            stress_rushes[stress_count] += any(event.action == RUSH for event in result.actions)
        if role_pool:
            paid_purchases.update(world.roles[event.seat].name for event in result.actions
                                  if event.phase == 0 and 1 <= event.action <= 3 and event.price > 0)
        for agent, style, profit in zip(agents, styles, result.profit, strict=True):
            score = single_game_score(profit, args.single_game_rank)
            bonus_seats += score != profit
            target = style.loss_adjusted_profit(score)/(STEP*coin_scale)
            replay.extend((x, a, target) for x, a in agent.trajectory)
            counts.update(display_actions[a] for _, a in agent.trajectory)
        if (episode+1) % 12 == 0 and replay:
            for _ in range(9):
                optimize()
            weights = weight_arrays(model)
        if (episode+1) % 300 == 0 or episode+1 == args.episodes:
            print(f"CPU 已完成 {episode+1}/{args.episodes} 局", flush=True)
    paired = (train_bargain_pairs(model,encoder,make_match,training_boards,args.bargain_paired_episodes,
                                 rng,agent_policy,role_pool,clue_limit,
                                 stress=args.stress_opponents, role_rosters=observed_roles,
                                 rush_patterns=rush_patterns, clue_windows=clue_windows,
                                 single_game_rank=args.single_game_rank)
              if args.bargain_paired_episodes else None)
    weights = weight_arrays(model)
    def rivals(seed):
        return tuple(styled_rule(style, coin_scale, trade=style.level >= 50, clue_limit=clue_limit)
                     for style in seat_aggressions(seed, SEATS-1))

    baseline = fixed_policy(round(40_000*coin_scale), trade=True, clue_limit=clue_limit)
    prior_clue = checkpoint_clue_model(torch.load(args.initial_model, map_location="cpu", weights_only=True)) if args.initial_model else None
    clue_model, clue_report = prior_clue, None
    if args.clue_paired_episodes:
        prior_clue_weights = weight_arrays(prior_clue) if prior_clue is not None else None
        fitted, clue_report = train_clue_pairs(encoder, make_match, training_boards, args.clue_paired_episodes, rng,
                                            lambda seed, **kw:agent_policy(seed, 0, weights, prior_clue_weights, **kw),
                                            role_pool, clue_limit, role_rosters=observed_roles, rush_patterns=rush_patterns,
                                            clue_windows=clue_windows, single_game_rank=args.single_game_rank)
        if fitted is not None and args.single_game_rank:
            clue_model = fitted
            clue_report["采用"] = "本次冲榜配对"
        elif fitted is not None:
            roles = tuple(role for role in dict.fromkeys((ROLES["佩洛伊斯"], ROLES.get(last_role))) if role in role_pool)
            clue_model, selection = select_clue_model(make_match, test, args.repeat, rivals, roles,
                                                      agent_policy, weights, prior_clue, fitted, clue_windows=clue_windows)
            clue_report.update(selection)
    clue_weights = weight_arrays(clue_model) if clue_model is not None else None
    from mumu_live_policy import LIVE_PROFIT_AGGRESSION

    policy_name = "续训模型" if initial_weights else "模型"
    policies = {policy_name:lambda seed: agent_policy(seed, 0, weights, clue_weights, aggression=LIVE_PROFIT_AGGRESSION)}
    if initial_weights:
        prior_clue_weights = weight_arrays(prior_clue) if prior_clue is not None else None
        policies["原模型"] = lambda seed: agent_policy(seed, 0, initial_weights, prior_clue_weights,
                                                        aggression=LIVE_PROFIT_AGGRESSION)
    levels = (25, 50, 55, 75)
    for level in levels:
        policies[f"激进度{level}"] = lambda seed, style=Aggression(level): agent_policy(
            seed, 0, weights, clue_weights, aggression=style)
    held_role = None
    if role_pool:
        held_role = (ROLES.get(last_role) if args.single_game_rank else None) or ROLES["佩洛伊斯"]
    held_roles = dict.fromkeys(policies, held_role) if held_role else None
    comparisons = {f"激进度{level}":{f"相对{LIVE_PROFIT_AGGRESSION.level}档":policy_name} for level in levels}
    if initial_weights:
        comparisons[policy_name] = {"相对同盘面的原模型":"原模型"}
    torch.save({"schema":2 if role_pool else 1, "features":features, "actions":ACTIONS, "categories":tuple(encoder.categories),
                **({"roles":tuple(ROLES)} if role_pool else {}),
                "room": room,
                "coin_scale": coin_scale,
                "clue_auctions_trained":args.skills_and_clue_purchases,
                **({"clue_value_state":clue_model.state_dict()} if clue_model is not None else {}),
                **({"clue_value_phases":clue_model.clue_phases} if getattr(clue_model, "clue_phases", ()) else {}),
                "bargain_cap":args.bargain_cap,
                "maximize_profit":args.maximize_profit,
                "heterogeneous_aggression":True,
                "stress_opponents":args.stress_opponents,
                "timed_auction":args.timed_auction,
                "synthetic_box_bounds":bounds,
                "training_box_sampling":args.sample_training_boxes,
                "recorded_clue_competition":args.recorded_clue_competition,
                "observed_clue_own_actions":args.observed_clue_own_actions,
                **({"single_game_rank_bonus":{"floor":SINGLE_GAME_BONUS_FLOOR,"multiplier":2}}
                   if args.single_game_rank else {}),
                "state":model.state_dict()}, args.model)
    outcomes = evaluate(make_match, test, policies, args.repeat, rivals=rivals, baseline=baseline, roles=held_roles,
                        action_names=display_actions, comparisons=comparisons, rush_patterns=rush_patterns,
                        clue_windows=clue_windows, workers=args.evaluation_workers, single_game_rank=args.single_game_rank)
    outcome = outcomes[policy_name]
    report = {"角色":"按席位分配真实技能" if role_pool else "通用角色，无专有技能",
              "线索操作历史":"仅使用实际提交" if args.observed_clue_own_actions else "包含模拟等待",
              "训练局数":args.episodes, "训练盘面数":len(training_boards), "评估进程数上限":args.evaluation_workers,
              "模拟总价范围":bounds, "模拟总价":simulated_totals(totals, bounds),
              "共享模型":"两层感知机，带合法动作掩码，以各席整局净收益拟合动作价值",
              "训练动作":dict(counts), "留出比较":outcome,
              "激进度":{"抽样":"每局四席从0到100随机抽取四个不同档位",
                       "各档参训席次":dict(sorted(styles_seen.items())),
                       "同场配对验证":{str(LIVE_PROFIT_AGGRESSION.level):outcome,
                                    **{str(level):outcomes[f"激进度{level}"] for level in levels}}},
              "近似":["线索抽牌权重来自训练录像中能解析的候选，四席分别抽取，允许巧合抽到同名线索",
                       "轮内依次决策，用轮流等待近似实际倒计时及抢拍时序",
                       "提前竞拍只切换阶段并给私人奖励，终拍从零报价开始；抢拍方次数和奖励线索池暂用现有假设",
                       ("随机富豪场盘面的四席各自抽取初始余额，实盘布局重建时使用相同初始余额"
                        if args.royal_scenarios else "四席使用相同初始余额"),
                       "实盘留出总价来自结算，具体藏品从可行图鉴组合抽取"]}
    if args.single_game_rank:
        report["单局冲榜得分"] = {"净收益门槛":SINGLE_GAME_BONUS_FLOOR, "达到门槛整笔乘数":2,
                                  "奖励应用到席位数":bonus_seats, "独立验收角色":held_role.name,
                                  "说明":"只变更机器人得分。保留原来的亏损调整，另外按原价记录硬币净收益。",
                                  "现用模型同盘对照":outcomes.get("原模型")}
    if args.stress_opponents:
        report["激进对手压力训练"] = {"对手人数分组":dict(stress_groups), "行为席次":dict(stress_styles),
                                      "提前竞拍局":dict(stress_rushes), "终拍大幅跳价局":dict(stress_jumps)}
    else:
        report["训练对手"] = "常规策略组合和自博弈，人工极端行为用于独立压力复核"
    if args.timed_auction:
        report["终拍时钟"] = {"起始秒数":30, "晚到报价后至少剩余秒数":5, "每席动作时间步长秒":.75,
                               "应用范围":"自博弈、出价与弃权配对、线索配对和留出验证"}
    if clue_windows is not None:
        report["录像线索竞价预算"] = {"按回合拟合窗口数":{turn:len(windows) for turn, windows in clue_windows.items()},
                                     "应用范围":"规则对手训练、出价配对、付费线索配对及留出对照"}
    if rush_patterns:
        report[f"{room}抢拍训练"] = {
            "录像先验":dict(Counter("不抢拍" if pattern is None else f"第{pattern[0]}轮{PHASES[pattern[1]]}"
                                for pattern in rush_patterns)),
            "模拟实际":dict(training_rushes),
            "说明":"与规则对手配对时按录像抽取对手抢拍，学习席保留选购和终拍动作。四席自博弈按录像抽一轮次和一席，由该席自己判断是否抢拍。",
        }
    if args.royal_scenarios:
        from mumu_royal_sampling import RoyalBoardSampler

        validation_rng = Random(30899160)
        held_seeds = [validation_rng.getrandbits(64) for _ in range(256)]

        def make_held(scenario_seed, seed, *, recorded=False):
            return make_match(training_boards[0], seed, scenario_seed=scenario_seed)

        def make_stress_held(scenario_seed, seed, *, recorded=False):
            return make_match(training_boards[0], seed, scenario_seed=scenario_seed, stress_board=True)

        held_policies = {name: policies[name] for name in (policy_name, "原模型") if name in policies}
        scenarios = {label: evaluate(generate, held_seeds, held_policies, 4, seed_base=839447,
                                     rivals=rivals, baseline=baseline, roles=held_roles, action_names=display_actions,
                                     comparisons=comparisons, rush_patterns=rush_patterns)
                     for label, generate in (("按实盘组合生成", make_held), ("宽范围压力盘面", make_stress_held))}
        report["富豪场随机情景"] = {
            "不同训练布局": len(simulated_layouts), "不同训练盲盒": len(simulated_boxes),
            "生成藏品品质数量": dict(simulated_grades), "不同初始余额": len(simulated_wallets),
            "余额范围": [min(simulated_wallets), max(simulated_wallets)],
            "训练来源": "1/8实盘布局重建，6/8按实盘形状与品质组合生成，1/8宽范围压力盘面",
            "压力盘面目标值相对场次推荐": RoyalBoardSampler.value_bands,
            "牌库参考": args.clue_reference.name if args.clue_reference else None,
            "各组验证盘面": len(held_seeds), "盘面验证": scenarios}
    if observed_roles:
        report["有公开角色标签的训练盘面"] = sum(p.id in observed_roles for p in training_boards)
        report["使用真实阵容的自博弈局数"] = observed_roster_draws
    if room_info:
        report["场次规则"] = room_info
    if args.bargain_cap is not None or args.maximize_profit:
        report["捡漏训练上限"] = args.bargain_cap
        report["平均净收益目标"] = args.maximize_profit
        report["历史最低盒值限制"] = box_floor
        report[f"训练时已核实的{room}真机局"] = verified_rounds
    if role_pool:
        report["角色参训席次"] = dict(role_counts)
        report["各角色自选付费次数"] = dict(paid_purchases)
        report["允许跳过付费线索"] = True
    if paired is not None:
        report["出价与弃权配对训练"] = paired
    if clue_report is not None:
        report["线索付费与等待配对训练"] = clue_report
    if args.initial_model:
        report["续训起点"] = {"模型":args.initial_model.name, "来源场次":source_room,
                           "SHA256":sha256(args.initial_model.read_bytes()).hexdigest(),
                           "同盘面原模型":outcomes["原模型"]}
    if args.compare_roles:
        report["角色对照"] = compare_roles(make_match, test, encoder, weights, args.repeat, rivals,
                                           cap=args.bargain_cap if args.maximize_profit else args.bargain_cap or 2_000_000,
                                           allow_paid=args.skills_and_clue_purchases,
                                           box_floor=box_floor, entry_fee=entry_fee, clue_weights=clue_weights,
                                           clue_windows=clue_windows, workers=args.evaluation_workers,
                                           single_game_rank=args.single_game_rank)
        if args.skills_and_clue_purchases and not args.single_game_rank:
            report["实盘限制下角色对照"] = compare_roles(make_match, test, encoder, weights, args.repeat, rivals,
                                                        cap=args.bargain_cap, allow_paid=False,
                                                        box_floor=box_floor, entry_fee=entry_fee, clue_windows=clue_windows,
                                                        workers=args.evaluation_workers)
            roles_tested = report["实盘限制下角色对照"]["结果"]
            best_role = max(roles_tested, key=lambda name:roles_tested[name]["模型平均净收益"])
            report["同盘面投入比较"] = {role:compare_spending(make_match, test, encoder, weights, args.repeat, rivals, role,
                                                        cap=args.bargain_cap, box_floor=box_floor, entry_fee=entry_fee,
                                                        auctions=True, clue_weights=clue_weights, clue_windows=clue_windows,
                                                        workers=args.evaluation_workers)
                                     for role in dict.fromkeys(("佩洛伊斯", best_role))}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(outcome, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
