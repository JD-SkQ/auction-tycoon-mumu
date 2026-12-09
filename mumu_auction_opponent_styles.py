"""Reproducible stress opponents, described by visible behavior."""

from dataclasses import dataclass
from random import Random


EXTREME_STYLES = ("抢拍后停手", "突然跳价", "反复抬价", "诱导跟价后停手", "临近结束才回头", "专盯一个席位")


def auction_content(rule):
    if rule.full_artwork:
        return "完整藏品图案"
    if rule.reveals == ("轮廓",):
        return "仅轮廓"
    if "品质" in rule.reveals or "品类" in rule.reveals:
        return "揭示品质或品类"
    return "数值线索" if rule.metric else "其他线索"


def readable_clue_windows(samples):
    for sample in samples:
        for round_ in range(1, 5):
            lots = sorted((lot for lot in sample.clue_lots if lot.round == round_), key=lambda lot: lot.slot)
            if [lot.slot for lot in lots] != [1, 2, 3] or any(lot.rival_bids_by_seat is None for lot in lots):
                continue
            caps = tuple(tuple(lot.rival_bids_by_seat[seat]//lot.opening for lot in lots) for seat in range(3))
            yield round_, lots, caps


@dataclass(frozen=True)
class TimedClueCaps:
    limits: tuple[int, ...]
    changes: tuple[tuple[tuple[float, int], ...], ...]

    def at(self, elapsed: float) -> tuple[int, ...]:
        return tuple(next((limit for when, limit in reversed(slot) if when <= elapsed), 0) for slot in self.changes)


def recorded_clue_competition(samples, *, preserve_timing=False):
    """Collect the three rival bid limits together from each readable auction window."""
    by_round = {round_: [] for round_ in range(1, 5)}
    for round_, lots, caps in readable_clue_windows(samples):
        if not preserve_timing:
            by_round[round_].append(caps)
            continue
        seats = []
        for seat, row in enumerate(caps):
            changes = []
            for lot, limit in zip(lots, row, strict=True):
                times = lot.rival_bid_timing[seat] if lot.rival_bid_timing is not None else ()
                if times and times[-1][1] == limit * lot.opening:
                    changes.append(tuple((when, amount//lot.opening) for when, amount in times))
                else:
                    changes.append(((0., limit),) if limit else ())
            seats.append(TimedClueCaps(row, tuple(changes)))
        by_round[round_].append(tuple(seats))
    return by_round


def recorded_content_competition(samples):
    by_round = {round_: {} for round_ in range(1, 5)}
    for round_, lots, caps in readable_clue_windows(samples):
        if any(lot.panel_rule is None for lot in lots):
            continue
        kinds = [auction_content(lot.panel_rule) for lot in lots]
        order = sorted(range(3), key=lambda slot: (kinds[slot], lots[slot].opening))
        group = tuple(kinds[slot] for slot in order)
        by_round[round_].setdefault(group, []).append(tuple(tuple(row[slot] for slot in order) for row in caps))
    return by_round


def content_matched_caps(cards, windows, rng):
    kinds = [auction_content(card.rule) for card, _ in cards]
    order = sorted(range(len(cards)), key=lambda slot: (kinds[slot], cards[slot][0].price))
    candidates = windows.get(tuple(kinds[slot] for slot in order))
    if not candidates:
        return None
    caps = rng.choice(candidates)
    positions = {slot: index for index, slot in enumerate(order)}
    return tuple(tuple(row[positions[slot]] for slot in range(len(cards))) for row in caps)


def prepare_clue_competition(world, windows, focus, seed, *, highest_cap_multiplier=1., content_windows=None):
    count = len(world.players)
    seats = [seat for seat in range(count) if seat != focus]
    rng = Random(seed ^ 0x5A240)
    draw = {}
    for round_, options in windows.items():
        if options:
            matched = content_matched_caps(world.auction[round_-1], content_windows.get(round_, {}), rng) if content_windows else None
            caps = matched if matched is not None else rng.choice(options)
            if highest_cap_multiplier != 1.:
                seat, slot = max(((seat, slot) for seat, row in enumerate(caps) for slot in range(len(row))),
                                 key=lambda position: caps[position[0]][position[1]])
                caps = tuple(tuple(round(cap * highest_cap_multiplier) if (rival, card) == (seat, slot) else cap
                                   for card, cap in enumerate(row)) for rival, row in enumerate(caps))
            draw[round_] = dict(zip(rng.sample(seats, len(seats)), caps, strict=True))
            limits = (row.limits if isinstance(row, TimedClueCaps) else row for row in caps)
            max_steps_by_card = [max(card) for card in zip(*limits, strict=True)]
            world.clue_auction_turns[round_] = max(6*count, count*(1+sum(max_steps_by_card)))
    return draw


def recorded_clue_bid(view, caps):
    """Bid in game increments up to the sampled limit for each displayed clue."""
    if isinstance(caps, TimedClueCaps):
        caps = caps.at(view.clue_seconds_elapsed or 0.)
    candidates = []
    for slot, card in enumerate(view.cards):
        cap = caps[slot]
        action = 4+slot
        price = view.legal_prices.get(action)
        if price is not None and price <= cap*card.price:
            candidates.append((cap-price//card.price, -price, -action))
    return -max(candidates)[2] if candidates else 0


def apply_clue_competition(world, policies, focus, windows, seed):
    if not windows:
        return policies
    caps = prepare_clue_competition(world, windows, focus, seed)

    def rival(policy, seat):
        def choose(view):
            if view.phase == 2 and view.round in caps:
                return recorded_clue_bid(view, caps[view.round][seat])
            return policy(view)
        return choose

    return tuple(policy if seat == focus else rival(policy, seat) for seat, policy in enumerate(policies))


def extreme_assignments(seed, seats, count):
    rng = Random(seed ^ 0x9210)
    order = rng.sample(seats, len(seats))
    styles = rng.sample(EXTREME_STYLES, len(seats))
    return dict(zip(order[:count], styles[:count], strict=True))


def extreme_opponent(base, mode, seed, seat, focus):
    from mumu_generic_selfplay import FINAL, PASS, RUSH, SEATS

    rng = Random(seed ^ ((seat+1)*0x1931))
    stops_after = rng.choice((1, 1, 2))
    marked = rng.choice([other for other in range(SEATS) if other != seat])
    rush_position = rng.choice((2, 2, 3)), rng.choice((0, 0, 1, 2))

    def choose(view):
        if view.phase != 3:
            if mode == "抢拍后停手" and (view.round, view.phase) == rush_position and RUSH in view.legal_prices:
                return RUSH
            return base(view)
        clock = view.timer_seconds or 0.
        if clock <= 1 or mode == "抢拍后停手":
            return PASS
        bids = sum(event.action >= FINAL for event in view.own_actions)
        highest = max((action for action in view.legal_prices if action >= FINAL), default=PASS)
        if mode == "突然跳价":
            return highest if not bids and clock <= 6 else PASS
        if mode == "反复抬价":
            ready = (view.seconds_since_offer or 1.) >= .75
            return highest if ready and (view.leader is not None or clock <= 10) else PASS
        if mode == "诱导跟价后停手":
            if bids >= stops_after or view.leader is None:
                return PASS
            return highest if view.leader == focus else base(view)
        if mode == "临近结束才回头":
            return highest if view.leader is not None and clock <= 3.5 and bids < 2 else PASS
        return highest if view.leader == marked and bids < 3 else PASS

    return choose
