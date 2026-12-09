"""Recover auction card positions and receipts from earlier observations."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from mumu_clue_sim import ClueRule


AUCTION_SUBMIT = "已提交线索竞价"
AUCTION_WON = "线索竞价成交已核实"
AUCTION_CLEARED = {"线索竞价未核实成交", "线索竞价被拒绝，已关闭提示", "线索报价已被超过",
                   "线索竞价回执金额变化", "线索竞价实际支出高于已核对报价"}


def auction_answer_card(row: dict, *, turn: int, price: int, previous_spent: int, rule: ClueRule) -> dict | None:
    if row.get("round") != turn or row.get("this_round_spent") != previous_spent + price:
        return None
    matches = [card for card in row.get("clues", ()) if ClueRule.read(card["clue"]) == rule
               and any(bid.get("seat") == "1P" and bid.get("amount") == price for bid in card.get("visible_bids", ()))]
    return matches[0] if len(matches) == 1 else None


@dataclass
class ArchivedAuction:
    turn: int
    slot: int
    price: int
    spent: int
    rule: ClueRule
    submitted_at: float
    answers: dict = field(default_factory=dict)

    @classmethod
    def submitted(cls, row: dict, order: dict) -> "ArchivedAuction | None":
        turn, slot, price = (order.get(field) for field in ("turn", "slot", "price"))
        spent, when = row.get("this_round_spent"), row.get("seconds")
        if (row.get("phase") != "线索拍卖" or row.get("round") != turn or turn not in (1, 2, 3, 4)
                or slot not in (1, 2, 3) or type(price) is not int or price <= 0 or type(spent) is not int
                or spent < 0 or type(when) not in (int, float)):
            return None
        card = next((card for card in row.get("clues", ()) if card.get("slot") == slot), {})
        rule = ClueRule.read(card.get("clue") or {})
        if rule is not None:
            return cls(turn, slot, price, spent, rule, when)
        return None

    def matches(self, order: dict) -> bool:
        return (self.turn, self.slot, self.price) == (order.get("turn"), order.get("slot"), order.get("price"))

    def observe(self, row: dict) -> tuple[int, int] | None:
        when = row.get("seconds")
        if row.get("phase") != "线索拍卖" or type(when) not in (int, float) or when <= self.submitted_at:
            return
        card = auction_answer_card(row, turn=self.turn, price=self.price, previous_spent=self.spent, rule=self.rule)
        if card is None:
            return
        clue = card["clue"]
        value = clue.get("value")
        slot = card.get("slot")
        moved = (slot, self.slot) if slot in (1, 2, 3) and slot != self.slot else None
        if self.rule.metric is None or type(value) not in (int, float, str):
            return moved
        video_frame, image = row.get("video_frame"), row.get("image")
        if type(video_frame) is int:
            key = "video", video_frame
        elif image:
            key = "image", image
        else:
            return moved
        self.answers.setdefault(value, {}).setdefault(key, (when, image, video_frame, clue, card.get("slot")))
        return moved

    def award(self, row: dict) -> dict | None:
        if len(self.answers) != 1 or row.get("this_round_spent") != self.spent + self.price:
            return None
        frames = sorted(next(iter(self.answers.values())).values(), key=lambda sample: sample[0])
        when = row.get("seconds")
        if len(frames) < 2 or type(when) not in (int, float):
            return None
        first = frames[0]
        last = next((sample for sample in reversed(frames)
                     if first[0] + .12 <= sample[0] <= when
                     and (not first[1] or sample[1] != first[1])
                     and (type(first[2]) is not int or sample[2] != first[2])), None)
        if last is None:
            return None
        return {"round": self.turn, "slot": self.slot, "evidence": "数值回执", "visible_result": last[3],
                "source": "录像补核", "paid": self.price, "before_spent": self.spent,
                "answer_frames": [{"seconds": at, "image": image, "video_frame": index, "shown_slot": slot}
                                  for at, image, index, _, slot in (first, last)]}


class AuctionReceiptRecovery:
    def __init__(self):
        self.pending: ArchivedAuction | None = None

    def observe(self, row: dict) -> dict:
        order = row.get("model_clue") or {}
        status = order.get("status")
        if row.get("recording_break"):
            self.pending = None
        pending = self.pending
        if status == AUCTION_SUBMIT:
            self.pending = ArchivedAuction.submitted(row, order)
        elif pending is not None and status == AUCTION_WON and pending.matches(order):
            if not row.get("auction_award") and (award := pending.award(row)):
                row = {**row, "auction_award": award}
            self.pending = None
        elif pending is not None and status in AUCTION_CLEARED and pending.matches(order):
            self.pending = None
        elif pending is not None:
            moved = pending.observe(row)
            if moved and not row.get("auction_reordered_slot"):
                row = {**row, "auction_reordered_slot": moved}
        return row


def with_recovered_auction_receipts(events: Iterable[dict]) -> Iterator[dict]:
    """Align cards as observed and attach values after the verified payment."""
    return map(AuctionReceiptRecovery().observe, events)
