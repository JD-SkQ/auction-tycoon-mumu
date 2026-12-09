"""Record public auction UI evidence and optionally play one free-clue research round."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re
from threading import Event
import time
from typing import TYPE_CHECKING, Callable
from weakref import ref

import cv2
import numpy as np

from mumu_artwork import ARTWORK_RECHECK_SECONDS, current_artwork_index, item_texture
from mumu_auction import (
    ACTION_UNAVAILABLE_ACK, BID_REJECT_ACK, COINS_ACK, CONVERSION_NEXT, DEFAULT_ROOT, DEFAULT_SERIAL,
    FINAL_CONFIRM_AMOUNT_IMAGE, FINAL_RANK_ROWS as FINAL_ROWS,
    BidPanel, CachedFinalBids, CachedScreenText, FinalClock, GrayCaptureError, MuMu,
    Round, Screen, ScreenReader, WIDE_BID_AMOUNT_IMAGE,
    Stage, Text,
    bid_number, button_text_is_bright, find_text, read_bid_increments, recognize, same_button,
    same_final_header, same_final_quote, settlement_totals_visible,
)
from mumu_auction_entry import LobbyEntry, concurrent_login_notice
from mumu_auction_sim import FREE_CLUE_LIMIT
from mumu_box_value import (
    CATALOG_PATH, CatalogItem, GRADES, PER_CELL_VALUE, Scope, complete_settlement, match_order, numeric_scope, price_shapes,
    read_catalog, visible_shapes,
)
from mumu_bid_windows import AUCTION_CARD_LABELS, FinalExpiryGuard, clue_auction_openings, clue_bid_slot
from mumu_clue_metric_learning import apply_learned_metric, numeric_checks
from mumu_clue_receipts import auction_answer_card
from mumu_clue_sim import (
    CATEGORIES, BoardClueMemory, ClueRule, RecordedClues, display_text, effect, metric_key, number_value,
    public_clue_reads, public_clue_signature,
)

FINAL_CAPTURE_FPS = 30
FINAL_RECHECK_MAX_NS = 25_000_000

if TYPE_CHECKING:
    from mumu_live_policy import BargainRoundPolicy, RoundPolicy

CLUE_PHASES = {Stage.BUY_CLUES, Stage.PUBLIC_CLUES, Stage.AUCTION_CLUES}
BOARD_PHASES = CLUE_PHASES | {Stage.FINAL}
SETTLEMENT_PHASES = {Stage.SETTLEMENT, Stage.SETTLEMENT_CONVERSION, Stage.SETTLEMENT_COINS}
PLAYED_PHASE_VALUES = {stage.value for stage in BOARD_PHASES | SETTLEMENT_PHASES
                       | {Stage.RUSH_NOTICE, Stage.RUSH, Stage.BID_REJECTED}}
SETTLEMENT_SUCCESSORS = {
    "下一步": {Stage.SETTLEMENT_CONVERSION, Stage.SETTLEMENT_COINS, Stage.LOBBY},
    CONVERSION_NEXT: {Stage.SETTLEMENT_COINS, Stage.LOBBY},
    COINS_ACK: {Stage.LOBBY},
}
BOARD_EFFECT_FIELDS = {
    "轮廓": ("new_outline_cells", "new_outline_links"), "品质": ("new_rarity_labels",),
    "品类": ("new_category_icons",), "藏品图案": ("new_item_artwork",),
}
CARD_Y = (276, 421, 566)
LIVE_BUY_MULTIPLIER = None
LIVE_AUCTION_MULTIPLIER = None
CONTINUE_DELAY = 3.0
CONTINUE_EVIDENCE_DELAY = 1.4
VIDEO_ROOT = Path(__file__).resolve().parent / "对局录像"
COIN_TARGET = 100_000_000
FREE_CLUE_ROLE = "佩洛伊斯"
ROLE_BY_SKILL = {
    "免费线索": FREE_CLUE_ROLE, "高阶线索": "挽昼", "品质全显": "蕾米埃尔",
    "逐级揭示": "星见雅", "线索窃取": "薇薇安", "Z级检测": "卡芙卡",
    "贵重检测": "南宫羽", "收藏揭示": "艾莲", "额外揭示": "赛维里安",
    "品类揭示": "叶瞬光", "额外线索": "菲欧妮", "轮廓透视": "妮可",
}
CATEGORY_HEX = {
    "音像文件": "000180 001f00 003f80 03ffc0 1fffc0 1fffc0 3bffe0 33ffe0 20ffe0 e1fff0 fffff8 fffe38 fffe38 3fc038 7c07fe 3c7fcc 1ffc0c 1ff81e 1f807f 1f0ff8 07ff00 07f000 07f000 030000",
    "收藏纪念": "007000 01f0f0 01f0f0 01c3e0 07ffe0 07ffe0 07ffe0 e7ffe0 e7ffe0 e7ffe0 e7ffe0 e7fffc e7fffc e7fffc e7fff8 e3fff0 e00000 ffffff 3ffffc 3ffffc 07ffe0 07ff80 07ff80 07ffe0",
    "珠宝饰品": "01ff80 00ff00 00ff00 01ff80 03ff80 e3ffcf e3ffcf f9e79f f981be 7c183c 3c183c 7f3cfe 7f81f8 1f83f8 1f83f8 1f87f0 0f87f0 03c3c0 03e7c0 01ff80 007e00 1ffff8 1ffff8 1ffff8",
    "战术装备": "001800 001c00 001c00 003e00 007e00 007e00 1ffffe 1ffff8 0ffff8 0ffff8 0f80f0 0781e0 0781e0 03c1e0 13e3c8 11e388 78e70e 7c7f1f fc7e3f fc7e3f 003c00 001c00 001c00 001800",
    "日用服饰": "07fff0 07fff0 0f00f8 1f0078 1f80f8 7f81fe 7f81fe ffffff ffffff ffffff 7ffffe 7ffffe 0bffe8 09ffe8 03ffe0 03ffe0 03ffe0 03ffe0 03ffe0 03ffe0 03ffe0 01ffc0 03ffc0 03ffc0",
    "工业物资": "003c00 00ff80 00ffc0 07fff8 3ffffc 3ffffc 1ffff8 0ffff0 03ffc0 e03f07 fc3f0f fc001f ffc0ff ffe1ff ffe3ff ffe3ff ffe3ff ffe3ff ffe3ff ffe3ff 3fe3fc 07e3fc 07e3f0 00e3c0",
}
SYMBOLS = {
    name: np.array([[bool(int(row, 16) & (1 << i)) for i in range(24)] for row in data.split()])
    for name, data in CATEGORY_HEX.items()
}
# Positions of the three rows, the board, and badges measured in the 1280x720 UI.


def crop_text(texts: list[Text], x0: int, y0: int, x1: int, y1: int,
              threshold: float = 0.70) -> list[Text]:
    return [t for t in texts if t.confidence >= threshold
            and x0 <= t.x * 1280 <= x1 and y0 <= t.y * 720 <= y1]


def lobby_role(texts: list[Text]) -> str | None:
    roles = {ROLE_BY_SKILL[label] for text in crop_text(texts, 1114, 418, 1267, 519, .78)
             if (label := display_text(text.label)) in ROLE_BY_SKILL}
    return next(iter(roles)) if len(roles) == 1 else None


def free_clue_allowance(role: str | None, requested: int) -> int:
    return min(FREE_CLUE_LIMIT, max(0, requested)) if role == FREE_CLUE_ROLE else 0


def value_at(texts: list[Text], box: tuple[int, int, int, int]) -> int | float | None:
    available = sorted(crop_text(texts, *box), key=lambda t: -t.confidence)
    return next((n for t in available if (n := number_value(t.label)) is not None), None)


def lobby_bankroll(texts: list[Text]) -> dict:
    header = value_at(texts, (978, 25, 1109, 64))
    matching = crop_text(texts, 889, 655, 1008, 698, .86)
    pairs = {
        tuple(map(number_value, match.groups()))
        for item in matching if (match := re.fullmatch(r"([\d,]+)/([\d,]+)", display_text(item.label)))
    }
    bottom, entry = next(iter(pairs)) if len(pairs) == 1 else (None, None)
    wallet = header if (isinstance(header, int) and header == bottom and header >= 0) else None
    net = value_at(texts, (550, 134, 738, 173)) if find_text(texts, "累计净收益", (.43, .14, .57, .21)) else None
    limits = {}
    for name, center in (("大众场", .256), ("新贵场", .50), ("富豪场", .744)):
        if not (find_text(texts, name, (center-.08, .51, center+.08, .59))
                and find_text(texts, "推荐本金", (center-.08, .68, center+.08, .73))):
            continue
        capital = value_at(texts, (round(1280*(center-.07)), 519, round(1280*(center+.09)), 562))
        if isinstance(capital, int) and capital > 0:
            limits[name] = {"recommended": capital, "twice_recommended": 2*capital,
                            "wallet_meets_twice_recommended": wallet >= 2*capital if wallet is not None else None}
    return {
        "wallet": wallet, "shown_entry_fee": entry, "displayed_net_earnings": net, "rooms": limits,
        "wallet_at_goal": wallet >= COIN_TARGET if wallet is not None else None,
        "displayed_net_earnings_at_goal": net >= COIN_TARGET if isinstance(net, int) else None,
    }


def exploration_key(clue: dict) -> str:
    scope = tuple(name for name in ("filter_type", "filter_grade", "filter_cells", "selector", "random_categories")
                  if clue[name] is not None)
    signature = (clue["metric"], clue["reveals"], scope, clue["selector"])
    if grade := clue.get("unresolved_grade"):
        signature += (grade,)
    return json.dumps(signature, ensure_ascii=False) if clue["interpreted"] else clue["text"]


def exploration_priority(clue: dict, known: set[tuple], tested: set[str]) -> int:
    metric = clue["metric"]
    if clue["value"] is not None or clue["bounds"] or (metric and metric_key(clue) in known):
        return 0
    if exploration_key(clue) in tested:
        return 0
    if not clue["interpreted"]:
        return 4 if len(clue["text"]) >= 8 else 0
    if metric or clue["selector"] or clue["random_categories"] or "完整信息" in clue["reveals"]:
        return 3
    revealed = set(clue["reveals"])
    # Prior recordings already show independent rarity labels, category icons,
    # and simple outlines. Combined spatial effects still merit verification.
    if not clue["filter_type"] and not clue["filter_grade"] and revealed in (
        {"轮廓"}, {"品质"}, {"品类"}, {"品质", "品类"},
    ):
        return 0
    return 2


@dataclass
class ClueProbe:
    clue: dict
    time: float
    before: dict
    before_frame: str
    before_image: np.ndarray
    attempts: int = 1
    interface_changed: bool = False
    receipt_seen: bool = False
    receipt_frames: int = 0
    price: int = 0


@dataclass(frozen=True)
class ClueOrder:
    turn: int
    slot: int
    label: str
    price: int
    base: int


def live_clue_buy_multiplier(room: str) -> int | None:
    return 3 if room == "新贵场" else LIVE_BUY_MULTIPLIER


class ClueMarket:
    def __init__(self, room: str):
        self.ordinary = {"大众场": 1000, "新贵场": 3000}.get(room)
        self.buy_multiplier = live_clue_buy_multiplier(room)
        self.ordinary_observed: tuple[int, float] | None = None
        self.opening: dict[tuple[int, int], tuple[str, int, float]] = {}
        self.confirmed_openings: set[tuple[int, int]] = set()
        self.sent: set[ClueOrder] = set()
        self.auction: tuple[ClueOrder, int] | None = None
        self.auction_accepted = False
        self.auction_changed_price: int | None = None
        self.auction_blocked_turns: set[int] = set()
        self.auction_spend_reading: tuple[int, int] | None = None
        self.auction_rule: ClueRule | None = None
        self.auction_answers: dict[int | float | str, dict] = {}
        self.price_mismatch = False

    def submit_auction(self, order: ClueOrder, spent: int, clue: dict | None = None) -> None:
        self.auction = order, spent
        self.auction_accepted = False
        self.auction_changed_price = None
        self.auction_spend_reading = None
        self.auction_rule = ClueRule.read(clue or {})
        self.auction_answers.clear()

    def observe_auction_answer(self, data: dict) -> tuple[int, int] | None:
        if self.auction is None or self.auction_rule is None:
            return
        order, previous_spent = self.auction
        # Results can move the won card to the top, so match its rule and paid bid.
        card = auction_answer_card(data, turn=order.turn, price=order.price, previous_spent=previous_spent,
                                   rule=self.auction_rule)
        if card is None:
            return None
        clue = card["clue"]
        value = clue.get("value")
        if self.auction_rule.metric is not None and type(value) in (int, float, str):
            self.auction_answers.setdefault(value, clue)
        return (card["slot"], order.slot) if card["slot"] != order.slot else None

    def auction_award(self, order: ClueOrder) -> dict | None:
        if len(self.auction_answers) == 1:
            return {"round": order.turn, "slot": order.slot, "evidence": "数值回执",
                    "visible_result": next(iter(self.auction_answers.values()))}
        return None

    def observe(self, data: dict, frame: np.ndarray, now: float) -> tuple[int, int] | None:
        cards = data.get("clues", ())
        turn = data.get("round")
        if type(turn) is not int:
            return
        if data["phase"] == Stage.BUY_CLUES.value and self.ordinary is None:
            prices = Counter(c["displayed_price"] for c in cards if c["button"] == "购买"
                             and type(c["displayed_price"]) is int and c["displayed_price"] > 0)
            if len(prices) == 1 and (price := next(iter(prices))) and prices[price] >= 2:
                earlier = self.ordinary_observed
                if earlier is None or earlier[0] != price:
                    self.ordinary_observed = price, now
                elif now-earlier[1] >= .10:
                    self.ordinary = price
        if data["phase"] != Stage.AUCTION_CLUES.value:
            return
        if moved := self.observe_auction_answer(data):
            return moved
        for card in cards:
            slot, price = card["slot"], card["displayed_price"]
            key = turn, slot
            if key in self.confirmed_openings or card["button"] != "竞价" or type(price) is not int or price <= 0:
                continue
            y = CARD_Y[slot-1]
            badges = cv2.cvtColor(frame[y-49:y-24, 895:1190], cv2.COLOR_BGR2HSV)
            if not card["visible_bids"] and np.count_nonzero((badges[:,:,1] > 100) & (badges[:,:,2] > 150)) < 18:
                reading = card["clue"]["text"], price
                earlier = self.opening.get(key)
                if earlier is None or earlier[:2] != reading:
                    self.opening[key] = *reading, now
                elif now-earlier[2] >= .10:
                    self.confirmed_openings.add(key)

    def offers(self, data: dict, chosen: dict, free_left: int) -> dict[int, ClueOrder]:
        turn, timer = data.get("round"), data.get("timer")
        wallet, spent = data.get("wallet"), data.get("this_round_spent")
        if (self.price_mismatch or type(turn) is not int or type(timer) is not int or timer < 3
                or type(wallet) is not int or type(spent) is not int):
            return {}
        auction = data["phase"] == Stage.AUCTION_CLUES.value
        if self.auction is not None or auction and turn in self.auction_blocked_turns:
            return {}
        if not auction and visible_purchase_slots(data) == 0:
            return {}
        cards = data.get("clues", ())
        if auction and any(bid["seat"] == "1P" for card in cards for bid in card["visible_bids"]):
            return {}
        rush_slots = rush_purchase_slots(data, chosen)
        offers = {}
        for card in cards:
            slot, price, label = card["slot"], card["displayed_price"], card["button"]
            if card.get("button_enabled") is False or type(price) is not int or not 0 <= price <= wallet:
                continue
            key = turn, slot
            if auction and label == "竞价":
                start = self.opening.get(key)
                if key not in self.confirmed_openings or start[0] != card["clue"]["text"]:
                    continue
                base = start[1]
                visible = card["visible_bids"]
                if visible and (not all(type(bid["amount"]) is int for bid in visible)
                                or price != max(bid["amount"] for bid in visible)+base):
                    continue
                if not visible and price != base:
                    continue
            elif not auction and key not in chosen and label == "购买" and self.ordinary:
                base = self.ordinary
            elif not auction and key not in chosen and label == "免费" and price == 0 and (free_left > 0 or rush_slots):
                base = 0
            else:
                continue
            if label == "购买" and (price <= 0 or self.buy_multiplier is not None and price >= self.buy_multiplier*base):
                continue
            order = ClueOrder(turn, slot, label, price, base)
            if order not in self.sent:
                offers[slot+3 if auction else slot] = order
        return offers

    def card_bases(self, data: dict) -> dict[int, int]:
        cards = data.get("clues", ())
        if data.get("phase") == Stage.BUY_CLUES.value and self.ordinary is not None:
            return {card["slot"]:self.ordinary for card in cards}
        bases = {}
        for card in cards:
            key = data.get("round"), card["slot"]
            if key in self.confirmed_openings:
                text, base, _ = self.opening[key]
                if text == card["clue"]["text"]:
                    bases[card["slot"]] = base
        return bases

    def acknowledge(self, data: dict, captured_ns: int) -> tuple[ClueOrder, str] | None:
        if self.auction is None:
            return None
        order, previous_spent = self.auction
        if data["phase"] == Stage.AUCTION_CLUES.value and data.get("round") in (None, order.turn):
            if data.get("round") is None:
                return None
            card = next((c for c in data.get("clues", ()) if c["slot"] == order.slot), None)
            if card is None:
                return None
            own = next((bid["amount"] for bid in card["visible_bids"] if bid["seat"] == "1P"), None)
            if (type(own) is int and own > order.price and own % order.base == 0
                    and card["displayed_price"] == own+order.base and not self.price_mismatch):
                self.price_mismatch = True
                self.auction_changed_price = own
                self.auction_blocked_turns.add(order.turn)
                return order, "线索竞价回执金额变化"
            if own == order.price and self.auction_changed_price is None and not self.auction_accepted:
                self.auction_accepted = True
                return order, "线索竞价回执已核实"
            amount = self.auction_changed_price if self.auction_changed_price is not None else order.price
            rival = max((bid["amount"] for bid in card["visible_bids"]
                         if bid["seat"] in ("2P", "3P", "4P") and type(bid["amount"]) is int), default=0)
            if card["button"] == "竞价" and rival > amount:
                if self.auction_changed_price is not None:
                    # An amount must be overtaken at its actual price, with the next price visible.
                    if card["displayed_price"] != rival+order.base:
                        return None
                    self.price_mismatch = False
                self.auction = None
                return order, "线索报价已被超过"
        elif data["phase"] in PLAYED_PHASE_VALUES and type(spent := data.get("this_round_spent")) is int:
            delta = spent-previous_spent
            # A phase change can briefly expose only the leading digits of the total.
            if delta != 0 and delta < order.price:
                self.auction_spend_reading = None
                return None
            earlier = self.auction_spend_reading
            if earlier is None or earlier[0] != spent:
                self.auction_spend_reading = spent, captured_ns
                return None
            if captured_ns-earlier[1] < 100_000_000:
                return None
            self.auction = None
            if delta == 0 and self.auction_changed_price is not None:
                self.price_mismatch = False
            if delta > order.price:
                self.price_mismatch = True
                return order, "线索竞价实际支出高于已核对报价"
            return order, "线索竞价成交已核实" if delta == order.price else "线索竞价未核实成交"
        return None


def clue_cost_receipt(observations, trials, orders, rushes) -> dict:
    purchases = sum(trial["price"] for trial in trials if type(trial.get("price")) is int and trial["price"] > 0)
    auctions = sum(order["price"] for order in orders if order.get("status") == "线索竞价成交已核实"
                   and type(order.get("price")) is int and order["price"] > 0)
    submitted = {}
    readings = {}
    for event in observations:
        order = event.get("model_clue") or {}
        status = order.get("status")
        planned = order.get("price")
        key = order.get("turn"), order.get("slot"), planned
        spent = event.get("this_round_spent")
        if (event.get("phase") == Stage.FINAL.value and type(seconds := event.get("seconds")) in (int, float)
                and type(spent) is int and spent >= 0):
            readings[seconds] = spent
        if status == "已提交线索竞价" and type(spent) is int and type(planned) is int and planned > 0:
            submitted[key] = spent
        if status in ("线索竞价成交已核实", "线索竞价未核实成交", "线索竞价被拒绝，已关闭提示",
                      "线索竞价实际支出高于已核对报价"):
            before = submitted.pop(key, None)
            if (status == "线索竞价实际支出高于已核对报价" and before is not None
                    and type(spent) is int and spent-before > planned):
                auctions += spent-before
    early = sum(rush["fee"] for rush in rushes if rush.get("seat") == "1P" and type(rush.get("fee")) is int
                and rush["fee"] > 0)
    counts = Counter(readings.values())
    total, matches = counts.most_common(1)[0] if counts else (None, 0)
    if matches < 2 or matches * 2 <= len(readings):
        total = None
    unexplained = total-purchases-auctions-early if total is not None else None
    return {"buy_paid":purchases, "auction_paid":auctions, "own_rush_paid":early,
            "displayed_total":total, "matching_reads":matches, "reads":len(readings), "unexplained":unexplained}


def recovered_clue_fragments(observations, unparsed) -> dict:
    by_card = defaultdict(list)
    fragments = defaultdict(set)
    for row in observations:
        turn, phase = row.get("round"), row.get("phase")
        if type(turn) is not int or phase not in ("线索拍卖", "线索购买", "公共线索"):
            continue
        for card in row.get("clues", ()):
            slot, clue = card["slot"], card["clue"]
            by_card[phase, turn, slot].append((row, clue))
            if (key := (phase, clue["text"])) in unparsed:
                fragments[key].add((turn, slot, row["seconds"]))
    recovered = defaultdict(list)
    for (phase, turn, slot), readings in by_card.items():
        for index, (row, clue) in enumerate(readings):
            prefix = clue["text"]
            key = phase, prefix
            if key not in unparsed or not prefix.endswith(("的", "为", "是", "和", "、")):
                continue
            continuations = defaultdict(dict)
            for nearby in (reversed(readings[:index]), readings[index+1:]):
                for other, full in nearby:
                    if abs(other["seconds"]-row["seconds"]) > 4:
                        break
                    suffix = full["text"].rstrip("。.!！")
                    if suffix == prefix:
                        continue
                    if not suffix.startswith(prefix):
                        break
                    if ClueRule.read(full) is not None:
                        frame = other.get("video_frame")
                        identity = ("video", frame) if type(frame) is int else ("event", other["seconds"])
                        continuations[suffix].setdefault(identity, other)
            if len(continuations) != 1:
                continue
            text, repeated = next(iter(continuations.items()))
            frames = sorted(repeated.values(), key=lambda event:event["seconds"])
            if len(frames) >= 2 and frames[-1]["seconds"]-frames[0]["seconds"] >= .2:
                recovered[key].append({"text":text, "round":turn, "slot":slot, "seconds":row["seconds"],
                                       "frame":row.get("image"), "recovered_frames":[event.get("image") for event in frames]})
    return {key:{**unparsed[key], "recoveries":matches} for key,matches in recovered.items()
            if {(m["round"], m["slot"], m["seconds"]) for m in matches} == fragments[key]
            and len({m["seconds"] for m in matches}) == unparsed[key]["observations"]
            and len({m["text"] for m in matches}) == 1}


def clue_button_is_bright(frame: np.ndarray, y: int) -> bool:
    gray = cv2.cvtColor(frame[y-11:y+12, 1096:1154], cv2.COLOR_BGR2GRAY)
    return np.count_nonzero(gray > 180) >= .05 * gray.size


def clue_text_lines(texts: list[Text], image_height: int) -> list[Text]:
    rows: list[list[Text]] = []
    for fragment in sorted(texts, key=lambda text: text.y):
        if not rows or (fragment.y-rows[-1][0].y)*image_height > 7:
            rows.append([])
        rows[-1].append(fragment)
    return [fragment for row in rows for fragment in sorted(row, key=lambda text: text.x)]


def read_clue_button_price(frame: np.ndarray, y: int, reader: ScreenReader) -> int | None:
    text, score = reader.read_static_line(frame[y-11:y+12, 978:1048])
    return bid_number(text) if score >= .88 else None


def clue_order_recheck_issue(order: ClueOrder, frame: np.ndarray, fresh: np.ndarray,
                             reader: ScreenReader, *, clue_text: str | None = None) -> str | None:
    y = CARD_Y[order.slot-1]
    if not clue_button_is_bright(fresh, y):
        return "线索按钮已变灰"
    for area, reason in ((np.s_[24:58, 473:583], "回合变化"), (np.s_[24:58, 689:804], "阶段变化")):
        if cv2.absdiff(frame[area], fresh[area]).mean() >= 4:
            return reason
    title = np.s_[y-111:y-53, 895:1202]
    if cv2.absdiff(frame[title], fresh[title]).mean() >= 4:
        if not clue_text:
            return "卡片文字变化"
        region = fresh[y-111:y-49, 895:1202]
        lines = clue_text_lines(reader.read_region(region), region.shape[0])
        if (not lines or any(text.confidence < .80 for text in lines)
                or effect("".join(text.label for text in lines))["text"] != clue_text):
            return "卡片文字未确认"
    label, confidence = reader.read_static_line(fresh[y-11:y+12, 1096:1154])
    if confidence < .90 or label != order.label:
        return "按钮文字未确认"
    if order.price == 0:
        return None if zero_price(fresh, y, reader) else "免费金额未确认"
    price = read_clue_button_price(fresh, y, reader)
    if price is None:
        return "价格未确认"
    return None if price == order.price else "价格已变化"


def clue_control_still_current(order: ClueOrder, checked: np.ndarray, captured: int,
                               snapshot: tuple[int, np.ndarray] | None) -> bool:
    if snapshot is None or snapshot[0] <= captured:
        return True
    latest = snapshot[1]
    y = CARD_Y[order.slot-1]
    if not clue_button_is_bright(latest, y):
        return False
    control = np.s_[y-11:y+12, 978:1154]
    if not all(cv2.absdiff(checked[area], latest[area]).mean() < 4 for area in (
            np.s_[24:58, 473:583], np.s_[24:58, 689:804], np.s_[y-111:y-53, 895:1202])):
        return False
    if np.count_nonzero((checked[control].max(axis=2) >= 184) != (latest[control].max(axis=2) >= 184)) > 4:
        return False
    if order.label == "竞价":
        bidders = np.s_[y-49:y-22, 895:1190]
        if np.count_nonzero(cv2.absdiff(checked[bidders], latest[bidders]).max(axis=2) > 48) > 24:
            return False
    return True


def clue_delta(before: dict, after: dict) -> dict:
    masked = {tuple(cell) for view in (before, after) for cell in view.get("board_occluded_cells", ())}

    def unobscured_item(item):
        return not any(item["top"] <= row < item["top"]+item["height"]
                       and item["left"] <= col < item["left"]+item["width"] for row, col in masked)

    previous = {(c["row"], c["column"]): c for c in before.get("cells", [])}
    previous_links = before.get("outline_links", [])
    changes = [c for c in after.get("cells", []) if (c["row"], c["column"]) not in masked
               and c != previous.get((c["row"], c["column"]))]
    differences = {}
    for name, key in (("new_outline_cells", "outline"), ("new_rarity_labels", "rarity"),
                      ("new_category_icons", "category_icon")):
        differences[name] = [
            {"row": c["row"], "column": c["column"], key: c[key]}
            for c in changes if c.get(key) and c[key] != previous.get((c["row"], c["column"]), {}).get(key)
        ]
    links = [link for link in after.get("outline_links", []) if link not in previous_links
             and not masked.intersection((tuple(link["from"]), tuple(link["to"])))]
    observed = []
    if differences["new_outline_cells"] or links:
        observed.append("轮廓")
    if differences["new_rarity_labels"]:
        observed.append("品质")
    if differences["new_category_icons"]:
        observed.append("品类")
    old_artwork = before.get("item_artwork", [])
    artwork = [item for item in after.get("item_artwork", []) if item not in old_artwork and unobscured_item(item)]
    if artwork:
        observed.append("藏品图案")
    prior_shapes = visible_shapes(before)
    return {
        "changed_cells": changes, **differences,
        "new_shape_boxes": [shape for shape in visible_shapes(after) if shape not in prior_shapes and unobscured_item(shape)],
        "new_outline_links": links, "new_item_artwork": artwork, "observed_effects": observed,
        "estimate_before": before.get("estimate"), "estimate_after": after.get("estimate"),
    }


def expected_board_effects(clue: dict) -> set[str]:
    effects = set(clue["reveals"])
    if clue.get("random_categories") and "品质" in effects:
        effects.add("品类")
    if "完整信息" in effects:
        effects.remove("完整信息")
        effects.add("藏品图案")
    return effects


class ContinueEvidence:
    """Confirm the clues remain readable before using a shorter wait."""

    def __init__(self):
        self.purchase_round = None
        self.purchase_clues = set()
        self.purchase_board = None
        self.pending = None

    def read_signature(self, view: dict):
        phase, round_no = view["phase"], view.get("round")
        if type(round_no) is not int or "tab" in view:
            return None
        cards = view.get("clues", ())
        if phase == Stage.BUY_CLUES.value:
            if round_no != self.purchase_round:
                self.purchase_round = round_no
                self.purchase_clues.clear()
                self.purchase_board = None
            rules = [ClueRule.read(card["clue"]) for card in cards]
            self.purchase_clues.update(rule for rule in rules if rule is not None)
            if "cells" in view:
                self.purchase_board = view
            if {card["slot"] for card in cards} != {1, 2, 3}:
                return None
            if not all(rule is not None and
                       ((card["button"] in ("已购买", "已获得")) or
                        (card["button"] == "免费" and card["displayed_price"] == 0) or
                        (card["button"] == "购买" and type(card["displayed_price"]) is int))
                       for card, rule in zip(cards, rules, strict=True)):
                return None
            return tuple((card["slot"], card["button"], card["displayed_price"],
                          public_clue_signature(card["clue"])) for card in cards)
        if phase != Stage.PUBLIC_CLUES.value or round_no != self.purchase_round or len(cards) != 1:
            return None
        clue = cards[0]["clue"]
        rule = ClueRule.read(clue)
        if rule is None or rule in self.purchase_clues or "cells" not in view:
            return None
        if rule.metric and (clue.get("value") is not None or clue.get("bounds")):
            return public_clue_signature(clue)
        if self.purchase_board is None or not (wanted := expected_board_effects(clue)):
            return None
        delta = clue_delta(self.purchase_board, view)
        if not wanted <= set(delta["observed_effects"]):
            return None
        fields = tuple(name for effect_ in sorted(wanted) for name in BOARD_EFFECT_FIELDS[effect_])
        count = clue["random_items"]
        if count is not None and max(len(delta["new_shape_boxes"]), len(delta["new_item_artwork"])) > count:
            return None
        return public_clue_signature(clue), tuple(delta[field] for field in fields)

    def observe(self, view: dict, now: float, frame_id: int) -> bool:
        signature = self.read_signature(view)
        if signature is None:
            self.pending = None
            return False
        key = view["phase"], view["round"], signature
        if self.pending is None or self.pending[0] != key:
            self.pending = key, now, frame_id
            return False
        _, first, first_frame = self.pending
        return frame_id != first_frame and now - first >= .40


def confirmed_clue_board(probe: ClueProbe, frames: deque, estimate: list | None):
    wanted = expected_board_effects(probe.clue)
    keys_to_check = tuple(k for prop, fields in BOARD_EFFECT_FIELDS.items()
                          if not wanted or prop in wanted for k in fields)
    previous = None
    best = None
    best_score = (0, 0)
    for at, frame in frames:
        if at - probe.time < .65 or not same_final_header(probe.before_image, frame):
            previous = None
            continue
        view = {**board_view(frame, artwork=True), "estimate": estimate}
        delta = clue_delta(probe.before, view)
        evidence = set(delta["observed_effects"])
        if wanted:
            evidence &= wanted
        if not evidence:
            # A revealed outline can fade out between two copies of the same animation pose.
            continue
        signature = tuple(delta[k] for k in keys_to_check)
        score = (len(evidence), sum(len(values) for values in signature))
        if previous and previous[0] == signature and .05 <= at-previous[1] <= .75 and score >= best_score:
            best = at, frame, view, delta
            best_score = score
        previous = signature, at
    return best


def white_icon(mask: np.ndarray) -> np.ndarray | None:
    count, label, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] < 3:
            mask[label == i] = 0
    if not 0.07 <= mask.mean() <= 0.65:
        return None
    x, y, w, h = cv2.boundingRect(mask)
    if min(w, h) < 8:
        return None
    return cv2.resize(mask[y:y + h, x:x + w], (24, 24), interpolation=cv2.INTER_AREA) > 0.43


@lru_cache(maxsize=512)
def category_from_mask(pixels: bytes, shape: tuple[int, int]) -> str | None:
    icon = white_icon(np.frombuffer(pixels, dtype=np.uint8).reshape(shape).copy())
    if icon is None:
        return None
    scores = sorted(
        ((2 * np.count_nonzero(icon & template) / (icon.sum() + template.sum()), name)
         for name, template in SYMBOLS.items()), reverse=True,
    )
    return scores[0][1] if scores[0][0] >= 0.80 and scores[0][0] - scores[1][0] >= .08 else None


def category_from_hsv(hsv: np.ndarray) -> str | None:
    mask = ((hsv[:, :, 1] < 90) & (hsv[:, :, 2] > 130)).astype(np.uint8)
    return category_from_mask(mask.tobytes(), mask.shape)


def category(crop: np.ndarray) -> str | None:
    return category_from_hsv(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))


def colored_pixels(hsv: np.ndarray) -> np.ndarray:
    return (hsv[:, :, 1] > 86) & (hsv[:, :, 2] > 56)


def dominant(hsv: np.ndarray, ranges: dict[str, tuple[int, int]], minimum: float) -> str | None:
    hue = hsv[:, :, 0]
    mask = colored_pixels(hsv)
    if mask.mean() < minimum:
        return None
    scores = {
        name: int(np.count_nonzero(mask & ((hue >= lo) & (hue <= hi) if lo <= hi
                                         else ((hue >= lo) | (hue <= hi)))))
        for name, (lo, hi) in ranges.items()
    }
    name = max(scores, key=scores.get)
    return name if scores[name] >= 0.61 * mask.sum() else None


RARITY_RANGES = {"Z": (169, 12), "S": (13, 37), "C": (38, 86),
                 "B": (87, 122), "A": (123, 168)}
RARITY_HUE_INDEX = np.zeros(256, dtype=np.uint8)
for rarity_id, (low_hue, high_hue) in enumerate(RARITY_RANGES.values(), 1):
    if low_hue <= high_hue:
        RARITY_HUE_INDEX[low_hue:high_hue+1] = rarity_id
    else:
        RARITY_HUE_INDEX[:high_hue+1] = RARITY_HUE_INDEX[low_hue:180] = rarity_id
SEAT_RANGES = {"1P": (166, 10), "2P": (11, 41), "4P": (86, 120), "3P": (128, 165)}
BOARD_IMAGE = np.s_[152:616, 171:728]
BOARD_GRID_X, BOARD_GRID_Y = 177, 158
BOARD_STEP_X, BOARD_STEP_Y = 45.25, 45.4
BOARD_CELL_X = np.array([round(BOARD_GRID_X + (col + .5) * BOARD_STEP_X) for col in range(12)])
BOARD_CELL_Y = np.array([round(BOARD_GRID_Y + (row + .5) * BOARD_STEP_Y) for row in range(10)])
ROLE_BADGE_PATCH = np.s_[166:190, 207:232]
_badge_row, _badge_col = np.ogrid[:24, :25]
ROLE_BADGE_OUTSIDE = (_badge_row - 11)**2 + (_badge_col - 12)**2 > 12**2
SETTLEMENT_BOARD_X, SETTLEMENT_BOARD_Y = 583, 172
SETTLEMENT_GRID_STEP = 38.6


@lru_cache(maxsize=1)
def illustrated_sizes() -> frozenset[tuple[int, int]]:
    return frozenset(shape for shape in read_catalog(CATALOG_PATH) if shape != (1, 1))


def illustration_rectangles(hsv: np.ndarray, step_x: float, step_y: float, inset: int
                            ) -> list[tuple[int, int, int, int, str]]:
    """Find grid-aligned pictures with a continuous colored background rim."""
    saturated = cv2.inRange(hsv, (0, 101, 99), (179, 255, 255))
    if cv2.countNonZero(saturated) < 200:
        return []
    hue = cv2.extractChannel(hsv, 0)
    rarity_pixels = cv2.bitwise_and(cv2.LUT(hue, RARITY_HUE_INDEX), saturated)
    sizes = illustrated_sizes()
    detected = []
    for rarity_id, grade in enumerate(RARITY_RANGES, 1):
        mask = cv2.compare(rarity_pixels, rarity_id, cv2.CMP_EQ)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            col, row = round((x-inset)/step_x), round((y-inset)/step_y)
            width, height = round(w/step_x), round(h/step_y)
            if ((width, height) not in sizes or not (0 <= row <= 10-height and 0 <= col <= 12-width)
                    or abs(x-inset-col*step_x) > 5 or abs(y-inset-row*step_y) > 5
                    or abs(w-width*step_x) > 7 or abs(h-height*step_y) > 7
                    or cv2.contourArea(contour) < .60*w*h):
                continue
            sides = (mask[y:y+5, x+8:x+w-8].max(axis=0), mask[y+h-5:y+h, x+8:x+w-8].max(axis=0),
                     mask[y+8:y+h-8, x:x+5].max(axis=1), mask[y+8:y+h-8, x+w-5:x+w].max(axis=1))
            if min(side.mean() for side in sides) >= .91 * 255:
                detected.append((row, col, width, height, grade))
    return detected


def illustrated_cells(hsv: np.ndarray) -> dict[tuple[int, int], tuple[int, int, int, int, str]]:
    """Recognize the colored border around a revealed multi-cell illustration."""
    covered = {}
    for item in illustration_rectangles(hsv, BOARD_STEP_X, BOARD_STEP_Y, inset=6):
        row, col, width, height, _ = item
        region = {(r, c) for r in range(row, row+height) for c in range(col, col+width)}
        if not region.isdisjoint(covered):
            return {}
        covered.update(dict.fromkeys(region, item))
    return covered


def board_cell_pixel_counts(mask: np.ndarray) -> np.ndarray:
    """Count pixels in each cell's 33 by 35 sample using a summed-area image."""
    totals = cv2.integral(mask.astype(np.uint8), sdepth=cv2.CV_32S)
    x, y = BOARD_CELL_X[None, :] - 171, BOARD_CELL_Y[:, None] - 152
    return totals[y+17, x+18] - totals[y-16, x+18] - totals[y+17, x-17] + totals[y-16, x-17]


def board_occluded_cells(frame: np.ndarray) -> set[tuple[int, int]]:
    obscured = set()
    for row, y in enumerate(BOARD_CELL_Y, 1):
        # A pale emote that crosses the left rail can obscure the first column.
        margin = frame[y-18:y+18, 152:168]
        white = cv2.inRange(margin, (223, 223, 223), (255, 255, 255))
        if cv2.countNonZero(white) > .40 * white.size:
            obscured.add((row, 1))
    # The skill banner moves the filled red 1P badge across the two upper-left cells.
    badge = cv2.inRange(frame[ROLE_BADGE_PATCH], (0, 0, 112), (87, 99, 255))
    if (cv2.countNonZero(badge) >= 150 and np.count_nonzero(np.count_nonzero(badge, axis=0) >= 4) >= 13
            and np.count_nonzero(np.count_nonzero(badge, axis=1) >= 4) >= 13
            and np.count_nonzero(badge[ROLE_BADGE_OUTSIDE]) <= 24):
        obscured.update(((1, 1), (1, 2)))
    return obscured


def board(frame: np.ndarray, *, occluded: set[tuple[int, int]] | None = None) -> tuple[list[dict], list[dict]]:
    cells = {}
    obstructed = board_occluded_cells(frame) if occluded is None else occluded
    top, left = 152, 171
    board_hsv = cv2.cvtColor(frame[BOARD_IMAGE], cv2.COLOR_BGR2HSV)
    illustrated = illustrated_cells(board_hsv)
    light = board_hsv[:, :, 2]
    bright_share = board_cell_pixel_counts(light > 82) / (33 * 35)
    colored_share = board_cell_pixel_counts(colored_pixels(board_hsv)) / (33 * 35)
    rarity_minimum = .28
    for row, y in enumerate(BOARD_CELL_Y):
        for col, x in enumerate(BOARD_CELL_X):
            if (row+1, col+1) in obstructed:
                continue
            if item := illustrated.get((row, col)):
                cells[(row, col)] = {"row": row+1, "column": col+1, "rarity": item[-1],
                                     "outline": True, "category_icon": None}
                continue
            bright = bright_share[row, col]
            enough_color = colored_share[row, col] >= rarity_minimum
            if bright < .15 and not enough_color:
                continue
            local_x, local_y = x - left, y - top
            hsv = board_hsv[local_y-16:local_y+17, local_x-17:local_x+18]
            rarity = dominant(hsv, RARITY_RANGES, rarity_minimum) if enough_color else None
            icon_hsv = board_hsv[local_y-14:local_y+15, local_x-15:local_x+16]
            symbol = category_from_hsv(icon_hsv) if bright >= .15 else None
            if rarity is None and symbol is None and bright < .40:
                continue
            edge = board_hsv[local_y-23:local_y+24, local_x-23:local_x+24, 2]
            borders = (edge[1:8, 9:38].max(0), edge[39:46, 9:38].max(0),
                       edge[9:38, 1:8].max(1), edge[9:38, 39:46].max(1))
            outlined = sum(np.count_nonzero(side > 185) > .91 * side.size for side in borders) >= 2
            cells[(row, col)] = {
                "row": row + 1, "column": col + 1, "rarity": rarity,
                "outline": outlined,
                "category_icon": symbol,
            }
    if len(cells) > 115:
        return [], []

    # A continuous light seam between two cells can give evidence of a
    # multi-cell outline. Adjacent dotted markers with a dark seam stay separate.
    links = []
    for row, col in cells:
        x, y = BOARD_CELL_X[col], BOARD_CELL_Y[row]
        for dr, dc, strip in (
            (0, 1, board_hsv[y-top-13:y-top+14, x-left+21:x-left+25, 2]),
            (1, 0, board_hsv[y-top+21:y-top+25, x-left-13:x-left+14, 2]),
        ):
            other = row + dr, col + dc
            if other not in cells or cells[(row, col)]["rarity"] != cells[other]["rarity"]:
                continue
            item = illustrated.get((row, col))
            other_item = illustrated.get(other)
            linked = item == other_item if item is not None or other_item is not None else np.count_nonzero(strip > 68) > .85 * strip.size
            if linked:
                links.append({"from": [row + 1, col + 1], "to": [other[0] + 1, other[1] + 1]})
    return list(cells.values()), links


def board_view(frame: np.ndarray, *, artwork: bool = False) -> dict:
    # The emote drawer animates over the board while the bid controls stay live.
    favorite_tab = cv2.inRange(frame[575:616, 189:249], (0, 155, 195), (90, 255, 255))
    scrollbar = cv2.inRange(frame[325:528, 705:720], (85, 85, 85), (154, 154, 154))
    if cv2.countNonZero(favorite_tab) > .40 * favorite_tab.size and cv2.countNonZero(scrollbar) > .12 * scrollbar.size:
        return {"board_overlay": "表情面板"}
    occluded = board_occluded_cells(frame)
    cells, links = board(frame, occluded=occluded)
    view = {"cells": cells, "outline_links": links}
    if links:
        by_position = {(cell["row"], cell["column"]): cell for cell in cells}
        for shape in visible_shapes(view):
            row, col, width, height = (shape[k] for k in ("top", "left", "width", "height"))
            if width * height < 2 or any(by_position[r, c]["category_icon"]
                                         for r in range(row, row+height) for c in range(col, col+width)):
                continue
            x = (BOARD_CELL_X[col-1]+BOARD_CELL_X[col+width-2])//2
            y = (BOARD_CELL_Y[row-1]+BOARD_CELL_Y[row+height-2])//2
            if symbol := category(frame[y-14:y+15, x-15:x+16]):
                by_position[row, col]["category_icon"] = symbol
    if occluded:
        view["board_occluded_cells"] = [list(cell) for cell in sorted(occluded)]
    if artwork:
        view["item_artwork"] = board_artwork(frame, view)
    return view


def board_item_region(frame: np.ndarray, item: dict, inset: int) -> np.ndarray:
    left, top, width, height = (item[key] for key in ("left", "top", "width", "height"))
    x0, x1 = (BOARD_GRID_X + round(col * BOARD_STEP_X) for col in (left-1, left-1+width))
    y0, y1 = (BOARD_GRID_Y + round(row * BOARD_STEP_Y) for row in (top-1, top-1+height))
    return frame[y0+inset:y1-inset, x0+inset:x1-inset]


def board_artwork(frame: np.ndarray, view: dict) -> list[dict]:
    """Find multicolor illustrations inside the detected outlines."""
    result = []
    for item in visible_shapes(view):
        shape = item["width"], item["height"]
        if shape != (1, 1) and shape not in illustrated_sizes():
            continue
        region = board_item_region(frame, item, 7)
        pixels = cv2.resize(region, (24, 24), interpolation=cv2.INTER_AREA).reshape(-1, 3).astype(np.int16)
        chroma = pixels[:, (0, 2)] - pixels[:, 1:2]
        low, high = 57, 518
        bounds = np.partition(chroma, (low, high), axis=0)
        if (bounds[high] - bounds[low]).max() >= 12:
            result.append(item)
    return result


def board_item_rarity(item: dict, cells: list[dict]) -> str | None:
    top, left, width, height = (item[key] for key in ("top", "left", "width", "height"))
    grades = {cell["rarity"] for cell in cells if cell.get("rarity") in GRADES
              and top <= cell["row"] < top+height and left <= cell["column"] < left+width}
    return next(iter(grades)) if len(grades) == 1 else None


@lru_cache(maxsize=1)
def settlement_catalog_shapes() -> frozenset[tuple[int, int]]:
    return frozenset(read_catalog(CATALOG_PATH))


def settlement_piece_cells(piece: dict) -> set[tuple[int, int]]:
    return {(row, col) for row in range(piece["top"], piece["top"] + piece["height"])
            for col in range(piece["left"], piece["left"] + piece["width"])}


def restore_settlement_rectangles(panel, occupied, pieces, catalog_shapes):
    """Repair an incomplete layout only where a colored rim proves a complete picture."""
    footprints = [(piece, settlement_piece_cells(piece)) for piece in pieces]
    assigned = set().union(*(area for _, area in footprints))
    unresolved = occupied - assigned
    for piece, area in footprints:
        if (piece["width"], piece["height"]) not in catalog_shapes:
            unresolved.update(area)
    if not unresolved:
        return occupied, pieces

    restored = []
    filled = set()
    for row, col, width, height, grade in illustration_rectangles(
            panel, SETTLEMENT_GRID_STEP, SETTLEMENT_GRID_STEP, inset=2):
        piece = {"top": row + 1, "left": col + 1, "width": width, "height": height, "rarity": grade}
        area = settlement_piece_cells(piece)
        if (area.isdisjoint(unresolved)
                or any(existing & area and not existing <= area for _, existing in footprints)):
            continue
        if filled & area:
            return occupied, pieces
        filled.update(area)
        restored.append(piece)
    if not unresolved <= filled:
        return occupied, pieces
    restored.extend(piece for piece, area in footprints if area.isdisjoint(filled))
    return occupied | filled, sorted(restored, key=lambda item: (item["top"], item["left"]))


def settlement_rarity(tile: np.ndarray) -> str | None:
    interior = tile[4:-4, 4:-4]
    sides = (interior[:7], interior[-7:], interior[:, :7], interior[:, -7:])
    rims = np.concatenate([side.reshape(-1, 3) for side in sides])[None, :, :]
    if grade := dominant(rims, RARITY_RANGES, .20):
        return grade
    # Artwork can cover a wide rim. Read the background closer to each edge.
    border = tile[2:-2, 2:-2]
    narrow = (border[:3], border[-3:], border[:, :3], border[:, -3:])
    grades = Counter(grade for side in narrow if (grade := dominant(side, RARITY_RANGES, .45)) is not None)
    return next(iter(grades)) if len(grades) == 1 and sum(grades.values()) >= 3 else None


def merge_settlement_artwork(panel: np.ndarray, pieces: list[dict], catalog_shapes) -> list[dict]:
    footprints = [(piece, settlement_piece_cells(piece)) for piece in pieces]
    for row, col, width, height, grade in illustration_rectangles(
            panel, SETTLEMENT_GRID_STEP, SETTLEMENT_GRID_STEP, inset=2):
        if width * height < 2 or (width, height) not in catalog_shapes:
            continue
        picture = {"top": row+1, "left": col+1, "width": width, "height": height, "rarity": grade}
        area = settlement_piece_cells(picture)
        covered = [(piece, cells) for piece, cells in footprints if not cells.isdisjoint(area)]
        if (len(covered) < 2 or any(not cells <= area or piece["rarity"] not in (None, grade)
                                    for piece, cells in covered)
                or sum(len(cells) for _, cells in covered) != len(area)):
            continue
        footprints = [(piece, cells) for piece, cells in footprints if cells.isdisjoint(area)]
        footprints.append((picture, area))
    return sorted((piece for piece, _ in footprints), key=lambda piece: (piece["top"], piece["left"]))


def settlement_layout(frame: np.ndarray) -> dict:
    # The reveal panel uses the same 12×10 layout at a smaller scale.
    x0, y0 = SETTLEMENT_BOARD_X, SETTLEMENT_BOARD_Y
    panel = cv2.cvtColor(frame[y0:560, x0:1049], cv2.COLOR_BGR2HSV)
    brightness = panel[:, :, 2]
    edge = [round(i*SETTLEMENT_GRID_STEP) for i in range(13)]
    cells = {}
    for row in range(10):
        for col in range(12):
            tile = brightness[edge[row]+4:edge[row+1]-4, edge[col]+4:edge[col+1]-4]
            if (tile > 68).mean() >= .33:
                cells[row+1, col+1] = {"row": row+1, "column": col+1, "outline": True}
    links, original_links = [], []
    for row, col in cells:
        for dr, dc in ((1, 0), (0, 1)):
            if (row+dr, col+dc) not in cells:
                continue
            if dc:
                seam = brightness[edge[row-1]+4:edge[row]-4, edge[col]-4:edge[col]+5]
                seam = seam.T
            else:
                seam = brightness[edge[row]-4:edge[row]+5, edge[col-1]+4:edge[col]-4]
            # The black separator reaches both rims. Dark artwork inside a tile may cross the middle.
            dark = seam < 70
            dark_line = dark.mean(axis=1) >= .75
            separator = (dark_line
                         & (dark[:, :6].mean(axis=1) >= .5)
                         & (dark[:, -6:].mean(axis=1) >= .5))
            edge_link = {"from": [row, col], "to": [row+dr, col+dc]}
            if not dark_line.any():
                original_links.append(edge_link)
            if not separator.any():
                links.append(edge_link)

    pieces = visible_shapes({"cells": list(cells.values()), "outline_links": links})
    known_shapes = settlement_catalog_shapes()
    if len(links) != len(original_links):
        previous = visible_shapes({"cells": list(cells.values()), "outline_links": original_links})
        original_positions = {(p["top"], p["left"], p["width"], p["height"]) for p in previous}
        if (sum(p["width"]*p["height"] for p in pieces) < sum(p["width"]*p["height"] for p in previous)
                or any((p["width"], p["height"]) not in known_shapes
                       and (p["top"], p["left"], p["width"], p["height"]) not in original_positions for p in pieces)):
            pieces = previous
    occupied = set(cells)
    if (sum(piece["width"] * piece["height"] for piece in pieces) != len(occupied)
            or any((piece["width"], piece["height"]) not in known_shapes for piece in pieces)):
        occupied, pieces = restore_settlement_rectangles(panel, occupied, pieces, known_shapes)
    for piece in pieces:
        if "rarity" in piece:
            continue
        left, top = piece["left"]-1, piece["top"]-1
        x1, x2 = edge[left], edge[left+piece["width"]]
        y1, y2 = edge[top], edge[top+piece["height"]]
        piece["rarity"] = settlement_rarity(panel[y1:y2, x1:x2])
    pieces = merge_settlement_artwork(panel, pieces, known_shapes)
    return {"occupied_cells": len(occupied), "assigned_cells": sum(p["width"]*p["height"] for p in pieces),
            "items": pieces}


def settlement_item_position(piece: dict) -> tuple[int, int, int, int]:
    return piece["top"], piece["left"], piece["width"], piece["height"]


def settlement_video_samples(path: Path, anchor: int, fps: float):
    stride = max(1, round(.2*fps))
    capture = cv2.VideoCapture()
    try:
        if not capture.open(str(path)):
            return
        for frame_index in (anchor-stride, anchor, anchor+stride, anchor+2*stride):
            if frame_index < 0 or not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index):
                continue
            ok, frame = capture.read()
            if not ok or frame.shape[:2] != (720, 1280) or capture.get(cv2.CAP_PROP_POS_FRAMES) != frame_index+1:
                continue
            yield frame_index, frame
    except cv2.error:
        return
    finally:
        capture.release()


def compatible_settlement_geometry(layout: dict, candidate: dict) -> bool:
    if candidate["occupied_cells"] != layout["occupied_cells"] or candidate["assigned_cells"] != layout["occupied_cells"]:
        return False
    shapes = settlement_catalog_shapes()
    if any((piece["width"], piece["height"]) not in shapes for piece in candidate["items"]):
        return False
    recovered = [(settlement_piece_cells(piece), piece.get("rarity")) for piece in candidate["items"]]
    original = [(settlement_piece_cells(piece), piece.get("rarity")) for piece in layout["items"]]
    return all(any(footprint <= cells and (not rarity or rarity == grade) for cells,grade in recovered)
               for footprint,rarity in original)


def recover_settlement_geometry(layout: dict, path: Path, anchor: int, fps: float, reference: np.ndarray) -> None:
    if not 0 < layout["assigned_cells"] < layout["occupied_cells"]:
        return

    def signature(frame):
        return cv2.resize(frame[70:570,190:1085],(224,125),interpolation=cv2.INTER_AREA)

    main = signature(reference)
    samples = defaultdict(list)
    for index, frame in settlement_video_samples(path, anchor, fps):
        if cv2.absdiff(main, signature(frame)).mean() > 6.:
            continue
        candidate = settlement_layout(frame)
        if compatible_settlement_geometry(layout, candidate):
            key = tuple(sorted((settlement_item_position(piece), piece.get("rarity")) for piece in candidate["items"]))
            samples[key].append((index, candidate))
    if len(samples) == 1 and len(observations := next(iter(samples.values()))) >= 2:
        layout.update(observations[0][1], geometry_source="原录像多帧轮廓一致",
                      geometry_video_frames=[index for index,_ in observations])


def recover_settlement_rarities(layout: dict, path: Path, anchor: int, fps: float) -> None:
    known = {settlement_item_position(piece):piece["rarity"] for piece in layout["items"]}
    missing = {key for key, grade in known.items() if grade is None}
    if not missing or layout["occupied_cells"] != layout["assigned_cells"]:
        return
    evidence = defaultdict(list)
    for frame_index, frame in settlement_video_samples(path, anchor, fps):
        candidate = settlement_layout(frame)
        seen = {settlement_item_position(piece):piece["rarity"] for piece in candidate["items"]}
        if (seen.keys() != known.keys() or candidate["assigned_cells"] != candidate["occupied_cells"]
                or any(grade and seen[key] and grade != seen[key] for key, grade in known.items())):
            continue
        for key in missing:
            if seen[key] is not None:
                evidence[key].append((frame_index, seen[key]))
    for piece in layout["items"]:
        observations = evidence[settlement_item_position(piece)]
        grades = {grade for _, grade in observations}
        if len(observations) >= 2 and len(grades) == 1:
            piece.update(rarity=next(iter(grades)), rarity_source="原录像多帧颜色一致",
                         rarity_video_frames=[index for index, _ in observations])


def reuse_recorded_settlement_rarities(layout: dict, summary: dict) -> None:
    saved = summary.get("settlement_layout") or {}
    checksum = saved.get("settlement_frame_sha256")
    if (not checksum or checksum != layout.get("settlement_frame_sha256")
            or not (summary.get("recording_verification") or {}).get("readable")):
        return
    if (saved.get("geometry_source") == "原录像多帧轮廓一致"
            and layout["assigned_cells"] < layout["occupied_cells"]
            and len(set(saved.get("geometry_video_frames", ()))) >= 2
            and compatible_settlement_geometry(layout, saved)):
        layout.update(assigned_cells=saved["assigned_cells"],items=[piece.copy() for piece in saved["items"]],
                      geometry_source=saved["geometry_source"],geometry_video_frames=saved["geometry_video_frames"])
    saved_pieces = {settlement_item_position(piece):piece for piece in saved.get("items", ())}
    if saved_pieces.keys() != {settlement_item_position(piece) for piece in layout["items"]}:
        return
    for piece in layout["items"]:
        proof = saved_pieces[settlement_item_position(piece)]
        if (piece.get("rarity") is None and proof.get("rarity_source") == "原录像多帧颜色一致"
                and proof.get("rarity") in GRADES and len(set(proof.get("rarity_video_frames", ()))) >= 2):
            piece.update({key:proof[key] for key in ("rarity", "rarity_source", "rarity_video_frames")})


def audited_settlement_layout(picture: Path, frame: np.ndarray) -> dict:
    review = picture.with_suffix(".layout.json")
    if not review.is_file():
        return settlement_layout(frame)
    evidence = json.loads(review.read_text(encoding="utf-8"))
    if evidence["frame_sha256"] != sha256(picture.read_bytes()).hexdigest():
        raise ValueError(f"结算盘面复核与截图不一致：{review}")
    items = evidence["items"]
    cells = set()
    for item in items:
        top, left, width, height = (item[key] for key in ("top", "left", "width", "height"))
        if (min(top, left, width, height) < 1 or top + height > 11 or left + width > 13
                or item["rarity"] not in (*GRADES, None)):
            raise ValueError(f"结算盘面复核含无效藏品：{review}")
        region = {(row, col) for row in range(top, top + height) for col in range(left, left + width)}
        if cells & region:
            raise ValueError(f"结算盘面复核含重叠藏品：{review}")
        cells.update(region)
    if not cells or len(cells) != evidence["occupied_cells"]:
        raise ValueError(f"结算盘面复核的格数不一致：{review}")
    return {"occupied_cells": len(cells), "assigned_cells": len(cells), "items": items,
            "layout_review": review.name, "layout_review_reason": evidence["reason"]}


def layout_rarities(layout: dict) -> list[dict]:
    return [{"row": row, "column": col, "rarity": p["rarity"]}
            for p in layout["items"] if p["rarity"]
            for row in range(p["top"], p["top"]+p["height"])
            for col in range(p["left"], p["left"]+p["width"])]


def settlement_rarities(frame: np.ndarray) -> list[dict]:
    return layout_rarities(settlement_layout(frame))


CategoryVotes = dict[tuple[int, int], dict[str, tuple[float, float]]]


def observe_board_categories(votes: CategoryVotes, at: float, cells: list[dict]) -> None:
    for cell in cells:
        category_name = cell.get("category_icon")
        if category_name not in CATEGORIES:
            continue
        readings = votes.setdefault((cell["row"], cell["column"]), {})
        first, last = readings.get(category_name, (at, at))
        readings[category_name] = min(at, first), max(at, last)


def settlement_categories(layout: dict, votes: CategoryVotes,
                          catalog: dict[tuple[int, int], list[CatalogItem]]) -> None:
    repeated = {
        position: {category_name: times for category_name, times in readings.items() if times[1]-times[0] >= .12}
        for position, readings in votes.items()
    }
    counted = Counter()
    conflict = 0
    for item in layout["items"]:
        cells = [(row, col) for row in range(item["top"], item["top"] + item["height"])
                 for col in range(item["left"], item["left"] + item["width"])]
        names = {name for position in cells for name in repeated.get(position, {})}
        category_name = next(iter(names)) if len(names) == 1 else None
        candidates = [piece for piece in catalog.get((item["width"], item["height"]), ())
                      if (not item["rarity"] or piece.rarity == item["rarity"]) and piece.category == category_name]
        item["category"] = category_name if candidates else None
        if candidates:
            item["category_source"] = [
                {"row": row, "column": col, "first_seen": round(repeated[row, col][category_name][0], 2),
                 "last_seen": round(repeated[row, col][category_name][1], 2)}
                for row, col in cells if category_name in repeated.get((row, col), {})
            ]
            item["catalog_candidates_for_category"] = len(candidates)
            counted[category_name] += 1
        else:
            item.pop("category_source", None)
            item.pop("catalog_candidates_for_category", None)
            conflict += bool(names)
    layout["category_items"] = {name: counted[name] for name in CATEGORIES}
    layout["category_unresolved_items"] = len(layout["items"]) - sum(counted.values())
    layout["category_conflicts"] = conflict


def audit_settlements(folder: Path, *, match_names: set[str] | None = None, reuse_verified: bool = False) -> dict:
    from mumu_elite_rollout import recorded_events, recorded_rounds

    catalog = read_catalog(CATALOG_PATH)
    matches = []
    cache = None
    if reuse_verified:
        from mumu_recording_cache import RecordingCache, source_stamp

        source = Path(__file__)
        dependencies = [source.with_name(name) for name in ("mumu_box_value.py", "mumu_elite_rollout.py", "mumu_clue_receipts.py",
                                                            "mumu_auction.py", "mumu_recording_cache.py")]
        cache = RecordingCache(folder/".settlement-audit-cache.json", [source, CATALOG_PATH, *dependencies],
                               context=(cv2.__version__, np.__version__))

    def grade_totals(pieces: list[dict]) -> Counter:
        totals = Counter()
        for piece in pieces:
            grade = piece["rarity"]
            totals[grade, "items"] += 1
            totals[grade, "cells"] += piece["width"]*piece["height"]
        return totals

    for path, summary, continuation in recorded_rounds(folder, match_names=match_names):
        result, picture = summary.get("settlement"), summary.get("settlement_frame")
        if not result:
            continue
        if not picture:
            event_file = path.with_name("events.jsonl")
            if event_file.is_file() and complete_settlement(result) and result.get("my_delta") is not None:
                with event_file.open(encoding="utf-8") as stream:
                    for line in stream:
                        event = json.loads(line)
                        if (event["phase"] == Stage.SETTLEMENT.value and event.get("settlement") == result
                                and event.get("image") and (path.parent / event["image"]).is_file()):
                            picture = event["image"]
        if not picture or not (path.parent / picture).is_file():
            continue
        frame_path = path.parent / picture
        if cache is not None:
            sources = [path, path.with_name("events.jsonl"), frame_path, frame_path.with_suffix(".layout.json")]
            if summary.get("recording"):
                sources.append(Path(summary["recording"]))
            if continuation is not None:
                sources.extend((continuation/"summary.json", continuation/"events.jsonl"))
            stamp = [source_stamp(sources), result]
            if (cached := cache.get(path.parent.name, stamp)) is not None:
                matches.append(cached)
                continue
        frame = cv2.imdecode(np.fromfile(frame_path, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        layout = audited_settlement_layout(frame_path, frame)
        saved_layout = summary.get("settlement_layout") or {}
        if saved_layout.get("settlement_frame_sha256") and not layout.get("layout_review"):
            layout["settlement_frame_sha256"] = sha256(frame_path.read_bytes()).hexdigest()
            reuse_recorded_settlement_rarities(layout, summary)
        if layout["assigned_cells"] < layout["occupied_cells"] and summary.get("recording"):
            proof = summary.get("recording_verification") or {}
            sample = (proof.get("samples") or {}).get("settlement") or {}
            video = Path(summary["recording"])
            if (proof.get("readable") and sample.get("decoded") and type(sample.get("index")) is int
                    and type(proof.get("fps")) in (int,float) and proof["fps"] > 0 and video.is_file()):
                recover_settlement_geometry(layout, video, sample["index"], proof["fps"], frame)
                if layout.get("geometry_video_frames"):
                    layout["settlement_frame_sha256"] = sha256(frame_path.read_bytes()).hexdigest()
        items = layout["items"]
        clues = defaultdict(set)
        for clue in summary.get("clues", []):
            scope, metric, value = numeric_scope(clue), clue.get("metric"), clue.get("value")
            if scope and scope[0] == "品质" and metric in ("数量", "总件数", "总占格数") and isinstance(value, int):
                clues[scope[1], "cells" if metric == "总占格数" else "items"].add(value)
        constraints = {key: next(iter(values)) for key, values in clues.items() if len(values) == 1}

        raw_totals = grade_totals(items)
        missing = [piece for piece in items if piece["rarity"] is None]
        if constraints and 0 < len(missing) <= 5 and layout["occupied_cells"] == layout["assigned_cells"]:
            candidates = [tuple(sorted({item.rarity for item in catalog.get((p["width"], p["height"]), ())}))
                          for p in missing]
            feasible = [set() for _ in missing]
            for assignments in product(*candidates):
                filled = grade_totals([{**p, "rarity": grade} for p, grade in zip(missing, assignments, strict=True)])
                if all(raw_totals[key] + filled[key] == value for key, value in constraints.items()):
                    for options, grade in zip(feasible, assignments, strict=True):
                        options.add(grade)
            for piece, possible in zip(missing, feasible, strict=True):
                if len(possible) == 1:
                    piece["rarity"] = next(iter(possible))
                    piece["rarity_source"] = "按实测品质件数或占格数唯一确定"
        votes: CategoryVotes = {}
        if path.with_name("events.jsonl").is_file():
            for event in recorded_events(path, continuation):
                if event["phase"] == Stage.SETTLEMENT.value:
                    break
                observe_board_categories(votes, event["seconds"], event.get("cells", []))
        settlement_categories(layout, votes, catalog)
        totals = grade_totals(items)
        shapes = [{k: shape[k] for k in ("top", "left", "width", "height")} for shape in items]
        known_shapes = [shape for trial in summary.get("clue_trials", []) for shape in trial.get("new_shape_boxes", [])]
        price_bands = []
        for item in items:
            prices = [candidate.price for candidate in catalog.get((item["width"], item["height"]), ())
                      if not item["rarity"] or item["rarity"] == candidate.rarity]
            if prices:
                price_bands.append((min(prices), max(prices)))
        complete_shapes = bool(items) and layout["occupied_cells"] == layout["assigned_cells"]
        box_range = ([sum(band[i] for band in price_bands) for i in range(2)]
                     if complete_shapes and len(price_bands) == len(items) else None)
        matches.append({"match": path.parent.name, "source_frame": str((path.parent/picture).resolve()),
                        "settled_value": result["box_value"], "catalog_price_range": box_range, **layout,
                        "checks": [{"grade": key[0], "metric": key[1], "clue": value,
                                    "image": raw_totals[key], "combined": totals[key]} for key, value in constraints.items()],
                        "prior_revealed_shapes": len(known_shapes),
                        "prior_revealed_shapes_found": sum(shape in shapes for shape in known_shapes),
                        "grade_items": {grade: totals[grade, "items"] for grade in GRADES},
                        "grade_cells": {grade: totals[grade, "cells"] for grade in GRADES},
                        "unassigned_rarity": totals[None, "items"]})
        if cache is not None:
            cache.put(path.parent.name, stamp, matches[-1])
    if cache is not None:
        cache.flush()
    checks = [item for match in matches for item in match["checks"]]
    return {"data_folder": folder.name, "settlement_images": len(matches), "independent_checks": len(checks),
            "image_independent_check_matches": sum(c["image"] == c["clue"] for c in checks),
            "combined_constraint_matches": sum(c["combined"] == c["clue"] for c in checks),
            "prior_revealed_shapes": sum(m["prior_revealed_shapes"] for m in matches),
            "prior_revealed_shapes_found": sum(m["prior_revealed_shapes_found"] for m in matches),
            "category_confirmed_items": sum(sum(m["category_items"].values()) for m in matches),
            "category_unresolved_items": sum(m["category_unresolved_items"] for m in matches),
            "category_conflicts": sum(m["category_conflicts"] for m in matches), "matches": matches}


def clue_settlement_checks(evidence: dict, pieces: list[dict], grade_at: dict) -> dict:
    rectangle_keys = ("top", "left", "width", "height")
    rectangles = {tuple(piece[key] for key in rectangle_keys) for piece in pieces}
    occupied = {(row, column) for piece in pieces
                for row in range(piece["top"], piece["top"]+piece["height"])
                for column in range(piece["left"], piece["left"]+piece["width"])}
    return {
        "outline_checks": [{**shape, "in_settlement": tuple(shape[k] for k in rectangle_keys) in rectangles if pieces else None}
                           for shape in evidence.get("new_shape_boxes", [])],
        "artwork_checks": [{**shape, "in_settlement": tuple(shape[k] for k in rectangle_keys) in rectangles if pieces else None}
                           for shape in evidence.get("new_item_artwork", [])],
        "rarity_checks": [{**label, "settlement_rarity": grade_at.get((label["row"], label["column"]))}
                          for label in evidence.get("new_rarity_labels", [])],
        "category_checks": [{**label, "occupied_in_settlement": (label["row"], label["column"]) in occupied if pieces else None}
                            for label in evidence.get("new_category_icons", [])],
    }


def clue_evidence_conflicts(clue: dict, checks: dict) -> bool:
    count = clue["random_items"]
    artwork = checks["artwork_checks"] if "完整信息" in clue["reveals"] else []
    return ((count is not None and max(len(checks["outline_checks"]), len(checks["category_checks"])) > count)
            or (count is not None and len(artwork) > count)
            or any(item["in_settlement"] is False for item in checks["outline_checks"])
            or any(item["in_settlement"] is False for item in artwork)
            or any(item["occupied_in_settlement"] is False for item in checks["category_checks"])
            or any(item["settlement_rarity"] not in (None, item["rarity"]) for item in checks["rarity_checks"]))


def public_board_change(before: dict, frames, wanted: set[str]) -> tuple[dict, dict, str] | None:
    prior = None
    samples = defaultdict(dict)
    fields = tuple(field for effect in sorted(wanted) for field in BOARD_EFFECT_FIELDS[effect])
    for after in frames:
        delta = clue_delta(before, after)
        if not wanted or not wanted <= set(delta["observed_effects"]):
            prior = None
            continue
        signature = tuple(delta[key] for key in fields)
        if prior and signature == prior[0] and round(after["seconds"] - prior[1], 2) >= .20:
            return after, delta, "连续重复"
        if not prior or signature != prior[0]:
            prior = signature, after["seconds"]
        key = json.dumps(signature, ensure_ascii=False, sort_keys=True)
        index = after.get("video_frame")
        stamp = ("frame", index) if type(index) is int else ("time", after["seconds"])
        samples[key].setdefault(stamp, (after, delta))
    # Animated outlines can disappear between reads. Confirm only a single recurring location signature.
    recurring = [list(reads.values()) for reads in samples.values() if len(reads) >= 3]
    if len(recurring) == 1:
        readings = recurring[0]
        first, _ = readings[0]
        after, delta = readings[-1]
        if after["seconds"]-first["seconds"] >= .4:
            return after, delta, "同线索动画间歇重复"
    return None


def read_public_board_video(recording: str | None, anchor: dict, *, artwork: bool = False):
    index = anchor.get("video_frame")
    if not recording or not Path(recording).is_file() or type(index) is not int:
        return
    capture = cv2.VideoCapture(recording)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
            return
        ok, reference = capture.read()
        if not ok or reference.shape[:2] != (720, 1280):
            return
        card = np.s_[165:229, 895:1203]
        step = max(1, round(.30 * fps))
        for i in range(5 * step + 1):
            if i:
                ok, frame = capture.read()
                if not ok or not same_final_header(reference, frame):
                    break
                if (cv2.absdiff(reference[card], frame[card]).max(axis=2) > 40).mean() >= .02:
                    break
            else:
                frame = reference
            if i % step == 0:
                yield {"seconds": round(anchor["seconds"] + i / fps, 2), "video_frame": index + i,
                       **board_view(frame, artwork=artwork)}
    finally:
        capture.release()


def audit_public_clues(path: Path, recording: str | None, settlement: dict, grade_at: dict) -> list[dict]:
    source = path.with_name("events.jsonl")
    if not source.is_file():
        return []
    with source.open(encoding="utf-8") as stream:
        events = (json.loads(line) for line in stream if line.endswith("\n"))
        public = list(public_clue_reads(events))
    results = []
    for reading in public:
        row = {"match": path.parent.name, "round": reading.round_number, "source": Stage.PUBLIC_CLUES.value, "video": recording,
               "evidence_folder": str(path.parent.resolve()), "settlement_frame": settlement.get("source_frame")}
        if not reading.samples:
            status = "同回合读到多个题目" if reading.ambiguous_texts else "只读到尚未确认的购买阶段题面"
            results.append({**row, "status": status, "readings": list(reading.ambiguous_texts or reading.carried_texts)})
            continue
        samples = reading.samples
        if reading.carried_texts:
            row["prior_buying_cards"] = list(reading.carried_texts)
        first, clue = samples[0]
        row = {**row, "clue": clue, "first_seen_seconds": first["seconds"], "first_frame": first.get("image"),
               "first_video_frame": first.get("video_frame")}
        before = reading.before
        if not before or before["seconds"] >= first["seconds"]:
            results.append({**row, "status": "缺少前一阶段的盘面"})
            continue
        row.update(before_seconds=before["seconds"], before_frame=before.get("image"),
                   before_video_frame=before.get("video_frame"))
        if not clue["reveals"] and (clue["value"] is not None or clue["bounds"]):
            results.append({**row, "status": "公共线索给出数值或等级"})
            continue
        wanted = expected_board_effects(clue)
        if "藏品图案" in wanted and "item_artwork" not in before:
            baseline = None
            if before.get("image") and (image_path := path.parent / before["image"]).is_file():
                image = cv2.imdecode(np.fromfile(image_path, np.uint8), cv2.IMREAD_COLOR)
                if image is not None and image.shape[:2] == (720, 1280):
                    cells, links = board(image)
                    baseline = {"item_artwork": board_artwork(image, {"cells": cells, "outline_links": links})}
            if baseline is None:
                frames = read_public_board_video(recording, before, artwork=True)
                try:
                    baseline = next(frames, None)
                finally:
                    frames.close()
            if baseline is None:
                results.append({**row, "status": "缺少可复核的图案基线"})
                continue
            before = {**before, "item_artwork": baseline["item_artwork"]}
        best = public_board_change(before, (event for event, _ in samples), wanted)
        if not best and wanted:
            anchors = {event["seconds"]: event for event, _ in (samples[0], samples[-1])}
            for anchor in anchors.values():
                frames = read_public_board_video(recording, anchor, artwork="藏品图案" in wanted)
                try:
                    best = public_board_change(before, frames, wanted)
                finally:
                    frames.close()
                if best:
                    row["repeat_source"] = "同题目录像补读"
                    break
        if not best:
            results.append({**row, "status": "缺少一致的连续盘面变化"})
            continue
        after, delta, confirmation = best
        checks = clue_settlement_checks(delta, settlement.get("items", []), grade_at)
        status = "连续画面读到所述变化" if confirmation == "连续重复" else "间歇重复读到所述变化"
        if clue_evidence_conflicts(clue, checks):
            status = "变化有多种可能来源或识别冲突"
        results.append({**row, "status": status, "after_seconds": after["seconds"], "after_frame": after.get("image"),
                        "after_video_frame": after.get("video_frame"),
                        "between_frames_seconds": round(after["seconds"]-before["seconds"], 2),
                        "repeat_mode": confirmation, "observed_left": delta["observed_effects"], **checks})
    return results


def audit_clue_effects(folder: Path, *, from_round: int = 1) -> dict:
    layouts = {match["match"]: match for match in audit_settlements(folder)["matches"]}
    trials, public_comparisons, by_declared_effect = [], [], defaultdict(Counter)
    sightings = defaultdict(set)
    for path in sorted(folder.glob("*/summary.json"), key=lambda file: match_order(file.parent.name)):
        if match_order(path.parent.name)[0] < from_round:
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        for stored in summary.get("clues", []):
            clue = effect(stored["text"])
            phase = stored.get("phase")
            if phase and clue["interpreted"]:
                sightings[phase].add(exploration_key(clue))
        settlement = layouts.get(path.parent.name, {})
        pieces = settlement.get("items", [])
        # Exclude grades inferred from another clue when verifying the image itself.
        grade_at = {(cell["row"], cell["column"]): cell["rarity"] for cell in layout_rarities(
            {"items": [p for p in pieces if not p.get("rarity_source")]}
        )}
        if summary.get("settlement"):
            public_comparisons.extend(audit_public_clues(path, summary.get("recording"), settlement, grade_at))
        for trial in summary.get("clue_trials", []):
            clue = effect(trial["clue"]["text"])
            requested = expected_board_effects(clue)
            observed = set(trial.get("observed_effects", []))
            answers = (trial.get("visible_result"), (trial.get("history_result") or {}).get("clue"))
            answer = next((item for item in answers if item and
                           (item.get("value") is not None or item.get("bounds"))), None)
            checks = clue_settlement_checks(trial, pieces, grade_at)
            if trial.get("evidence") in ("同阶段连续画面", "同阶段部分验证"):
                # A late reveal from another clue can appear in the same before/after pair.
                if clue_evidence_conflicts(clue, checks):
                    status = "变化有多种可能来源或识别冲突"
                elif requested and requested <= observed:
                    status = "已观察到所述盘面变化"
                else:
                    status = "仅观察到部分盘面变化"
            elif clue["metric"] and answer:
                status = "数值或等级回执"
            else:
                status = "待用连续画面复核"
            label = "、".join(clue["reveals"]) or clue["metric"] or "待解析"
            by_declared_effect[label][status] += 1
            trials.append({
                "match": path.parent.name, "round": trial["round"], "slot": trial["slot"],
                "source": Stage.BUY_CLUES.value, "clue": clue, "status": status,
                "answer": answer, "observed_left": sorted(observed),
                **checks,
                "evidence_folder": str(path.parent.resolve()), "before_frame": trial.get("before_frame"),
                "after_frame": trial.get("after_frame"), "settlement_frame": settlement.get("source_frame"),
                "video": summary.get("recording"), "video_seconds": trial.get("seconds"),
            })
    return {
        "data_folder": folder.name, "from_round": from_round, "trials_count": len(trials),
        "distinct_effects_visible_by_phase": {phase: len(keys) for phase, keys in sorted(sightings.items())},
        "status_by_effect": dict(by_declared_effect), "trials": trials,
        "public_by_status": dict(Counter(item["status"] for item in public_comparisons)),
        "public_comparisons": public_comparisons,
    }


def visible_seat(frame: np.ndarray, x: int, y: int, radius: int = 11) -> str | None:
    crop = frame[y-radius:y+radius+1, x-radius:x+radius+1]
    return dominant(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), SEAT_RANGES, .20)


def bid_chips(frame: np.ndarray, texts: list[Text], y: int) -> list[dict]:
    row = sorted(crop_text(texts, 895, y - 12, 1190, y + 13, .57), key=lambda t: t.x)
    bids = {}
    for i, item in enumerate(row):
        match = re.fullmatch(r"([1-4]P)([\d,，]*)", display_text(item.label))
        if match:
            price = number_value(match[2]) if match[2] else (
                number_value(row[i+1].label) if i + 1 < len(row) else None
            )
            if type(price) is int and price >= 100 and price % 100 == 0:
                bids[match[1]] = price
    # The seat badges use the same colors as the left-hand player list.
    # Recover chips whose tiny "3P"-style labels were missed by OCR.
    for item in row:
        x = round(item.x * 1280)
        price = number_value(item.label)
        if type(price) is not int or price < 100 or price % 100:
            continue
        for cx in (x-30, x-33, x-37, x-42):
            seat = visible_seat(frame, cx, y, 8)
            if seat:
                bids.setdefault(seat, price)
                break
    return [{"seat": seat, "amount": price} for seat, price in sorted(bids.items())]


def zero_price(frame: np.ndarray, y: int, reader: ScreenReader) -> bool:
    roi = frame[y-10:y+11, 992:1041]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(gray, 177, 255)
    x, _, width, height = cv2.boundingRect(mask)
    if not (4 <= x <= 14 and 6 <= width <= 15 and 8 <= height <= 18):
        return False
    _, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(hierarchy[0]) != 2 or not (hierarchy[0, :, 3] >= 0).any():
        return False
    text, score = reader.read_static_line(frame[y-13:y+13, 997:1016], scale=3)
    # The recognizer can read the small closed zero as a period or letter O.
    return text.lower() in ("0", "o", "。") and score >= .24


def rush_crown_seat(frame: np.ndarray) -> str | None:
    scores = []
    for i, y in enumerate((114, 227, 340, 454), 1):
        roi = cv2.cvtColor(frame[y-14:y+13, 114:148], cv2.COLOR_BGR2HSV)
        yellow = cv2.inRange(roi, (14, 115, 140), (44, 255, 255))
        scores.append((float((yellow > 0).mean()), f"{i}P"))
    scores.sort(reverse=True)
    return scores[0][1] if scores[0][0] > .12 and scores[0][0] - scores[1][0] > .07 else None


def clue_purchase_seats(frame: np.ndarray) -> dict[str, str]:
    result = {}
    rusher = rush_crown_seat(frame)
    for seat, y in enumerate((227, 340, 454), 2):
        label = f"{seat}P"
        if label == rusher:
            result[label] = "抢拍"
            continue
        hsv = cv2.cvtColor(frame[y-8:y+8, 121:142], cv2.COLOR_BGR2HSV)
        check = cv2.inRange(hsv, (40, 100, 65), (91, 255, 255))
        if cv2.countNonZero(check) >= 32:
            result[label] = "已结束"
            continue
        white = cv2.inRange(hsv, (0, 0, 135), (179, 65, 255))
        _, _, stats, centers = cv2.connectedComponentsWithStats(white)
        dots = sorted(float(x) for row,(x,y_pos) in zip(stats[1:], centers[1:], strict=True)
                      if 5 <= row[cv2.CC_STAT_AREA] <= 27 and 5 <= y_pos <= 11)
        if len(dots) == 3 and all(abs(x-expected) <= 2 for x,expected in zip(dots, (2.5, 10., 17.3), strict=True)):
            result[label] = "选购中"
    return result


def wait_for_clue_shoppers(data: dict) -> bool:
    timer = data.get("timer")
    return (data.get("phase") == Stage.BUY_CLUES.value and data.get("round") in (2, 3, 4)
            and "选购中" in data.get("purchase_seats", {}).values()
            and (type(timer) is not int or timer > 0))


def purchase_rush_detected(data: dict) -> bool:
    return (data.get("phase") == Stage.BUY_CLUES.value and data.get("round") in (2, 3, 4)
            and (bool(data.get("purchase_rush_announced")) or "抢拍" in data.get("purchase_seats", {}).values()))


def clue_continue_clock_allows(data: dict) -> bool:
    timer = data.get("timer")
    if type(timer) is int:
        return timer >= 3
    return not purchase_rush_detected(data)


def visible_purchase_slots(data: dict) -> int | None:
    count, capacity = data.get("clue_purchase_count"), data.get("clue_purchase_capacity")
    if type(count) is int and type(capacity) is int and 0 <= count <= capacity <= 3:
        return capacity - count
    return None


def rush_purchase_slots(data: dict, chosen: dict) -> int:
    if not purchase_rush_detected(data) or not (visible := visible_purchase_slots(data)):
        return 0
    own_attempts = sum(turn == data["round"] for turn, _ in chosen)
    return min(visible, max(0, data["clue_purchase_capacity"] - own_attempts))


def free_clue_before_rush(data: dict, offers: dict, choice: int) -> int:
    if not purchase_rush_detected(data):
        return choice
    free = [action for action,order in offers.items() if order.label == "免费" and order.price == 0]
    return min(free) if free and choice not in free else choice


def read_rush_nickname(frame: np.ndarray, texts: list[Text], reader: ScreenReader) -> str | None:
    names = crop_text(texts, 647, 337, 965, 374, .79)
    if names:
        return max(names, key=lambda item: item.confidence).label
    area = frame[332:378, 649:1050]
    mask = cv2.inRange(cv2.cvtColor(area, cv2.COLOR_BGR2GRAY), 220, 255)
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    glyphs = sorted((x, y, width, height) for x, y, width, height, pixels in stats[1:]
                    if pixels >= 14 and width >= 3 and height >= 3)
    if glyphs:
        # The game's lettering can render two hyphens without any characters OCR recognizes.
        if len(glyphs) == 2:
            first, second = glyphs
            gap = second[0] - first[0] - first[2]
            if (first[0] <= 14 and 0 <= gap <= 12 and abs(first[1]-second[1]) <= 2
                    and abs(first[2]-second[2]) <= 3
                    and all(3 <= height <= 8 and width >= 1.6*height for _, _, width, height in glyphs)):
                return "--"
        left = glyphs[0][0]
        top = min(y for x, y, width, height in glyphs)
        right = max(x+width for x, y, width, height in glyphs)
        bottom = max(y+height for x, y, width, height in glyphs)
        tight = area[max(0, top-5):bottom+5, max(0, left-5):right+5]
        name, score = reader.read_line(tight, scale=3)
        if name and score >= .75:
            return name
    name, score = reader.read_line(area, scale=2.5)
    return name if name and score >= .75 else None


def clue_stars(frame: np.ndarray, y: int) -> int | None:
    area = cv2.cvtColor(frame[y-40:y-15, 783:885], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(area, (12, 70, 150), (37, 255, 255))
    _, _, shapes, centers = cv2.connectedComponentsWithStats(mask)
    stars = sorted(float(center[0]) for (_, top, width, height, pixels), center in zip(shapes[1:], centers[1:])
                   if 1 <= top <= 8 and 10 <= width <= 17 and 11 <= height <= 19 and 50 <= pixels <= 120)
    count = len(stars)
    if 1 <= count <= 6:
        expected = (50 + 15*(index-(count-1)/2) for index in range(count))
        if all(abs(actual-target) <= 2.5 for actual, target in zip(stars, expected, strict=True)):
            return count

    # A yellow icon can touch the top tip of a star. Check below the icon using the fixed star spacing.
    lower = mask[8:19]
    columns = np.count_nonzero(lower, axis=0)
    matches = []
    for count in range(1, 7):
        positions = [round(50 + 15*(index-(count-1)/2)) for index in range(count)]
        if not all(columns[x-3:x+4].sum() >= 17 for x in positions):
            continue
        if columns[:positions[0]-7].sum() + columns[positions[-1]+8:].sum() <= 10:
            matches.append(count)
    return matches[0] if len(matches) == 1 else None


CLUE_PRICE_ANSWER = re.compile(r"(.*(?:为|是))([0-9][0-9,.]*)[。!]?$")
CLUE_PRICE_METRICS = frozenset(("价值", "总价值", "最高单件价值", "最低单件价值", "平均单件价值", PER_CELL_VALUE))


def malformed_clue_price(clue: dict) -> re.Match | None:
    if clue["value"] is None and clue["metric"] in CLUE_PRICE_METRICS:
        answer = CLUE_PRICE_ANSWER.fullmatch(clue["text"])
        if answer and any(sep in answer[2] for sep in (",", ".")):
            return answer
    return None


def reread_clue_price(frame: np.ndarray, labels: list[Text], clue: dict, reader: ScreenReader) -> dict:
    if (original := malformed_clue_price(clue)) is None:
        return clue
    last = labels[-1]
    y = round(last.y * 720)
    right = min(1202, max(948, round(last.x * 2560 - 894)))
    word, confidence = reader.read_static_line(frame[y-11:y+12, 898:right], scale=3)
    if confidence < .88:
        return clue
    candidate = effect("".join(label.label for label in labels[:-1]) + word)
    revised = CLUE_PRICE_ANSWER.fullmatch(candidate["text"])
    if revised is None or original[1] != revised[1] or re.sub(r"\D", "", original[2]) != re.sub(r"\D", "", revised[2]):
        return clue
    value = candidate["value"]
    if (type(value) not in (int, float) or not 0 <= value <= 100_000_000
            or type(value) is float and clue["metric"] not in ("平均单件价值", PER_CELL_VALUE)):
        return clue
    return {**candidate, "ocr_text":clue.get("ocr_text", clue["text"]), "numeric_source":"卡片数值局部复读"}


def reread_clue_fragment(frame: np.ndarray, clue: dict, reader: ScreenReader, button_y: int) -> dict:
    prefix = clue["text"].rstrip("。.!！")
    if not prefix.endswith(("的", "为", "是", "和", "、")) or ClueRule.read(clue) is not None:
        return clue
    region = frame[button_y-113:button_y-45, 894:1203]
    labels = clue_text_lines(reader.read_region(region), region.shape[0])
    if not labels or any(label.confidence < .85 for label in labels):
        return clue
    candidate = effect("".join(label.label for label in labels))
    if not candidate["text"].startswith(prefix) or ClueRule.read(candidate) is None:
        return clue
    return {**candidate, "ocr_text":clue.get("ocr_text", clue["text"]), "text_source":"卡片文字局部复读"}


def read_cards(frame: np.ndarray, texts: list[Text], stage: Stage,
               reader: ScreenReader, learned_metrics: dict[str, str] | None = None) -> list[dict]:
    items = []
    bases = CARD_Y[:1] if stage is Stage.PUBLIC_CLUES else CARD_Y
    for i, y in enumerate(bases, 1):
        labels = clue_text_lines(crop_text(texts, 896, y-111, 1202, y-49), frame.shape[0])
        if not labels:
            continue
        clue = effect("".join(t.label for t in labels))
        clue = reread_clue_price(frame, labels, clue, reader)
        clue = reread_clue_fragment(frame, clue, reader, y)
        if learned_metrics:
            clue = apply_learned_metric(clue, learned_metrics)
        label = next((t.label for t in crop_text(texts, 1066, y-17, 1192, y+18)
                      if t.label in ("免费", "购买", "竞价", "已获得", "已购买",
                                     "已领先", "被超越", "成交", "流拍", "已下架")), None)
        price = value_at(texts, (958, y-15, 1043, y+14))
        if label == "免费":
            price = 0 if zero_price(frame, y, reader) else None
        elif label in ("购买", "竞价") and type(price) is not int:
            price = read_clue_button_price(frame, y, reader)
        chips = bid_chips(frame, texts, y-35) if stage is Stage.AUCTION_CLUES else []
        if stage is Stage.AUCTION_CLUES and label not in AUCTION_CARD_LABELS and not chips:
            continue
        card = {"slot": i, "clue": clue, "displayed_price": price, "button": label, "visible_bids": chips}
        if label in ("免费", "购买", "竞价"):
            card["button_enabled"] = clue_button_is_bright(frame, y)
        if stage is Stage.BUY_CLUES and (stars := clue_stars(frame, y)) is not None:
            card["stars"] = stars
        items.append(card)
    return items


TOTALS_COLUMNS = {"总件数": 796, "总价值": 913, "平均单价": 1029, "总占格数": 1147}
TOTALS_SECTIONS = {"稀有度": "品质", "品质": "品质", "占格数": "占格数",
                   "品类": "品类", "类型": "品类", "全部": "全部"}


def totals_table_headers(texts: list[Text]) -> dict[str, float]:
    return {t.label: t.x * 1280 for t in crop_text(texts, 770, 110, 1205, 152)
            if t.label in TOTALS_COLUMNS and abs(t.x * 1280 - TOTALS_COLUMNS[t.label]) <= 25}


def table_rarity(icon: np.ndarray) -> str | None:
    hsv = cv2.cvtColor(icon, cv2.COLOR_BGR2HSV)
    if grade := dominant(hsv, RARITY_RANGES, .08):
        return grade
    # The C badge is gray and cannot be detected from a saturated hue.
    mask = ((hsv[:, :, 1] < 50) & (hsv[:, :, 2] > 150)).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        _, _, width, height = cv2.boundingRect(contour)
        if (20 <= width <= 27 and 19 <= height <= 27 and abs(width-height) <= 4
                and cv2.contourArea(contour) >= .65*width*height):
            return "C"
    return None


def table_zero_count(crop: np.ndarray) -> bool:
    mask = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 151, 255)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return False
    outer = [i for i, contour in enumerate(contours) if hierarchy[0, i, 3] < 0 and cv2.contourArea(contour) >= 5]
    if len(outer) != 1:
        return False
    _, top, width, height = cv2.boundingRect(contours[outer[0]])
    holes = [contour for i, contour in enumerate(contours)
             if hierarchy[0, i, 3] == outer[0] and cv2.contourArea(contour) >= 5]
    if len(holes) != 1 or not (8 <= width <= 14 and 13 <= height <= 21):
        return False
    _, hole_top, _, hole_height = cv2.boundingRect(holes[0])
    return hole_height >= .65*height and abs(hole_top+hole_height/2-top-height/2) <= 2


def read_totals_table(frame: np.ndarray, texts: list[Text], headers: dict[str, float],
                      reader: ScreenReader | None = None) -> list[dict]:
    if len(headers) < 3:
        return []
    columns = {**TOTALS_COLUMNS, **headers}
    values = [t for t in crop_text(texts, 756, 185, 1180, 642, .63)
              if re.fullmatch(r"[\d,.]+[KM]?|[？?]+", display_text(t.label), re.I)]
    sections = sorted((t.y * 720, TOTALS_SECTIONS[t.label]) for t in crop_text(texts, 702, 155, 780, 640, .76)
                      if t.label in TOTALS_SECTIONS)
    clusters = []
    for text in sorted(values, key=lambda t: t.y):
        if not clusters or (text.y - clusters[-1][0].y) * 720 > 11:
            clusters.append([])
        clusters[-1].append(text)
    rows = []
    missing_counts = []
    for line in clusters:
        y = round(sum(t.y * 720 for t in line) / len(line))
        result = {}
        for key, x in columns.items():
            matches = [t for t in line if abs(t.x * 1280 - x) <= 45]
            if matches:
                result[key] = display_text(min(matches, key=lambda t: abs(t.x * 1280-x)).label)
        if result:
            section = next((name for top, name in reversed(sections) if top < y), None)
            icon = frame[y-15:y+16, 710:745]
            result["scope"] = section
            if section == "品质":
                result["grade"] = table_rarity(icon)
            elif section == "占格数":
                mask = cv2.inRange(cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY), 223, 255)
                _, _, bounds, _ = cv2.connectedComponentsWithStats(mask, 8)
                count = sum(bool(4 <= w <= 8 and 4 <= h <= 8) for _, _, w, h, _ in bounds[1:])
                result["cells"] = count if count else None
            elif section == "品类":
                result["category_icon"] = category(frame[y-23:y+17, 704:752])
            if any(key in result and result[key] is not None for key in ("grade", "cells", "category_icon")):
                for column in ("总件数", "总占格数"):
                    value = result.get(column)
                    if value not in (None, "1"):
                        continue
                    x = round(columns[column])
                    crop = frame[y-13:y+12, x-22:x+23]
                    if table_zero_count(crop):
                        result[column] = "0"
                    elif value is None and reader is not None:
                        missing_counts.append((result, column, crop))
            rows.append(result)
    if reader is not None and missing_counts:
        readings = reader.read_blocks([(image, 3) for _, _, image in missing_counts], use_gpu=False)
        for (row, column, _), (word, score) in zip(missing_counts, readings, strict=True):
            if score >= .80 and re.fullmatch(r"\d{1,3}", word) and int(word) <= 120:
                row[column] = word
    return rows


def clue_tabs(frame: np.ndarray, texts: list[Text]) -> tuple[str | None, dict[str, Text]]:
    tabs = {name: find_text(texts, name, bounds) for name, bounds in (
        ("记录", (.56, .025, .68, .105)), ("表格", (.71, .025, .84, .105)),
    )}
    if any(tab is None for tab in tabs.values()):
        return None, {}
    fill = {}
    for name, text in tabs.items():
        x, y = round(text.x * 1280), round(text.y * 720)
        hsv = cv2.cvtColor(frame[y-17:y+18, x-38:x+39], cv2.COLOR_BGR2HSV)
        fill[name] = (cv2.inRange(hsv, (18, 100, 110), (45, 255, 255)) > 0).mean()
    selected = max(fill, key=fill.get)
    return (selected if fill[selected] > .35 else None), tabs


def clue_close_button(frame: np.ndarray) -> bool:
    hsv = cv2.cvtColor(frame[26:67, 1158:1227], cv2.COLOR_BGR2HSV)
    return dominant(hsv, {"close": (167, 13)}, .25) == "close"


def settlement_values(frame: np.ndarray, texts: list[Text]) -> dict:
    result = {
        "box_value": value_at(texts, (246, 312, 366, 347)),
        "winner_cost": value_at(texts, (410, 312, 516, 347)),
        "winner_net": value_at(texts, (315, 385, 469, 425)),
        "my_delta": None,
    }
    value, cost, net = (result[key] for key in ("box_value", "winner_cost", "winner_net"))
    if all(isinstance(amount, int) for amount in (value, cost, net)) and abs(net) == abs(value-cost):
        result["winner_net"] = value-cost
    seats = {x: visible_seat(frame, x, 512) for x in (289, 390, 491)}
    own_labels = [x for x, seat in seats.items() if seat == "1P"]
    center = own_labels[0] if len(own_labels) == 1 else None
    if center is not None:
        result["my_delta"] = value_at(texts, (center-34, 526, center+35, 551))
    elif set(seats.values()) == {"2P", "3P", "4P"}:
        result["my_delta"] = result["winner_net"]
    if center is not None and result["my_delta"]:
        # The minus can disappear from OCR when drawn in red against the dark panel.
        hsv = cv2.cvtColor(frame[526:551, center-34:center+35], cv2.COLOR_BGR2HSV)
        hue, saturation, brightness = cv2.split(hsv)
        ink = (saturation >= 105) & (brightness >= 76)
        red = np.count_nonzero(ink & ((hue <= 12) | (hue >= 169)))
        green = np.count_nonzero(ink & (hue >= 35) & (hue <= 92))
        if red >= 15 and red > 2*green:
            result["my_delta"] = -abs(result["my_delta"])
        elif green >= 15 and green > 2*red:
            result["my_delta"] = abs(result["my_delta"])
    if banner := find_text(texts, ("BIDWON", "BIDLOST", "BIDIOST"), (.35, .10, .65, .20)):
        result["own_won"] = banner.label == "BIDWON"
    if (find_text(texts, "无人问津", (.45, .155, .55, .216))
            and find_text(texts, "EMPTY", (.32, .43, .41, .49))
            and find_text(texts, "EMPTY", (.25, .53, .35, .59))):
        result["outcome"] = "无人问津"
        result["own_won"] = False
    return result


def settlement_animation_page(frame: np.ndarray) -> bool:
    footer = cv2.cvtColor(frame[527:550, 245:534], cv2.COLOR_BGR2HSV)
    _, saturation, brightness = cv2.split(footer)
    value_ink = (brightness >= 135) & ((saturation >= 115) | ((brightness >= 175) & (saturation <= 45)))
    return np.count_nonzero(value_ink) < 20


def observation(frame: np.ndarray, texts: list[Text], reader: ScreenReader,
                screen: Screen, *, final_bids: CachedFinalBids | None = None, read_history: bool = True,
                learned_metrics: dict[str, str] | None = None) -> dict:
    st = screen.stage
    timer = value_at(texts, (609, 19, 671, 65))
    result = {"phase": st.value, "round": screen.round_number, "timer": timer}
    tab, tabs = clue_tabs(frame, texts)
    table_headers = totals_table_headers(texts) if tabs or st in CLUE_PHASES or st is Stage.UNKNOWN else {}
    if tabs or len(table_headers) >= 3:
        result["tab"] = "表格" if len(table_headers) >= 3 else tab
        if not read_history:
            return result
        for text in crop_text(texts, 474, 19, 580, 64):
            if match := re.fullmatch(r"第([1-4])回合", text.label):
                result["round"] = int(match[1])
        if result["tab"] == "表格":
            result["totals_table"] = read_totals_table(frame, texts, table_headers, reader)
            return result
        history = crop_text(texts, 707, 108, 1207, 652, .65)
        titles = sorted(history, key=lambda t: t.y)
        joined = []
        for t in titles:
            s = display_text(t.label)
            if "线索" in s or "抢拍" in s or joined:
                if joined and t.y * 720 - joined[-1][0] < 25:
                    joined[-1] = (t.y * 720, joined[-1][1] + s)
                else:
                    joined.append((t.y * 720, s))
        result["history"] = [effect(s) for _, s in joined if "线索" in s or "抢拍" in s]
        for _, line in joined:
            match = re.search(r"本回合可免费额外选购(\d+)条线索.*?本局共(\d+)条", line)
            if match:
                result["free_clues_last_announced"] = {"available": int(match[1]), "per_match": int(match[2])}
                break
        return result

    announce = [display_text(t.label) for t in crop_text(texts, 150, 55, 1160, 630, .67)
                if ("抢拍" in t.label or "提前竞拍" in t.label)
                and t.label not in ("提前竞拍", "抢拍")]
    if announce:
        result["rush_notice"] = announce
        for text in announce:
            seat = re.search(r"([1-4]P).*?(?:抢拍|提前竞拍)", text)
            if seat:
                result["rush_visible_seat"] = seat[1]
        if find_text(texts, "抢拍者", (.47, .38, .65, .49)):
            if nickname := read_rush_nickname(frame, texts, reader):
                result["rush_nickname"] = nickname
    if st in BOARD_PHASES or st is Stage.RUSH:
        result["wallet"] = value_at(texts, (967, 18, 1108, 74))
        investments = next((re.search(r"本局投入([0-9,，]+)", t.label)
                            for t in crop_text(texts, 820, 103, 1135, 142)
                            if re.search(r"本局投入([0-9,，]+)", t.label)), None)
        result["this_round_spent"] = number_value(investments[1]) if investments else value_at(
            texts, (983, 106, 1100, 143))
        estimates = sorted(crop_text(texts, 305, 110, 590, 144, .63), key=lambda t: t.x)
        band = display_text("".join(t.label for t in estimates))
        if match := re.search(r"([\d,]+)[~～–—-]([\d,]+)", band):
            low, high = (number_value(n) for n in match.groups())
            if low is not None and high is not None and low <= high:
                result["estimate"] = [low, high]
        result.update(board_view(frame, artwork=st in CLUE_PHASES))
    if st is Stage.LOBBY:
        result["lobby_bankroll"] = lobby_bankroll(texts)
    if st in CLUE_PHASES:
        result["clues"] = read_cards(frame, texts, st, reader, learned_metrics)
        if st is Stage.BUY_CLUES:
            if screen.round_number in (2, 3, 4):
                result["purchase_seats"] = clue_purchase_seats(frame)
            for item in crop_text(texts, 805, 596, 1183, 640, .70):
                if match := re.search(r"本轮已购(\d+)/(\d+)", display_text(item.label)):
                    count, capacity = map(int, match.groups())
                    result.update(clue_purchase_count=count, clue_purchase_capacity=capacity)
                    break
        if find_text(texts, "提前竞拍", (.45, .90, .59, .98)):
            result["rush_fee_displayed"] = value_at(texts, (428, 653, 529, 700))
    if st is Stage.RUSH:
        result["rush_visible_seat"] = rush_crown_seat(frame)
        result["rush_fee_displayed"] = value_at(texts, (428, 653, 529, 700))
        result["rush_notice"] = [
            display_text(t.label) for t in crop_text(texts, 895, 169, 1175, 253)
        ]
    if st is Stage.FINAL:
        panel, ranks = final_bids.read(frame) if final_bids is not None else reader.read_final(frame, FINAL_ROWS)
        result["my_bid_panel"] = asdict(panel)
        result["leaderboard"] = []
        for i, y in enumerate(FINAL_ROWS, 1):
            result["leaderboard"].append({
                "rank": i, "seat": visible_seat(frame, 1170, y),
                "amount": ranks[y] if ranks[y] is not None else value_at(texts, (1034, y-17, 1150, y+19)),
            })
    if st is Stage.SETTLEMENT:
        result["settlement"] = settlement_values(frame, texts)
        result["settlement_ready"] = settlement_totals_visible(texts)
    return result


def fill_bid_controls(frame: np.ndarray, reader: ScreenReader, data: dict, room: str,
                      previous: dict) -> None:
    current = read_bid_increments(frame, reader)
    increments = {**previous.get("bid_increments", {}), **current}
    if increments:
        data["bid_increments"] = increments
    panel = data["my_bid_panel"]
    if room == "新贵场":
        panel["raise_enabled"] = current.get("small") == 250_000 and button_text_is_bright(frame, "+250,000")
        panel["jump_enabled"] = current.get("large") == 1_000_000 and button_text_is_bright(frame, "+1,000,000")
    elif room == "富豪场":
        if panel["amount"] is None:
            digits, confidence = reader.read_static_line(frame[WIDE_BID_AMOUNT_IMAGE])
            panel["amount"] = bid_number(digits.lstrip(":：")) if confidence >= .86 else None
        panel["raise_enabled"] = bool(current.get("small")) and button_text_is_bright(frame, "小幅加价")
        panel["jump_enabled"] = bool(current.get("large")) and button_text_is_bright(frame, "大幅加价")


class Trace:
    def __init__(self, folder: Path, keep_evidence: bool, *, video_path: Path | None = None, room: str = "大众场",
                 learned_metrics: dict[str, str] | None = None, record_video: bool = True):
        self.folder = folder
        self.record_video = record_video
        self.video_path = video_path if record_video else None
        self.room = room
        self.learned_metrics = learned_metrics
        self.recording_written: tuple[int, float] | None = None
        self.recording_verification: dict | None = None
        self.folder.mkdir(parents=True, exist_ok=False)
        self.keep_evidence = keep_evidence
        self.stream = (folder / "events.jsonl").open("x", encoding="utf-8")
        self.video_frames = {}
        self.previous = {}
        self.first = {}
        self.clues = {}
        self.clue_decisions = []
        self.clue_decision_keys = set()
        self.clue_bids = {}
        self.rushes = {}
        self.pending_rusher = None
        self.visible_board = {}
        self.artwork_index = current_artwork_index()
        self.artwork_catalog = None
        self.artwork_pending = {}
        self.artwork_matches = {}
        self.category_votes: CategoryVotes = {}
        self.board_memory = BoardClueMemory()
        self.final_board_started_at = None
        self.first_final_board = None
        self.final_ranking = []
        self.final_ranking_at = None
        self.final_ranking_count = 0
        self.first_visible_own_bid = None
        self.settlement = None
        self.settlement_frame = None
        self.settlement_skip_sent = False
        self.lobby_start = None
        self.lobby_return = None
        self.lobby_role = None
        self.round_started = False
        self.match_opening_deferred = None
        self.tested_clues = set()
        self.clue_trials = []
        self.model_bids = []
        self.model_clues = []
        self.clue_review = None
        self.clue_withdrawal_review = None
        self.clue_spending = None
        self.ocr_usage = None
        self.touch_transport = None
        self.touch_send_ms = None
        self.count = 0
        self.final_heartbeat_samples = 0
        self.final_opening_terms: Counter = Counter()
        self.purchase_limits: Counter = Counter()
        self.rush_prices: dict[int, Counter] = defaultdict(Counter)
        self.last_final_record_at = -float("inf")
        self.last_final_timer = None
        self.table_repeat_since = None
        self.public_repeat_since = None
        self.offer_panel_first = {}
        self.offer_panels_confirmed = set()

    def __enter__(self):
        return self

    def save_summary(self, summary: dict) -> None:
        path = self.folder / "summary.json"
        pending = path.with_suffix(".tmp")
        pending.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        pending.replace(path)

    def recording_started(self, path: Path) -> None:
        self.video_path = path
        self.save_summary({"recording": str(path.resolve()), "recording_status": "录制中"})

    def record_artwork(self, at: float, data: dict, frame: np.ndarray, *, unread_seconds: float = 0.) -> list[dict]:
        if self.artwork_index is None or "item_artwork" not in data:
            return []
        previous = self.artwork_pending
        if unread_seconds:
            previous = {position: match for position, match in previous.items() if at-match[1] <= unread_seconds}
        self.artwork_pending = previous.copy() if unread_seconds else {}
        capture = next(((field, data[field]) for field in ("video_frame", "capture_ns")
                        if type(data.get(field)) is int), None)
        identified = []
        for item in data["item_artwork"]:
            position = BoardClueMemory.rectangle(item)
            if position in self.artwork_matches:
                continue
            rarity = board_item_rarity(item, data["cells"])
            feature = item_texture(board_item_region(frame, item, 4))
            if rarity is None or feature is None:
                continue
            prior = previous.get(position)
            if prior and prior[0][0] != rarity:
                self.artwork_pending.pop(position, None)
                prior = None
            result = self.artwork_index.recognize(feature, position[2:], rarity)
            if result is None:
                continue
            identity = (result.category if self.artwork_index.category_consensus and result.settlement_price is None
                        else result.template_index)
            key = rarity, identity
            if prior and prior[0] == key:
                if at-prior[1] < .20 or prior[2]() is frame or (capture is not None and capture == prior[3]):
                    self.artwork_pending[position] = prior
                    continue
                if self.artwork_catalog is None:
                    self.artwork_catalog = read_catalog(CATALOG_PATH)
                prices = sorted({candidate.price for candidate in self.artwork_catalog.get(position[2:], ())
                                 if candidate.rarity == rarity
                                 and (not result.category or candidate.category == result.category)})
                recorded_price = result.settlement_price if result.settlement_price in prices else None
                if not prices or (not result.category and recorded_price is None):
                    continue
                match = {**item, "rarity": rarity, "category": result.category or None,
                         "similarity": round(result.similarity, 3), "margin": round(result.margin, 3),
                         "reference_matches": result.reference_matches,
                         "catalog_price_candidates": prices,
                         "first_seen_seconds": round(prior[1], 2), "verified_seconds": round(at, 2)}
                if recorded_price is not None:
                    match.update(price_from_settlements=recorded_price, price_reference_matches=result.price_references)
                self.artwork_matches[position] = match
                self.artwork_pending.pop(position, None)
                identified.append(match)
            else:
                self.artwork_pending[position] = key, at, ref(frame), capture
        return identified

    def recovered_board_clues(self, layout: dict | None, catalog: dict, totals: dict[Scope, int]) -> dict | None:
        if self.first_final_board is None:
            return None
        at, board_view = self.first_final_board
        rectangle = self.board_memory.rectangle
        current = {rectangle(item): item for item in price_shapes(board_view, catalog) if item["candidates"]}
        revealed = {rectangle(item): item for item in (layout or {}).get("items", [])}
        clues = []
        pieces = self.board_memory.items(board_view, catalog, include_unpriced_artwork=True, confirmed_totals=totals)
        for item in pieces:
            rect = (*item.anchor, *item.shape)
            prior = current.get(rect, {})
            added = [name for name in ("rarity", "category") if getattr(item, name) and not prior.get(name)]
            if item.known_price is not None:
                added.append("known_price")
            if rect in current and not added:
                continue
            if rect not in current:
                added.insert(0, "shape")
            settled_item = revealed.get(rect, {})
            clues.append({**asdict(item), "recovered": added,
                          "first_shape_seen_at": round(self.board_memory.first_shape[rect], 2)
                          if rect in self.board_memory.first_shape else None,
                          "settlement_shape_matches": rect in revealed if layout is not None else None,
                          "settlement_rarity": settled_item.get("rarity"),
                          "category_in_settlement_layout": settled_item.get("category")})
        blocked = []
        if totals and self.artwork_matches:
            used_prices = {item.anchor for item in pieces if item.known_price is not None}
            for item in self.board_memory.items(board_view, catalog, include_unpriced_artwork=True):
                if item.known_price is not None and item.anchor not in used_prices:
                    blocked.append({**asdict(item), "reason": "与已确认的分组总价值冲突"})
        return {"final_board_seconds": round(at, 2), "recovered_items": clues,
                "artwork_price_conflicts": blocked}

    def __exit__(self, *_):
        self.stream.close()
        with (self.folder / "events.jsonl").open(encoding="utf-8") as saved:
            observations = [json.loads(line) for line in saved]
        openings = clue_auction_openings(observations, max_increment=1000 if self.room == "大众场" else None)
        public_records = []
        for reading in public_clue_reads(observations):
            item = {"round": reading.round_number}
            if reading.samples:
                event, clue = reading.samples[0]
                item.update(clue=clue, seconds=event["seconds"], frame=event.get("image"),
                            video_frame=event.get("video_frame"))
            if reading.carried_texts:
                item["discarded_purchase_cards"] = list(reading.carried_texts)
            if reading.ambiguous_texts:
                item["ambiguous_texts"] = list(reading.ambiguous_texts)
            public_records.append(item)
        table_transcript = RecordedClues(use_totals_table=True)
        reached_final = False
        for event in observations:
            reached_final |= event["phase"] == Stage.FINAL.value
            if not reached_final:
                table_transcript.observe(event)
            elif award := event.get("auction_award"):
                table_transcript.observe({"auction_award":award, "seconds":event["seconds"]})
        confirmed_table = []
        for scope, metric, number in table_transcript.confirmed_table_values():
            raw, rounding = next(iter(table_transcript.table_readings[scope, metric]))
            confirmed_table.append({"scope": scope, "metric": metric, "displayed_value": raw,
                                    "display_rounding_unit": rounding, "value_for_estimation": number})
        layout = None
        reveal = None
        catalog = self.artwork_catalog
        if catalog is None:
            catalog = read_catalog(CATALOG_PATH) if self.first_final_board is not None or self.settlement_frame else {}
        if self.settlement_frame and self.settlement and self.settlement["my_delta"] is not None:
            path = self.folder / self.settlement_frame
            if path.is_file():
                picture_bytes = np.fromfile(path, np.uint8)
                reveal = cv2.imdecode(picture_bytes, cv2.IMREAD_COLOR)
                if reveal is not None:
                    layout = settlement_layout(reveal)
        if self.video_path and self.recording_written is not None:
            count, fps = self.recording_written
            settlement_event = next((event for event in observations
                                     if self.settlement_frame and event.get("image") == self.settlement_frame), None)
            settlement_index = (settlement_event or {}).get("video_frame")
            settlement_link = ("同帧索引" if type(settlement_index) is int else
                               "待定位" if self.settlement_frame else None)
            if settlement_event is not None and settlement_link == "待定位":
                if reveal is None:
                    reference_file = self.folder/self.settlement_frame
                    if reference_file.is_file():
                        reveal = cv2.imdecode(np.fromfile(reference_file, np.uint8), cv2.IMREAD_COLOR)
                settlement_index = match_settlement_video_frame(
                    self.video_path, reveal, settlement_event, observations, fps, count)
                settlement_link = "录像画面匹配" if type(settlement_index) is int else "待定位"
            self.recording_verification = verify_recording(self.video_path, expected_frames=count,
                                                           expected_fps=fps, settlement_frame=settlement_index)
            if settlement_link:
                self.recording_verification["settlement_link"] = settlement_link
            if layout is not None and self.recording_verification["readable"] and type(settlement_index) is int:
                recover_settlement_geometry(layout, self.video_path, settlement_index, fps, reveal)
                recover_settlement_rarities(layout, self.video_path, settlement_index, fps)
                if layout.get("geometry_video_frames") or any(piece.get("rarity_video_frames") for piece in layout["items"]):
                    layout["settlement_frame_sha256"] = sha256(picture_bytes).hexdigest()
        if layout is not None:
            settlement_categories(layout, self.category_votes, catalog)
            checked = {(c["row"], c["column"]): c["rarity"] for c in layout_rarities(layout)}
            for trial in self.clue_trials:
                readings = trial["new_rarity_labels"]
                trial["settlement_rarity_check"] = [
                    {**c, "settlement_rarity": checked.get((c["row"], c["column"]))} for c in readings
                ]
        unparsed = {key: {**clue, "observations": 0} for key, clue in self.clues.items()
                    if ClueRule.read(clue) is None}
        counted = set()
        for event in observations if unparsed else ():
            sources = [(event["phase"], card["clue"], card["slot"]) for card in event.get("clues", [])]
            sources += [("已有线索", clue, None) for clue in event.get("history", [])]
            for source, clue, slot in sources:
                key = source, clue["text"]
                when = event["seconds"]
                if key not in unparsed or (key, when) in counted:
                    continue
                counted.add((key, when))
                record = unparsed[key]
                if not record["observations"]:
                    record.update(first_seen_seconds=when, video_frame=event.get("video_frame"),
                                  round=event.get("round"), slot=slot)
                record["observations"] += 1
        recovered_fragments = recovered_clue_fragments(observations, unparsed) if unparsed else {}
        price_rereads = {}
        for event in observations:
            for card in event.get("clues", ()):
                clue = card["clue"]
                if clue.get("numeric_source"):
                    key = event["phase"], clue["ocr_text"]
                    price_rereads.setdefault(key, {"phase":event["phase"], "frame":event.get("image"), **clue})
        direct_numbers = tuple(table_transcript.confirmed_numbers())
        direct_totals = {scope:value for scope, metric, value in direct_numbers
                         if scope is not None and metric == "总价值" and type(value) is int}
        summary = {
            "room": self.room,
            "events": self.count + self.final_heartbeat_samples, "final_heartbeat_samples": self.final_heartbeat_samples,
            "clues": list(self.clues.values()),
            "public_clues": public_records,
            "visible_clue_bids": list(self.clue_bids.values()),
            "clue_auction_openings": [{"round": key[0], "slot": key[1], **row} for key, row in sorted(openings.items())],
            "rushes": list(self.rushes.values()),
            "last_visible_final_ranking": self.final_ranking,
            "last_visible_final_ranking_at_seconds": self.final_ranking_at,
            "first_visible_own_bid": self.first_visible_own_bid,
            "settlement": self.settlement,
            "settlement_frame": self.settlement_frame,
            "settlement_skip_sent": self.settlement_skip_sent,
            "settlement_layout": layout,
            "board_clue_recovery": self.recovered_board_clues(layout, catalog, direct_totals),
            "identified_item_artwork": list(self.artwork_matches.values()),
            "lobby_bankroll_start": self.lobby_start, "lobby_bankroll_return": self.lobby_return,
            "lobby_role": self.lobby_role,
            "tested_clues": sorted(self.tested_clues),
            "recorded_table_values": confirmed_table,
            "confirmed_direct_clue_values": [{"scope":scope,"metric":metric,"value":value}
                                             for scope, metric, value in direct_numbers],
            "confirmed_selector_clues": [{"phase":phase,"round":turn,"slot":slot,"selector":kind,"metric":metric,"value":value}
                                          for phase, turn, slot, kind, metric, value in table_transcript.confirmed_selectors()],
            "clue_trials": self.clue_trials,
            "clue_decisions": self.clue_decisions,
            "model_bids": self.model_bids,
            "model_clues": self.model_clues,
            "unparsed_clues": [record for key, record in unparsed.items() if key not in recovered_fragments],
            "recovered_clue_fragments": list(recovered_fragments.values()),
            "clue_price_ocr": {"reread": list(price_rereads.values()),
                               "unresolved": [clue for key,clue in self.clues.items()
                                              if key not in price_rereads and malformed_clue_price(clue)]},
        }
        if self.settlement_frame:
            from mumu_auction_role_vision import public_seat_roles

            summary["public_seat_roles"] = public_seat_roles(self.folder, observations, self.lobby_role)
            summary["clue_cost_receipt"] = clue_cost_receipt(observations, self.clue_trials,
                                                           self.model_clues, self.rushes.values())
            box = (self.settlement or {}).get("box_value")
            if type(box) is int and box > 0:
                summary["clue_metric_checks"] = numeric_checks(observations, box, layout or {}, catalog)
                summary["clue_catalog_audit"] = 2 if catalog else 0
        if self.clue_review:
            summary["clue_review"] = self.clue_review
        if self.clue_withdrawal_review:
            summary["clue_withdrawal_review"] = self.clue_withdrawal_review
        if self.final_opening_terms:
            (opening, step, jump, attempts), repeats = self.final_opening_terms.most_common(1)[0]
            if repeats >= 2:
                summary["final_bid_terms"] = {"opening":opening, "step":step, "jump":jump, "attempts":attempts, "observations":repeats}
        if self.purchase_limits:
            summary["clue_purchase_capacity"] = self.purchase_limits.most_common(1)[0][0]
        if self.rush_prices:
            summary["visible_rush_fees"] = {round_:prices.most_common(1)[0][0] for round_,prices in self.rush_prices.items()}
        if self.video_path and self.video_path.is_file():
            summary["recording"] = str(self.video_path.resolve())
        if not self.record_video:
            summary["recording_enabled"] = False
        if self.recording_verification is not None:
            summary["recording_verification"] = self.recording_verification
        if self.ocr_usage is not None:
            summary["ocr_usage"] = self.ocr_usage
        if self.clue_spending is not None:
            summary["clue_spending"] = self.clue_spending
        if self.touch_transport is not None:
            summary["touch_transport"] = self.touch_transport
        if self.touch_send_ms:
            summary["touch_send_ms"] = self.touch_send_ms
        self.save_summary(summary)

    def remember_clue_decision(self, seconds: float, data: dict, free_left: int, choice: int, offers: dict,
                               evaluation: dict, *, model_choice: int) -> None:
        timer = data.get("timer")
        legal = evaluation.get("legal", {})
        names = {card["slot"]:card["clue"]["text"] for card in data.get("clues", ())}
        menu = tuple((action, order.price, names.get(order.slot)) for action,order in sorted(offers.items()))
        rusher = next((seat for seat,status in data.get("purchase_seats", {}).items() if status == "抢拍"), None)
        announced = bool(data.get("purchase_rush_announced"))
        key = (data.get("round"), data["phase"], timer//5 if type(timer) is int else None,
               free_left, model_choice, choice, menu, rusher, announced, evaluation.get("board_item_count"))
        if key in self.clue_decision_keys:
            return
        self.clue_decision_keys.add(key)
        self.clue_decisions.append({"seconds":round(seconds, 2), "round":data.get("round"), "phase":data["phase"],
                                    "timer":timer, "free_left":free_left, "spent":data.get("this_round_spent"),
                                    "menu":[{"action":action,"price":price,"text":text} for action,price,text in menu],
                                    "eligible":legal, "choice":choice, "model_choice":model_choice,
                                    "rusher":rusher, "rush_announced":announced, "estimate":evaluation.get("estimate"),
                                    "evidence":evaluation.get("evidence"), "turns_left":evaluation.get("turns_left"),
                                    "board_item_count":evaluation.get("board_item_count"),
                                    **{name:evaluation[name] for name in ("model_scores", "purchase_rank_scores")
                                       if evaluation.get(name)}})

    def add(self, at: float, data: dict, frame: np.ndarray, action: str | None = None) -> dict:
        source = data["phase"]
        self.round_started |= source in PLAYED_PHASE_VALUES
        if type(data.get("clue_purchase_capacity")) is int:
            self.purchase_limits[data["clue_purchase_capacity"]] += 1
        if type(data.get("round")) is int and type(data.get("rush_fee_displayed")) is int:
            self.rush_prices[data["round"]][data["rush_fee_displayed"]] += 1
        if identified := self.record_artwork(at, data, frame, unread_seconds=ARTWORK_RECHECK_SECONDS):
            data = {**data, "item_artwork_matches": identified}
            action = action or "藏品图案识别"
        if self.settlement is None and "cells" in data:
            observe_board_categories(self.category_votes, at, data["cells"])
            self.board_memory.observe(data, at)
            if source == Stage.FINAL.value:
                if self.final_board_started_at is None:
                    self.final_board_started_at = at
                    self.first_final_board = at, data
                if (data["cells"] and not self.first_final_board[1]["cells"]
                        and at-self.final_board_started_at <= 2.5):
                    self.first_final_board = at, data
        if bid := data.get("model_bid"):
            self.model_bids.append({"seconds": round(at, 2), **bid})
        if clue_choice := data.get("model_clue"):
            self.model_clues.append({"seconds": round(at, 2), **clue_choice})
        if (lobby := data.get("lobby_bankroll")) and lobby["wallet"] is not None:
            if self.round_started:
                self.lobby_return = lobby
            else:
                self.lobby_start = lobby
        for card in data.get("clues", []):
            clue = card["clue"]
            self.clues[(source, clue["text"])] = {"phase": source, **clue}
            slot = clue_bid_slot(data, card["slot"])
            if slot is None:
                continue
            key = data["round"], source, slot
            if card["displayed_price"] is not None:
                self.first.setdefault(key, (at, card["displayed_price"],
                                             bool(card["visible_bids"]), data["timer"]))
            if key in self.first:
                first_at, price, had_bid, timer = self.first[key]
                card["first_seen"] = {"seconds": round(first_at, 2), "price": price,
                                      "timer": timer, "bid_seen": had_bid}
            for bid in card["visible_bids"]:
                identity = data["round"], slot, bid["seat"], bid["amount"]
                self.clue_bids.setdefault(identity, {
                    "seconds": round(at, 2), "round": data["round"], "slot": slot,
                    "first_seen": card.get("first_seen"), "next_button_price": card["displayed_price"], **bid,
                })
        for clue in data.get("history", []):
            if not clue["text"].startswith("本回合可免费额外选购"):
                self.clues[("已有线索", clue["text"])] = {"phase": "已有线索", **clue}
            if clue["metric"] and (clue["value"] is not None or clue["bounds"]):
                for trial in self.clue_trials:
                    if metric_key(clue) == metric_key(trial["clue"]) and "history_result" not in trial:
                        trial["history_result"] = {"seconds": round(at, 2), "clue": clue}
                        self.tested_clues.add(exploration_key(trial["clue"]))
        if result := data.get("settlement"):
            if data.get("settlement_ready") is True and complete_settlement(result):
                if not self.settlement or result["my_delta"] is not None or self.settlement["my_delta"] is None:
                    if result != self.settlement or self.settlement_frame is None:
                        self.settlement = result
                        self.settlement_frame = f"frame-{self.count+1:04}.jpg"
        if data.get("rush_nickname"):
            self.pending_rusher = data["rush_nickname"]
        if source == Stage.RUSH.value or (source == Stage.RUSH_NOTICE.value and data["round"] in (1, 2, 3, 4)):
            rush = self.rushes.setdefault(data["round"], {"round": data["round"], "seconds": round(at, 2)})
            for name, value in (
                ("seat", data.get("rush_visible_seat")), ("fee", data.get("rush_fee_displayed")),
                ("visible_nickname", self.pending_rusher),
            ):
                if value is not None:
                    rush.setdefault(name, value)
        if leaderboard := data.get("leaderboard"):
            panel = data.get("my_bid_panel") or {}
            increments = data.get("bid_increments") or {}
            terms = panel.get("amount"), increments.get("small"), increments.get("large"), panel.get("attempts_left")
            by_seat = {entry.get("seat"):entry.get("amount") for entry in leaderboard}
            if (panel.get("highest") == 0 and panel.get("confirm_enabled")
                    and set(by_seat) == {"1P", "2P", "3P", "4P"} and all(price == 0 for price in by_seat.values())
                    and all(type(price) is int and price > 0 for price in terms)):
                self.final_opening_terms[terms] += 1
            known = {entry["seat"] for entry in leaderboard
                     if entry["seat"] is not None and entry["amount"] is not None}
            if len(known) >= max(1, self.final_ranking_count):
                self.final_ranking = leaderboard
                self.final_ranking_at = round(at, 2)
                self.final_ranking_count = len(known)
            attempts = data.get("my_bid_panel", {}).get("attempts_left")
            own_bid = next((entry["amount"] for entry in leaderboard if entry.get("seat") == "1P"), None)
            if self.first_visible_own_bid is None and attempts in (0, 1, 2, 3, 4) and own_bid:
                self.first_visible_own_bid = {"seconds": round(at, 2), "amount": own_bid,
                                              "attempts_left": attempts, "image": f"frame-{self.count+1:04}.jpg"}
                action = action or "观察到1P已有出价"
        stable = {k: v for k, v in data.items() if k != "timer"}
        confirm_offer_panel = False
        turn = data.get("round")
        offer_key = source, turn
        if (not action and type(turn) is int and "tab" not in data and offer_key not in self.offer_panels_confirmed
                and source in (Stage.BUY_CLUES.value, Stage.AUCTION_CLUES.value)):
            buttons = {"免费", "购买"} if source == Stage.BUY_CLUES.value else AUCTION_CARD_LABELS
            cards = data.get("clues", ())
            if len(cards) == 3 and {card["slot"] for card in cards} == {1, 2, 3} and all(
                    card["button"] in buttons and ClueRule.read(card["clue"]) is not None for card in cards):
                panel = tuple(sorted((card["slot"], card["clue"]["text"]) for card in cards))
                first = self.offer_panel_first.get(offer_key)
                if first is None or first[0] != panel:
                    self.offer_panel_first[offer_key] = panel, at, ref(frame)
                elif at-first[1] >= .25 and first[2]() is not frame:
                    self.offer_panels_confirmed.add(offer_key)
                    confirm_offer_panel = True
        if stable != self.previous:
            self.table_repeat_since = at if data.get("totals_table") else None
            self.public_repeat_since = (at if source == Stage.PUBLIC_CLUES.value and data.get("clues")
                                        and "cells" in data and "tab" not in data else None)
        elif (not action and self.table_repeat_since is not None and at-self.table_repeat_since >= .25):
            action = "表格数值重复确认"
            self.table_repeat_since = None
        elif (not action and self.public_repeat_since is not None and at-self.public_repeat_since >= .25):
            action = "公共线索盘面重复确认"
            self.public_repeat_since = None
        if self.previous == stable and not action and not confirm_offer_panel:
            # Keep timing evidence even while the offer and buttons look identical.
            final_zero = data.get("timer") == 0 and self.last_final_timer != 0
            if source == Stage.FINAL.value and (at - self.last_final_record_at >= .16 or final_zero):
                quote_keys = ("phase", "round", "timer", "my_bid_panel", "leaderboard", "wallet", "this_round_spent",
                              "estimate", "bid_increments")
                if "my_bid_panel" in data:
                    self.write({"seconds": round(at, 2), "final_heartbeat": True,
                                **{key: data[key] for key in quote_keys if key in data}}, frame)
                    self.last_final_record_at = at
                    self.last_final_timer = data.get("timer")
                    self.final_heartbeat_samples += 1
            return data
        event = {"seconds": round(at, 2), **data}
        if confirm_offer_panel:
            event["offer_panel_confirmation"] = True
        if action:
            event["action"] = action
        if "cells" in data:
            changes = [c for c in data["cells"] if c != self.visible_board.get((c["row"], c["column"]))]
            if changes:
                event["new_or_changed_cells"] = changes
            self.visible_board = {(c["row"], c["column"]): c for c in data["cells"]}
        self.count += 1
        if self.keep_evidence or action or data.get("settlement") or data.get("rush_notice"):
            name = f"frame-{self.count:04}.jpg"
            cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 91])[1].tofile(self.folder / name)
            event["image"] = name
        self.write(event, frame)
        self.previous = stable
        if source == Stage.FINAL.value:
            self.last_final_record_at = at
            self.last_final_timer = data.get("timer")
        return data

    def remember_video_frame(self, frame: np.ndarray, index: int) -> None:
        self.video_frames[id(frame)] = ref(frame), index
        if len(self.video_frames) > 60:
            self.video_frames.pop(next(iter(self.video_frames)))

    def write(self, event: dict, frame: np.ndarray) -> None:
        if (entry := self.video_frames.get(id(frame))) and entry[0]() is frame:
            event["video_frame"] = entry[1]
        self.stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        self.stream.flush()


def significant(frame, previous) -> bool:
    # Suppress minor animation while keeping the clock out of the proxy.
    if previous is None:
        return True
    return float(cv2.absdiff(frame, previous).mean()) >= 2.6


def match_settlement_video_frame(path: Path, reference: np.ndarray | None, observation: dict,
                                 observations: list[dict], fps: float, frame_count: int) -> int | None:
    """Link a settlement screenshot taken between periodic video captures."""
    if reference is None or reference.shape[:2] != (720, 1280):
        return None
    at = observation["seconds"]
    anchor = min((event for event in observations if type(event.get("video_frame")) is int),
                 key=lambda event: abs(event["seconds"]-at), default=None)
    estimate = round(at*fps) if anchor is None else anchor["video_frame"]+round((at-anchor["seconds"])*fps)
    radius = round(1.2*fps)
    start, stop = max(0, estimate-radius), min(frame_count, estimate+radius+1)
    if start >= stop:
        return None
    fields = (np.s_[311:353, 234:528], np.s_[383:426, 300:471], np.s_[503:553, 252:528])
    known = tuple(cv2.cvtColor(reference[field], cv2.COLOR_BGR2GRAY) for field in fields)
    if any(expected.std() < 12 for expected in known[:2]):
        return None
    capture = cv2.VideoCapture(str(path))
    best = None
    try:
        if not capture.isOpened() or not capture.set(cv2.CAP_PROP_POS_FRAMES, start):
            return None
        for index in range(start, stop):
            ok, frame = capture.read()
            if not ok or frame.shape[:2] != reference.shape[:2]:
                break
            errors = tuple(float(cv2.absdiff(expected, cv2.cvtColor(frame[field], cv2.COLOR_BGR2GRAY)).mean())
                           for expected, field in zip(known, fields, strict=True))
            if max(errors) < 4:
                candidate = sum(errors), abs(index-estimate), index
                best = min(best, candidate) if best is not None else candidate
    finally:
        capture.release()
    return best[2] if best is not None else None


def verify_recording(path: Path, *, expected_frames: int | None = None, expected_fps: float | None = None,
                     settlement_frame: int | None = None) -> dict:
    """Seek to key frames after the writer has closed, using only the CPU decoder."""
    result = {"readable": False, "samples": {}, "errors": []}
    errors = result["errors"]
    if expected_frames is not None:
        result["written_frames"] = expected_frames
    try:
        result["bytes"] = path.stat().st_size
    except OSError as error:
        errors.append(f"录像文件无法读取（{type(error).__name__}）")
        return result
    if not result["bytes"]:
        errors.append("录像文件为空")
        return result
    capture = cv2.VideoCapture()
    try:
        if not capture.open(str(path)):
            errors.append("无法打开录像")
            return result
        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(frame_count) or frame_count < 1 or not np.isfinite(fps) or fps <= 0:
            errors.append("录像缺少有效帧数或帧率")
            return result
        count = int(frame_count)
        result.update(frames=count, fps=fps)
        if expected_frames is not None and count != expected_frames:
            errors.append("文件帧数与写入帧数不符")
        if expected_fps is not None and abs(fps-expected_fps) > .05:
            errors.append("文件帧率与录制帧率不符")
        points = {"first": 0, "middle": count//2, "last": count-1}
        if settlement_frame is not None:
            points["settlement"] = settlement_frame
        decoded = {}
        for label, index in points.items():
            if index not in decoded:
                seek = 0 <= index < count and capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read() if seek else (False, None)
                decoded[index] = bool(ok and frame is not None and frame.shape[:2] == (720, 1280)
                                      and capture.get(cv2.CAP_PROP_POS_FRAMES) == index+1)
            result["samples"][label] = {"index": index, "decoded": decoded[index]}
            if not decoded[index]:
                errors.append(f"第 {index} 帧无法解码或定位")
    except cv2.error:
        errors.append("解码器在抽帧时出错")
    finally:
        capture.release()
    result["readable"] = not errors
    return result


def replay(path: Path, reader: ScreenReader, trace: Trace, sample: float) -> None:
    capture = cv2.VideoCapture(str(path))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or fps <= 0:
        capture.release()
        raise RuntimeError(f"无法打开录像 {path}")
    trace.video_path = path
    entry = LobbyEntry()
    prior = None
    last_read = -10.0
    index = -1
    last_round = None
    step = max(1, round(fps * sample))
    try:
        while capture.grab():
            index += 1
            if index % step:
                continue
            ok, frame = capture.retrieve()
            if not ok:
                break
            if frame.shape[:2] != (720, 1280):
                raise RuntimeError("仅支持 1280 × 720 的 MuMu 拍卖录像")
            now = index / fps
            compact = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            compact[:9, 72:87] = 0
            if now - last_read < 2.1 and not significant(compact, prior):
                continue
            prior = compact
            last_read = now
            texts = reader.read(frame)
            screen = recognize(frame, texts, bidding=True, room=trace.room)
            if screen.round_number in (1, 2, 3, 4):
                last_round = screen.round_number
            row = observation(frame, texts, reader, screen)
            if screen.stage is Stage.UNKNOWN and (step_observed := entry.inspect(frame, texts)):
                row["entry_observation"] = asdict(step_observed)
            if screen.stage in (Stage.RUSH_NOTICE, Stage.RUSH) and row["round"] is None:
                row["round"] = last_round
            trace.remember_video_frame(frame, index)
            trace.add(now, row, frame)
    finally:
        capture.release()
        if index >= 0:
            trace.recording_written = index + 1, fps


def free_research(device: MuMu, reader: ScreenReader, trace: Trace, duration: float,
                  sample: float, limit: int, drive: bool, *, tested: set[str] | None = None,
                  resume: bool = False, policy: RoundPolicy | BargainRoundPolicy | None = None,
                  any_role: bool = False, can_match: Callable[[], bool] | None = None,
                  allow_clue_spending: bool = False, clue_guide=None) -> bool:
    fps = 10
    room = trace.room
    writer = None
    if trace.record_video:
        output = trace.video_path or VIDEO_ROOT / trace.folder.resolve().name / "round.mp4"
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists():
            raise RuntimeError(f"录像已存在：{output}")
        codec = "XVID" if output.suffix.lower() == ".avi" else "mp4v"
        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*codec), fps, device.size)
        if not writer.isOpened():
            writer.release()
            raise RuntimeError("录像写入失败")
        try:
            trace.recording_started(output)
        except OSError:
            writer.release()
            raise
    start = time.monotonic()
    stop = trace.folder / "stop"
    latest = None
    latest_snapshot = None
    fast_capture = False
    recent_frames = deque(maxlen=9)
    flow = Round()
    chosen: dict[tuple[int | None, int], ClueProbe] = {}
    observed_round = False
    completed = False
    cancel = Event()
    frame_ready = Event()
    tested = tested if tested is not None else set()
    text_cache = CachedScreenText(reader)
    final_clock = FinalClock()
    expiry_guard = FinalExpiryGuard()
    final_bids = CachedFinalBids(reader, FINAL_ROWS, read_raise=room == "大众场", wide_amount=room == "富豪场")
    starting_icons = category_from_mask.cache_info()
    starting_static_reads = reader.static_line_reads
    starting_gray_frames = device.gray_frames_discarded
    starting_static_reused = reader.static_line_reused
    bid_input_checks = Counter()
    logged_bid_blocks = set()
    bid_clock_mismatches: list[dict] = []
    guide = clue_guide or getattr(policy, "guide", None)
    market = ClueMarket(room) if allow_clue_spending and drive and not resume and guide is not None else None
    clue_checks = Counter()
    sampled_rejections: set[tuple[ClueOrder, str]] = set()

    def fresh_control_frame():
        try:
            return device.screenshot(gray_attempts=1)
        except GrayCaptureError:
            return None

    def decide_final(frame, data, now, quote_read_ms, frame_captured):
        note = None
        applied = None
        blocked = None
        reread = {}
        try:
            decided_from = time.perf_counter_ns()
            button, note = policy.decision(data, now)
            seconds = data["timer"]
            if (not drive or not button or seconds is None or seconds <= 0
                    or not policy.allow_fresh_clock(seconds, button)
                    or (not data["my_bid_panel"]["highest"] and not policy.can_open(seconds)) or cancel.is_set()):
                return
            exact_confirm = button == "确认出价" and getattr(policy, "maximize_profit", False)
            quote_recheck_ms = None
            if exact_confirm:
                read_at = time.perf_counter_ns()
                digits, confidence = reader.read_static_line(frame[FINAL_CONFIRM_AMOUNT_IMAGE], scale=3)
                quote_recheck_ms = round((time.perf_counter_ns()-read_at)/1e6, 1)
                amount = bid_number(digits.lstrip(":："))
                if confidence < .86 or amount != policy.plan.target:
                    blocked = "quote_amount_not_confirmed"
                    reread = {"reread_amount":amount, "reread_confidence":round(confidence,4)}
                    return
            capture_started = time.perf_counter_ns()
            fresh = fresh_control_frame()
            if fresh is None:
                blocked = "gray_frame_unavailable"
                return
            captured = time.perf_counter_ns()
            # Recheck the price, chosen amount, button and clock against a fresh frame.
            if not same_button(frame, fresh, button):
                blocked = "controls_changed"
                return
            if not final_clock.still_current(fresh, allow_countdown_tick=True):
                blocked = "clock_changed"
                glyphs = final_clock.glyphs(fresh)
                bid_clock_mismatches.append({
                    "seconds": round(now-start, 3), "button": button,
                    "highest": data["my_bid_panel"]["highest"], "amount": data["my_bid_panel"]["amount"],
                    "observed_timer": seconds, "fresh_timer_digit": final_clock.match_clock(glyphs),
                    "fresh_glyph_mask": np.packbits(glyphs, axis=None).tobytes().hex(),
                })
                return
            if exact_confirm and not same_final_quote(frame, fresh):
                blocked = "quote_digits_changed"
                return
            snapshot = latest_snapshot
            if snapshot and snapshot[0] > captured and (
                    not same_button(fresh, snapshot[1], button)
                    or not final_clock.still_current(snapshot[1], allow_countdown_tick=True)
                    or exact_confirm and not same_final_quote(fresh, snapshot[1])):
                blocked = "newer_frame_changed"
                return
            if cancel.is_set() or stop.exists() or device.gray_capture_blocked:
                blocked = "canceled"
                return
            sent = time.perf_counter_ns()
            if sent-capture_started > FINAL_RECHECK_MAX_NS:
                blocked = "recheck_expired"
                return
            device.tap(button)
            sent_duration = time.perf_counter_ns()-sent
            applied_at = time.monotonic()
            result = policy.applied(BidPanel(**data["my_bid_panel"]), button, applied_at)
            result.update(quote_read_ms=round(quote_read_ms, 1),
                          decision_to_click_ms=round((sent-decided_from)/1e6, 1),
                          fresh_screen_ms=round((captured-capture_started)/1e6, 1),
                          quote_recheck_ms=quote_recheck_ms,
                          guard_ms=round((sent-captured)/1e6, 1),
                          frame_to_click_ms=round((sent-frame_captured)/1e6, 1),
                          recheck_to_click_ms=round((sent-capture_started)/1e6, 1),
                          touch_transport=device.touch_transport,
                          tap_ms=round(sent_duration/1e6, 1))
            bid_input_checks["sent"] += 1
            applied = applied_at, result, fresh
        finally:
            # Preserve each original observation and tap timestamp without
            # putting JPEG encoding or writes ahead of a time-critical tap.
            trace.add(now-start, data, frame)
            if note:
                trace.add(now-start, {**data, "model_bid": note}, frame, note["status"])
            if blocked:
                bid_input_checks[blocked] += 1
                panel = data["my_bid_panel"]
                target = (note or {}).get("target")
                if target is None and policy.plan:
                    target = policy.plan.target
                key = blocked, button, target, panel["highest"], panel["amount"], seconds
                if key not in logged_bid_blocks:
                    logged_bid_blocks.add(key)
                    rejected = {"status":"点击前报价复核拦截", "reason":blocked, "button":button,
                                "target":target, "highest":panel["highest"], "amount":panel["amount"],
                                "bid_number":getattr(policy,"bid_number",getattr(policy,"confirmed_count",0))+1, **reread}
                    trace.add(now-start, {**data, "model_bid":rejected}, frame, rejected["status"])
            if applied:
                at, result, fresh = applied
                trace.add(at-start, {**data, "model_bid": result}, fresh, result["status"])

    def close_history() -> bool:
        clicked = False
        for _ in range(4):
            if device.gray_capture_blocked:
                if cancel.wait(.08):
                    return False
                continue
            frame = latest
            texts = reader.read(frame)
            _, tabs = clue_tabs(frame, texts)
            red_button = clue_close_button(frame)
            scene = recognize(frame, texts)
            if not tabs and not red_button:
                if clicked:
                    trace.add(time.monotonic()-start, observation(frame, texts, reader, scene, read_history=False),
                              frame, "已有线索已关闭")
                return True
            fresh = latest
            if (tabs and red_button and not device.gray_capture_blocked and clue_close_button(fresh)
                    and cv2.absdiff(frame[19:73, 685:1217], fresh[19:73, 685:1217]).mean() < 6):
                trace.add(time.monotonic()-start, observation(frame, texts, reader, scene, read_history=False),
                          frame, "关闭已有线索")
                device.tap_at(1186, 47)
                clicked = True
            if cancel.wait(.35):
                return False
        return False

    def analyze():
        nonlocal observed_round, completed, fast_capture
        while latest is None and not cancel.is_set():
            time.sleep(.02)
        if cancel.is_set():
            return
        frame = latest
        texts = text_cache.read(frame, time.monotonic())
        free_limit = 0
        if drive and not resume:
            screen = recognize(frame, texts)
            if screen.stage is not Stage.LOBBY:
                trace.match_opening_deferred = "开局前未开始对局"
                trace.add(time.monotonic()-start, observation(frame, texts, reader, screen, read_history=False),
                          frame, "匹配前已离开拍卖大厅")
                return
            trace.lobby_role = lobby_role(texts)
            if not any_role and trace.lobby_role != FREE_CLUE_ROLE:
                raise RuntimeError("自动免费实测须从已装备佩洛伊斯的拍卖大厅开始")
            free_limit = free_clue_allowance(trace.lobby_role, limit)
        final_reference = None
        last_final_frame = None
        last_final_data = {}
        phase_key = None
        phase_since = start
        phase_warning = False
        phase_before_rush_notice = None
        pending_control = None
        buy_continue_sent = set()
        known = set()
        last_visible_round = None
        purchase_rush_round = None
        purchase_clock = FinalClock()
        continue_evidence = ContinueEvidence()
        clue_rejection = False
        clue_ack_at = -float("inf")
        while time.monotonic() - start < duration and not stop.exists() and not cancel.is_set():
            if device.gray_capture_blocked:
                cancel.wait(.02)
                continue
            frame_captured, frame = latest_snapshot
            if final_reference is not None and same_final_header(final_reference, frame):
                if frame is last_final_frame:
                    frame_ready.clear()
                    if latest_snapshot[1] is frame:
                        frame_ready.wait(.05)
                    continue
                texts = []
                screen = Screen(Stage.FINAL, round_number=last_final_data.get("round"))
            else:
                texts = text_cache.read(frame, time.monotonic())
                screen = recognize(frame, texts, bidding=True, room=room)
                final_reference = frame if screen.stage is Stage.FINAL else None
            fast_capture = drive and policy is not None and screen.stage is Stage.FINAL
            if drive and concurrent_login_notice(texts):
                trace.add(time.monotonic()-start, {"phase": Stage.UNKNOWN.value, "round": None, "timer": None},
                          frame, "对局中断：游戏账号在其他地方登录")
                return
            read_started = time.perf_counter_ns()
            data = observation(frame, texts, reader, screen, final_bids=final_bids, read_history=not drive,
                               learned_metrics=trace.learned_metrics)
            if screen.round_number in (1, 2, 3, 4):
                last_visible_round = screen.round_number
            if screen.stage in (Stage.RUSH_NOTICE, Stage.RUSH) and data["round"] is None:
                data["round"] = last_visible_round
            if "抢拍者" in data.get("rush_notice", ()) and last_visible_round in (2, 3, 4):
                purchase_rush_round = last_visible_round
            if screen.stage is Stage.BUY_CLUES and purchase_rush_round is not None and screen.round_number == purchase_rush_round:
                data["purchase_rush_announced"] = True
            if screen.stage is Stage.BUY_CLUES and data.get("timer") is None:
                data["timer"] = purchase_clock.read(frame, reader)
            if drive and "tab" in data:
                close_history()
                cancel.wait(min(.09, sample))
                continue
            if screen.stage is Stage.FINAL:
                last_final_frame = frame
                if room != "大众场" or getattr(policy, "maximize_profit", False):
                    fill_bid_controls(frame, reader, data, room, last_final_data)
                raw_clock = final_clock.read(frame, reader)
                clock_reading = expiry_guard.read(raw_clock, data)
                data["timer"] = clock_reading
                if raw_clock is not None and raw_clock != clock_reading:
                    data["timer_observed"] = raw_clock
                if not texts:
                    for key in ("wallet", "this_round_spent", "estimate"):
                        if key in last_final_data:
                            data[key] = last_final_data[key]
                last_final_data = data
            now = time.monotonic()
            if device.gray_capture_blocked:
                continue
            if market is not None and (moved := market.observe(data, frame, now)):
                data = {**data, "auction_reordered_slot": moved}
            if policy is not None and screen.stage is Stage.FINAL:
                decide_final(frame, data, now, (time.perf_counter_ns()-read_started)/1e6, frame_captured)
            else:
                data = trace.add(now - start, data, frame)
            if screen.stage in CLUE_PHASES:
                data = {**data, "capture_ns": frame_captured}
            if (market is not None and screen.stage is Stage.BID_REJECTED and not flow.final
                    and (market.auction is not None or clue_rejection)):
                clue_rejection = True
                if (screen.button == BID_REJECT_ACK and now-clue_ack_at >= .8
                        and same_button(frame, latest, BID_REJECT_ACK) and not cancel.is_set() and not stop.exists()):
                    device.tap(BID_REJECT_ACK)
                    clue_ack_at = time.monotonic()
                    if market.auction is not None:
                        order, _ = market.auction
                        market.auction = None
                        status = "线索竞价被拒绝，已关闭提示"
                        trace.add(now-start, {**data,"model_clue":{**asdict(order),"status":status}}, frame, status)
                cancel.wait(.18)
                continue
            clue_rejection = False
            if market is not None:
                if result := market.acknowledge(data, frame_captured):
                    order, status = result
                    if status == "线索竞价成交已核实" and (award := market.auction_award(order)):
                        data = {**data, "auction_award": award}
                        guide.observe({**data, "leaderboard": ()} if screen.stage is Stage.FINAL else data)
                    trace.add(now-start, {**data,"model_clue":{**asdict(order),"status":status}}, frame, status)
                if guide is not getattr(policy, "guide", None) and screen.stage is not Stage.FINAL:
                    guide.observe(data)
            if policy is not None and screen.stage is not Stage.FINAL:
                if screen.stage is Stage.BID_REJECTED:
                    if note := policy.reject_bid():
                        trace.add(now-start, {**data, "model_bid": note}, frame, note["status"])
                elif screen.stage in SETTLEMENT_PHASES or screen.stage is Stage.LOBBY:
                    if note := policy.leave_final():
                        trace.add(now-start, {**data, "model_bid": note}, frame, note["status"])
                else:
                    policy.observe_clues(data)
            key = screen.stage, screen.round_number
            if key != phase_key:
                if screen.stage is Stage.RUSH_NOTICE and phase_key is not None and phase_key[0] in CLUE_PHASES:
                    phase_before_rush_notice = phase_key, phase_since
                resumed = phase_before_rush_notice is not None and phase_before_rush_notice[0] == key
                phase_since = phase_before_rush_notice[1] if resumed else now
                if screen.stage not in (Stage.RUSH_NOTICE, Stage.UNKNOWN):
                    phase_before_rush_notice = None
                phase_key, phase_warning = key, False
            clue_read = continue_evidence.observe(data, now, id(frame)) if drive else False
            if not phase_warning and now - phase_since > (25 if screen.stage in (Stage.UNKNOWN, Stage.RUSH_NOTICE) else 90):
                trace.add(now - start, data, frame, f"界面停留过久 {screen.description}")
                phase_warning = True
            if pending_control and screen.stage is Stage.ACTION_UNAVAILABLE and pending_control[1] != ACTION_UNAVAILABLE_ACK:
                earlier, old_button, _ = pending_control
                if old_button == "继续" and earlier[0] is Stage.BUY_CLUES:
                    buy_continue_sent.discard(earlier[1])
                trace.add(now-start, data, frame, f"操作状态提示出现，尚未确认 {old_button}")
                pending_control = None
            elif pending_control and screen.stage is Stage.RUSH_NOTICE:
                # Wait for the blocking notice to clear before judging or retrying a tap.
                earlier, old_button, _ = pending_control
                pending_control = earlier, old_button, now
            elif pending_control:
                earlier, old_button, sent = pending_control
                advanced = key != earlier and screen.stage is not Stage.UNKNOWN
                if old_button in SETTLEMENT_SUCCESSORS:
                    advanced = screen.stage in SETTLEMENT_SUCCESSORS[old_button]
                if old_button == BID_REJECT_ACK:
                    advanced = screen.stage in SETTLEMENT_PHASES or screen.stage in (Stage.FINAL, Stage.LOBBY)
                disabled = (key == earlier and old_button in ("准备", "继续", "下一步", CONVERSION_NEXT, COINS_ACK, BID_REJECT_ACK)
                            and screen.button is None and not button_text_is_bright(frame, old_button)
                            and now - sent >= .65)
                if advanced or disabled:
                    trace.add(now - start, data, frame, f"响应已确认 {old_button}")
                    pending_control = None
                elif now - sent >= 2.5:
                    trace.add(now - start, data, frame, f"暂未看到响应 {old_button}")
                    if old_button == "继续" and earlier == key and screen.stage is Stage.BUY_CLUES and screen.button == old_button:
                        buy_continue_sent.discard(screen.round_number)
                    pending_control = None
            observed_round |= (screen.stage in BOARD_PHASES or screen.stage in SETTLEMENT_PHASES
                               or screen.stage is Stage.RUSH_NOTICE)
            if (drive and not resume and screen.stage is Stage.LOBBY and not (flow.in_round or flow.matching)
                    and can_match and not can_match()):
                trace.match_opening_deferred = "计划暂停前未开始对局"
                trace.add(now-start, data, frame, "到计划暂停时间，留在大厅")
                return
            bankroll = data.get("lobby_bankroll") or {}
            entry_fee = bankroll.get("shown_entry_fee")
            paid_room_wallet = bankroll.get("wallet") if type(entry_fee) is int and entry_fee > 0 else None
            # This button can leave the page while the box value is still being counted up.
            button = flow.next_button(screen, now, paid_room_wallet=paid_room_wallet,
                                      settlement_recorded=trace.settlement_frame is not None)
            if (drive and screen.stage is Stage.SETTLEMENT and screen.button == "下一步"
                    and trace.settlement_frame is None and not trace.settlement_skip_sent
                    and not data["settlement_ready"] and now-phase_since < .65
                    and settlement_animation_page(frame)):
                fresh = fresh_control_frame()
                if (fresh is not None and same_button(frame, fresh, "下一步") and button_text_is_bright(fresh, "下一步")
                        and settlement_animation_page(fresh) and settlement_animation_page(latest)
                        and not cancel.is_set() and not stop.exists() and not device.gray_capture_blocked):
                    trace.settlement_skip_sent = True
                    trace.add(now-start, data, frame, "点击 下一步加速结算")
                    device.tap("下一步")
                    flow.last_tap = time.monotonic()
                    continue
            if resume and screen.stage is Stage.LOBBY:
                completed = True
                return
            if flow.done or (not drive and observed_round and screen.stage is Stage.LOBBY):
                completed = flow.done
                return
            cards = data.get("clues", [])
            for clue in [*(c["clue"] for c in cards), *data.get("history", [])]:
                if clue["metric"] and clue["value"] is not None:
                    known.add(metric_key(clue))
            if drive and screen.stage is Stage.BUY_CLUES:
                by_slot = {c["slot"]: c for c in cards}
                latest_probe_time = max((p.time for (turn, _), p in chosen.items() if turn == screen.round_number),
                                        default=float("-inf"))
                for token, probe in chosen.items():
                    if (token[0] != screen.round_number or probe.time != latest_probe_time
                            or probe.interface_changed or now-probe.time < 1.15):
                        continue
                    card = by_slot.get(token[1])
                    if card and card["button"] in ("已获得", "已购买"):
                        probe.receipt_seen = True
                    elif (probe.price > 0 and type(spent := data.get("this_round_spent")) is int
                          and type(prior_spent := probe.before.get("this_round_spent")) is int
                          and spent == prior_spent+probe.price):
                        probe.receipt_seen = True
                    elif not probe.receipt_seen:
                        y = CARD_Y[token[1]-1]
                        button_area = np.s_[y-12:y+13, 962:1190]
                        missing = (card is None and bool(by_slot)) or (card is not None and card["button"] is None)
                        changed_button = float(cv2.absdiff(frame[button_area], probe.before_image[button_area]).mean()) > 5
                        probe.receipt_frames = probe.receipt_frames + 1 if missing and changed_button else 0
                        probe.receipt_seen = probe.price == 0 and probe.receipt_frames >= 2
                    if not probe.receipt_seen:
                        continue
                    result_clue = card["clue"] if card else None
                    shown_number = (result_clue and result_clue["metric"]
                                    and metric_key(result_clue) == metric_key(probe.clue)
                                    and (result_clue["value"] is not None or result_clue["bounds"]))
                    confirmed = None
                    if not shown_number and not probe.clue["metric"]:
                        confirmed = confirmed_clue_board(probe, recent_frames.copy(), data.get("estimate"))
                    expected = expected_board_effects(probe.clue)
                    complete_board = confirmed and expected <= set(confirmed[3]["observed_effects"])
                    expired = now-probe.time >= 2.65 or (data["timer"] is not None and data["timer"] <= 3)
                    if not (shown_number or complete_board or expired):
                        continue
                    if confirmed:
                        observed_at, evidence_frame, view, delta = confirmed
                        evidence_kind = "同阶段连续画面" if complete_board else "同阶段部分验证"
                    else:
                        observed_at, evidence_frame, view = now, frame, data
                        delta = clue_delta(probe.before, data)
                        evidence_kind = "数值回执" if shown_number else "盘面未确认"
                    probe.interface_changed = True
                    trial = {"round": token[0], "slot": token[1], "seconds": round(observed_at-start, 2),
                             "price":probe.price,
                             "clue": probe.clue, "visible_result": result_clue, "evidence": evidence_kind,
                             "before_frame": probe.before_frame, "after_frame": f"frame-{trace.count+1:04}.jpg",
                             **delta}
                    trace.clue_trials.append(trial)
                    experiment = {**data, **view, "experiment": trial}
                    if policy:
                        policy.observe_clues(experiment)
                    if market is not None and guide is not getattr(policy, "guide", None):
                        guide.observe(experiment)
                    action = "付费购买" if probe.price else "免费选购"
                    trace.add(now-start, experiment, evidence_frame,
                              f"{action}界面已变化 R{token[0]} 槽位{token[1]}")
                    if shown_number or complete_board:
                        trace.tested_clues.add(exploration_key(probe.clue))
            attempted = False
            can_buy = (screen.stage is Stage.BUY_CLUES and screen.round_number in (1, 2, 3, 4)
                       and screen.round_number not in buy_continue_sent)
            waiting_for_probe = screen.stage is Stage.BUY_CLUES and any(
                turn == screen.round_number and not probe.interface_changed and now-probe.time < 2.65
                for (turn, _), probe in chosen.items()
            )
            useful_offers = waiting_for_probe
            if market is not None and (can_buy or screen.stage is Stage.AUCTION_CLUES) and not waiting_for_probe:
                free_left = max(0, free_limit-sum(probe.price == 0 and probe.receipt_seen for probe in chosen.values()))
                offers = market.offers(data, chosen, free_left)
                if offers:
                    clue_checks["可选线索帧"] += 1
                    model_choice = guide.choose_clue(data, {action:order.price for action,order in offers.items()},
                                                     attempts=5, base_prices=market.card_bases(data))
                    choice = free_clue_before_rush(data, offers, model_choice)
                    useful_offers |= purchase_rush_detected(data) and any(order.price == 0 for order in offers.values())
                    if not (order := offers.get(choice)):
                        clue_checks["模型选择等待"] += 1
                    else:
                        clue = next(card["clue"] for card in cards if card["slot"] == order.slot)
                        checked_at = time.perf_counter_ns()
                        fresh = fresh_control_frame()
                        if fresh is None:
                            clue_checks["灰条中断复核"] += 1
                            continue
                        captured_at = time.perf_counter_ns()
                        issue = clue_order_recheck_issue(order, frame, fresh, reader, clue_text=clue["text"])
                        if (issue is None and (model_choice != choice or order.price == 0 and free_left <= 0)
                                and not data.get("purchase_rush_announced")):
                            rusher = rush_crown_seat(fresh)
                            if data.get("purchase_seats", {}).get(rusher) != "抢拍":
                                issue = "抢拍标记未复核"
                        evidence = fresh
                        if issue is None and order.label == "竞价":
                            # The button submits its current price. Read one more frame after OCR.
                            guard_frame = fresh_control_frame()
                            guard_at = time.perf_counter_ns()
                            if guard_frame is None:
                                issue = "竞价最新画面未获取"
                            elif not clue_control_still_current(order, fresh, captured_at, (guard_at, guard_frame)):
                                issue = "竞价按钮或他人报价已变化"
                                evidence = guard_frame
                            else:
                                fresh, captured_at = guard_frame, guard_at
                        snapshot = latest_snapshot
                        if issue is None and not clue_control_still_current(order, fresh, captured_at, snapshot):
                            issue = "更新画面已变化"
                            evidence = snapshot[1]
                        if issue is None and (cancel.is_set() or stop.exists() or device.gray_capture_blocked):
                            issue = "收到停止请求"
                        if issue is None:
                            control_age_ms = round((time.perf_counter_ns()-captured_at)/1e6, 1)
                            device.tap_at(1124, CARD_Y[order.slot-1])
                            at = time.monotonic()
                            market.sent.add(order)
                            auction = screen.stage is Stage.AUCTION_CLUES
                            status = {"竞价":"已提交线索竞价","购买":"已提交付费购买","免费":"已提交免费线索"}[order.label]
                            clue_checks[status] += 1
                            if model_choice != choice:
                                clue_checks["抢拍后优先免费线索"] += 1
                            if order.price == 0 and free_left <= 0:
                                clue_checks["按画面剩余次数提取抢拍免费线索"] += 1
                            elapsed_ms = round((time.perf_counter_ns()-checked_at)/1e6, 1)
                            trace.add(at-start, {**data,"model_clue":{**asdict(order),"status":status,
                                      "recheck_and_tap_ms":elapsed_ms, "last_frame_to_tap_ms":control_age_ms}}, fresh, status)
                            if auction:
                                market.submit_auction(order, data["this_round_spent"], clue)
                            else:
                                chosen[(order.turn,order.slot)] = ClueProbe(clue, at, data, f"frame-{trace.count:04}.jpg",
                                                                            fresh, price=order.price)
                            attempted = True
                            print(f"{status} R{order.turn} 槽位{order.slot} {order.price} 硬币", flush=True)
                        else:
                            clue_checks["点击前重新核价失败"] += 1
                            clue_checks[f"重核拦截：{issue}"] += 1
                            sample_key = order, issue
                            if sample_key not in sampled_rejections:
                                sampled_rejections.add(sample_key)
                                trace.add(time.monotonic()-start, {**data, "clue_recheck":{**asdict(order), "reason":issue}},
                                          evidence, "线索点击已拦截")
                    trace.remember_clue_decision(now-start, data, free_left, choice, offers,
                                                 getattr(guide, "last_clue_decision", {}), model_choice=model_choice)
            extra_rush_slots = rush_purchase_slots(data, chosen) if allow_clue_spending else 0
            if (market is None and drive and (free_limit or extra_rush_slots) and can_buy and not waiting_for_probe
                    and visible_purchase_slots(data) != 0
                    and (data["timer"] is None or data["timer"] >= (3 if extra_rush_slots else 5))):
                tested.update(trace.tested_clues)
                use_model = policy is not None and policy.submit
                confirmed_slots = {token for token, probe in chosen.items() if probe.receipt_seen}
                urgent_rusher = next((seat for seat,status in data.get("purchase_seats", {}).items()
                                      if status == "抢拍"), None) if allow_clue_spending else None
                urgent_rush = allow_clue_spending and bool(urgent_rusher or data.get("purchase_rush_announced"))
                retries = [card for card in cards if (probe := chosen.get((screen.round_number, card["slot"])))
                           and not probe.receipt_seen and probe.attempts < 2
                           and probe.clue["text"] == card["clue"]["text"]
                           and card["button"] == "免费" and card["displayed_price"] == 0]
                slot_choice = 0
                if policy and not (use_model and retries):
                    slot_choice, note = policy.free_clue(data, confirmed_slots, free_limit, attempted=set(chosen))
                    if note:
                        trace.add(now-start, {**data, "model_clue": note}, frame, note["status"])
                ranked = ((retries or [card for card in cards if card["slot"] == slot_choice]) if use_model
                          else sorted(cards, key=lambda c: -exploration_priority(c["clue"], known, tested)))
                if urgent_rush:
                    ranked = [card for card in cards if card["button"] == "免费" and card["displayed_price"] == 0]
                for item in ranked:
                    slot = item["slot"]
                    token = screen.round_number, slot
                    label = item["clue"]["text"]
                    y = CARD_Y[slot-1]
                    prior = chosen.get(token)
                    if prior:
                        if prior.receipt_seen or prior.clue["text"] != label or prior.attempts >= 2:
                            continue
                    elif len(confirmed_slots) >= free_limit and not extra_rush_slots or (
                            not use_model and not urgent_rush and exploration_priority(item["clue"], known, tested) == 0):
                        continue
                    if item["button"] == "免费" and item.get("button_enabled") is not False:
                        useful_offers = True
                    if prior and now-prior.time < 2:
                        continue
                    if (
                        device.gray_capture_blocked or item["button"] != "免费" or item["displayed_price"] != 0
                        or not clue_button_is_bright(latest, y)
                        or (urgent_rusher and not data.get("purchase_rush_announced")
                            and rush_crown_seat(latest) != urgent_rusher)
                        or cv2.absdiff(frame[26:58, 689:803], latest[26:58, 689:803]).mean() > 5
                        or cv2.absdiff(frame[y-12:y+13, 962:1190], latest[y-12:y+13, 962:1190]).mean() > 4
                    ):
                        continue
                    action = "免费选购重试" if prior else "免费选购"
                    trace.add(now-start, data, frame, f"{action} R{screen.round_number} 槽位{slot}")
                    device.tap_at(1124, y)
                    if prior:
                        prior.time = now
                        prior.attempts += 1
                        prior.receipt_frames = 0
                    else:
                        chosen[token] = ClueProbe(item["clue"], now, data, f"frame-{trace.count:04}.jpg", frame)
                    print(f"已点标价 0 的免费线索，第 {screen.round_number} 回合，第 {slot} 项", flush=True)
                    attempted = True
                    break
            advance_delay = CONTINUE_EVIDENCE_DELAY if clue_read else CONTINUE_DELAY
            if button == "继续" and (not clue_continue_clock_allows(data) or attempted
                or waiting_for_probe or now - phase_since < advance_delay or (
                (free_limit or extra_rush_slots) and screen.stage is Stage.BUY_CLUES and (not cards or useful_offers)
                and (data["timer"] is None or data["timer"] > 6)
            )):
                button = None
            if (button == "继续" and allow_clue_spending and (market is not None or free_limit)
                    and screen.stage is Stage.BUY_CLUES and screen.round_number in (2, 3, 4)):
                fresh_seats = clue_purchase_seats(latest)
                fresh_rush = next((seat for seat,status in fresh_seats.items() if status == "抢拍"), None)
                if (wait_for_clue_shoppers(data) or wait_for_clue_shoppers({**data, "purchase_seats":fresh_seats})
                        or useful_offers and purchase_rush_detected(data)
                            and (data["timer"] is None or data["timer"] > 3)
                        or fresh_rush and data.get("purchase_seats", {}).get(fresh_rush) != "抢拍"):
                    clue_checks["保留选购等待其他席或识别抢拍"] += 1
                    button = None
            if (button == "继续" and market is not None and can_buy and data["timer"] is None
                    and visible_purchase_slots(data) and any(
                        card["button"] in ("免费", "购买") and card.get("button_enabled") is not False
                        and (screen.round_number, card["slot"]) not in chosen
                        for card in cards)):
                button = None
            settle = button in ("下一步", CONVERSION_NEXT, COINS_ACK, BID_REJECT_ACK, ACTION_UNAVAILABLE_ACK)
            if drive and (settle or button in (room, "匹配", "准备", "继续")) and (
                (settle or flow.consecutive >= 2) and now - flow.last_tap >= (.24 if settle else 1)
                and not device.gray_capture_blocked and same_button(frame, latest, button)
            ):
                if button == "匹配" and can_match and not can_match():
                    trace.match_opening_deferred = "计划暂停前未开始对局"
                    trace.add(now-start, data, frame, "到计划暂停时间，留在大厅")
                    return
                if (button == "匹配" and flow.matching and flow.lobby_since is not None
                        and now-flow.lobby_since < 5 and any(
                            cv2.absdiff(frame[area], latest[area]).mean() >= 4
                            for area in (np.s_[25:64, 978:1109], np.s_[655:698, 889:1008]))):
                    continue
                if pending_control and pending_control[0] == key:
                    trace.add(now-start, data, frame, f"重试 {button}")
                if button == "继续" and now - phase_since < CONTINUE_DELAY:
                    data = {**data, "continue_evidence": "候选读稳" if screen.stage is Stage.BUY_CLUES else "公共线索读稳"}
                trace.add(now-start, data, frame, f"点击 {button}")
                device.tap(button)
                if button == "继续" and screen.stage is Stage.BUY_CLUES and screen.round_number in (1, 2, 3, 4):
                    buy_continue_sent.add(screen.round_number)
                flow.applied(screen, button, now, paid_room_wallet=paid_room_wallet)
                pending_control = key, button, now
                print(f"点击「{button}」", flush=True)
            if screen.stage is not Stage.FINAL:
                time.sleep(sample)

    count = fast_frames = 0
    gray_since = None
    try:
        with ThreadPoolExecutor(max_workers=1) as worker:
            task = worker.submit(analyze)
            try:
                while time.monotonic() - start <= duration + .6 and not stop.exists():
                    capture_at = time.monotonic()
                    try:
                        frame = device.screenshot()
                    except GrayCaptureError:
                        if task.done():
                            task.result()
                            break
                        gray_since = capture_at if gray_since is None else gray_since
                        if time.monotonic()-gray_since >= 1.2:
                            raise
                        continue
                    gray_since = None
                    captured = time.perf_counter_ns()
                    record_at = start + count / fps
                    record = capture_at >= record_at
                    if record and writer is not None:
                        trace.remember_video_frame(frame, count)
                    elif fast_capture and not record:
                        fast_frames += 1
                    latest_snapshot = captured, frame
                    latest = frame
                    frame_ready.set()
                    recent_frames.append((time.monotonic(), latest))
                    if record:
                        if writer is not None:
                            writer.write(frame)
                        count += 1
                        record_at = start + count / fps
                    if task.done():
                        task.result()
                        break
                    wake = min(record_at, capture_at + 1 / FINAL_CAPTURE_FPS) if fast_capture else record_at
                    time.sleep(max(0, wake - time.monotonic()))
            finally:
                cancel.set()
                frame_ready.set()
    finally:
        if writer is not None:
            writer.release()
            trace.recording_written = count, fps
        if market is not None:
            trace.clue_spending = {"buy_multiplier_exclusive":market.buy_multiplier,
                                   "auction_multiplier_exclusive":LIVE_AUCTION_MULTIPLIER,
                                   "auction_model":guide.agent.allow_clue_auction,
                                   "checks":dict(clue_checks)}
        icons = category_from_mask.cache_info()
        trace.ocr_usage = {"full_screen_calls": text_cache.full_reads, "cached_frames": text_cache.cached_reads,
                           "final_bid_batch_calls": final_bids.reads, "final_bid_batches_reused": final_bids.reused,
                           "final_bid_blocks_recognized": final_bids.blocks_read,
                           "final_bid_blocks_reused": final_bids.blocks_reused,
                           "final_wide_bid_amount_batch": room == "富豪场",
                           "final_timer_cpu_calls": final_clock.reads,
                           "final_timer_cpu_results_reused": final_clock.cached_reads,
                           "final_timer_template_reads": final_clock.template_reads,
                           "final_timer_zero_shape_reads": final_clock.zero_reads,
                           "static_line_cpu_reads": reader.static_line_reads-starting_static_reads,
                           "static_line_results_reused": reader.static_line_reused-starting_static_reused,
                           "extra_final_control_frames": fast_frames,
                           "gray_capture_frames_discarded":device.gray_frames_discarded-starting_gray_frames,
                           "final_bid_input_checks": dict(bid_input_checks),
                           "final_bid_clock_mismatches": bid_clock_mismatches,
                           "category_masks_recognized": icons.misses - starting_icons.misses,
                           "category_masks_reused": icons.hits - starting_icons.hits}
    return completed


def main() -> int:
    parser = argparse.ArgumentParser(description="录制、识别和记录拍卖大亨的可见信息")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--video", type=Path, help="分析 1280×720 录像")
    mode.add_argument("--free-round", action="store_true", help="佩洛伊斯免费实测一局并录制")
    mode.add_argument("--audit-settlements", type=Path, help="只读核对采集目录中的结算盘面，输出 JSON 报告")
    mode.add_argument("--audit-clue-effects", type=Path, help="只读对照选购前后盘面与最终结算，输出 JSON 报告")
    parser.add_argument("--audit-from-round", type=int, default=1, help="线索效果核对的起始局号")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--sample", type=float, default=.55, help="采样间隔（秒）")
    parser.add_argument("--duration", type=float, default=600, help="现场最多观察秒数")
    parser.add_argument("--free-limit", type=int, default=3, choices=range(4))
    parser.add_argument("--evidence", action="store_true", help="保存所有状态切换的截图")
    args = parser.parse_args()
    if args.sample <= 0 or args.duration <= 0:
        parser.error("时间参数须大于零")
    if args.audit_from_round < 1 or (args.audit_from_round != 1 and not args.audit_clue_effects):
        parser.error("--audit-from-round 须和 --audit-clue-effects 一起使用，且局号须大于零")
    cv2.setNumThreads(1)
    if args.audit_settlements or args.audit_clue_effects:
        result = (audit_settlements(args.audit_settlements) if args.audit_settlements
                  else audit_clue_effects(args.audit_clue_effects, from_round=args.audit_from_round))
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k not in ("matches", "trials", "public_comparisons")},
                         ensure_ascii=False, indent=2))
        return 0
    folder = args.output or Path.cwd() / "outputs" / ("auction-observer-" + datetime.now().strftime("%Y%m%d-%H%M%S"))
    reader = ScreenReader()
    with Trace(folder, args.evidence) as trace:
        if args.video:
            replay(args.video, reader, trace, args.sample)
        else:
            with MuMu(DEFAULT_ROOT, DEFAULT_SERIAL, 0) as device:
                free_research(device, reader, trace, args.duration, args.sample, args.free_limit, args.free_round)
    print(f"记录已保存至 {folder}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
