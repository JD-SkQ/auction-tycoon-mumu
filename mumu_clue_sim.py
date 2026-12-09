"""Evaluate observed clue descriptions against a simulated hidden box."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from math import ceil, exp, log2
from random import Random
import re
from statistics import fmean
import unicodedata

from mumu_box_value import (
    COMPOUND_SCOPE, CatalogItem, GRADES, PER_CELL_PRICE_TEXT, PER_CELL_VALUE, Scope, Z_GRADE_OCR,
    cell_value_bounds, clue_grade, clue_metric, group_value_floor, item_average_price_candidates, numeric_scope,
    price_shapes, scoped_items, table_numbers, visible_shapes,
)
from mumu_catalog_box import CatalogPrior, Slot


REVEALS = ("轮廓", "品质", "品类")
CATEGORIES = ("音像文件", "收藏纪念", "珠宝饰品", "战术装备", "日用服饰", "工业物资")
METRICS = {
    "数量": "总件数", "总件数": "总件数", "总价值": "总价值",
    "平均单件价值": "平均单件价值", "价值": "价值", "最高单件价值": "最高单件价值",
    "最低单件价值": "最低单件价值", "总占格数": "总占格数",
    "平均单件占格数": "平均单件占格数", "占格数": "占格数", "最高品质": "最高品质",
    PER_CELL_VALUE: PER_CELL_VALUE,
}
ALL = ("全箱", "全部")
INTEGER_CLUE_PRICES = frozenset(("价值", "总价值", "最高单件价值", "最低单件价值"))
CLUE_QUANTITIES = dict(zip("一二两三四五六七八九十", (1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10), strict=True))
CLUE_QUANTITY = r"(\d+|十[一二三四五六七八九]?|[一二两三四五六七八九])"
CLUE_UNIT = r"(?:件|格|个|(?:枚)?(?:竞拍)?硬币|枚)?"
CLUE_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
CLUE_PUNCTUATION = r"[。.!,]?"
MISSING_EXACT_CELL_CHAR = re.compile(r"占格好(?=为[1-9]\d*格(?:的)?(?:藏品|物品))")
MISREAD_OUTLINE = re.compile(rf"((?:藏品|物品)的轮)[席房康](?={CLUE_PUNCTUATION}$)")
MISSING_CATEGORY_CHAR = re.compile(rf"((?:藏品|物品)的(?:轮廓、)?品质和品)({CLUE_PUNCTUATION})$")
SELECTOR_ALIASES = {
    "占格最多": "占格最多", "占用格数最多": "占格最多", "占格最少": "占格最少",
    "最高品质": "最高品质", "品质最高": "最高品质", "最高稀有度": "最高品质",
    "最高价值": "最高价值", "价值最高": "最高价值", "最贵": "最高价值",
    "最低价值": "最低价值", "价值最低": "最低价值", "最便宜": "最低价值",
}
SELECTOR_TEXT = re.compile(rf"件({'|'.join(SELECTOR_ALIASES)})(?:的)?藏品")
AREA_NOUN = r"(?:所占格数|占用格数|占格数?)"
EXACT_AREA = re.compile(rf"{AREA_NOUN}(?:恰好|正好|刚好)?(?:为|是|等于)(\d+)格")
UNSUPPORTED_SCOPE = re.compile(
    rf"不属于|排除|除.+(?:以外|之外)|{AREA_NOUN}(?:不少于|不多于|不少过|不低于|不超过|至多|至少|小于|大于|超过)"
    r"|[A-Za-z]级(?:及|或)?(?:以上|以下)|[ZSABC](?:和|或|及|至|、|/|~|—)[ZSABC]级",
    re.IGNORECASE,
)
Shape = tuple[int, int]
Anchor = tuple[int, int]
BoardRect = tuple[int, int, int, int]
BOARD_MEMORY_PHASES = frozenset(("线索拍卖", "线索购买", "公共线索"))
MIN_ARTWORK_PRICE_REFERENCES = 3


def display_text(raw: str) -> str:
    return unicodedata.normalize("NFKC", raw).replace("轮廊", "轮廓").replace("轮廔", "轮廓")


def number_value(raw: str) -> int | float | None:
    s = display_text(raw).strip()
    if re.fullmatch(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)", s):
        return int(s.replace(",", ""))
    return float(s.replace(",", "")) if re.fullmatch(r"\d[\d,]*\.\d+", s) else None


def clue_quantity(match: re.Match | None) -> int | None:
    if match is None:
        return None
    token = match[1]
    if token.isdecimal():
        return int(token)
    return 10 + CLUE_QUANTITIES[token[1]] if len(token) == 2 else CLUE_QUANTITIES[token]


def clue_selector(text: str) -> str | None:
    match = SELECTOR_TEXT.search(text)
    return SELECTOR_ALIASES[match[1]] if match else None


def effect(raw: str) -> dict:
    ocr_text = display_text(raw)
    s = Z_GRADE_OCR.sub("Z", ocr_text).strip()
    s = re.sub(rf"(最高(?:品质|稀有度)(?:为|是))乙(?=(?:级)?{CLUE_PUNCTUATION}$)", r"\1Z", s)
    s = MISSING_EXACT_CELL_CHAR.sub("占格恰好", s)
    s = MISREAD_OUTLINE.sub(r"\1廓", s)
    # OCR may split the first row at the comma and sort the right fragment first.
    s = re.sub(rf"^(显示所选品类全部藏品的)(随机选择{CLUE_QUANTITY}种品类),(.+)$", r"\2,\1\4", s)
    # A one-character last line of the card can disappear in full-screen OCR.
    s = re.sub(rf"((?:藏品|物品)的完整信)({CLUE_PUNCTUATION})$", r"\1息\2", s)
    s = MISSING_CATEGORY_CHAR.sub(r"\1类\2", s)
    reveal_terms = {
        "轮廓": ("轮廓", "形状", "外形"), "品质": ("品质", "稀有度"),
        "品类": ("品类", "类别", "类型"), "完整信息": ("完整信息", "全部信息"),
    }
    shown = re.search(r"(?:显示|揭示|公开|展示)(.*)", s)
    reveal_text = re.split(r"(?:藏品|物品)的?|\d+件", shown[1])[-1] if shown else ""
    revealed = [kind for kind, labels in reveal_terms.items() if any(label in reveal_text for label in labels)]
    metric_terms = {
        "平均单件价值": ("平均单件价值", "单件平均价值", "平均价值", "平均单价", "均价"),
        "平均单件占格数": ("平均单件占格数", "平均占格数"),
        "总占格数": ("总占格数", "总格数", "合计占格", "总占用格数"),
        "最高单件价值": ("最高单件价值", "最贵藏品的价值"),
        "最低单件价值": ("最低单件价值", "最便宜藏品的价值"),
        "占格数": ("占格数", "占用格数"), "总价值": ("总价值", "总价", "价值合计"),
        "总件数": ("总件数", "总数量", "数量", "个数"), "价值": ("价值", "价格"),
    }
    target, *object_suffix = re.split(r"(?:藏品|物品)(?:的|,其)?", s)
    predicate = object_suffix[-1] if object_suffix else target
    metric = next((kind for kind, labels in metric_terms.items() if any(label in predicate for label in labels)), None)
    if PER_CELL_PRICE_TEXT.search(predicate):
        metric = PER_CELL_VALUE
    elif re.search(r"最高(?:品质|稀有度)(?:为|是|至少|至多)", predicate):
        metric = "最高品质"
    count = re.search(rf"随机(?:显示|揭示|公开|展示|选取|抽取)?{CLUE_QUANTITY}件", s)
    categories = re.search(rf"随机(?:选择|选取|抽取){CLUE_QUANTITY}种(?:品类|类型|类别)", s)
    category_text = s.replace("服饰日用", "日用服饰")
    grades = set(re.findall(r"([^,。\s])级", target))
    grade = next(iter(grades)) if len(grades) == 1 else None
    grade = grade.upper() if grade else None
    areas = {int(value) for value in EXACT_AREA.findall(target)}
    answer_grade = re.search(rf"最高(?:品质|稀有度)(?:为|是)([ZSABC])(?:级)?{CLUE_PUNCTUATION}$", s)
    answer = re.search(rf"(?:为|是)([+-]?{CLUE_NUMBER}){CLUE_UNIT}{CLUE_PUNCTUATION}$", s)
    bound = re.search(rf"(至少|不低于|至多|不超过)({CLUE_NUMBER}){CLUE_UNIT}{CLUE_PUNCTUATION}$", s)
    interval = re.search(rf"(?:在|介于)({CLUE_NUMBER})[~～至—]({CLUE_NUMBER}){CLUE_UNIT}(?:之间)?{CLUE_PUNCTUATION}$", s)
    filter_types = [c for c in CATEGORIES if c in category_text]
    unsupported_scope = UNSUPPORTED_SCOPE.search(target)
    unresolved = ("并列或不确定的品质范围" if len(grades) > 1 else
                  "并列或超出盘面的占格范围" if len(areas) > 1 or any(not 1 <= n <= 12 for n in areas) else
                  "暂未支持的筛选范围" if unsupported_scope else None)
    value = number_value(answer[1]) if answer else None
    # An exact coin total or item price uses whole coins. A stray decimal point
    # must be verified from the card before the number can affect valuation.
    if metric in INTEGER_CLUE_PRICES and type(value) is float:
        value = None
    limits = {}
    if bound and (v := number_value(bound[2])) is not None:
        limits["min" if bound[1] in ("至少", "不低于") else "max"] = v
    if interval and all(number_value(word) is not None for word in interval.groups()):
        limits = dict(zip(("min", "max"), map(number_value, interval.groups()), strict=True))
    return {
        "text": s, **({"ocr_text": ocr_text} if s != ocr_text else {}), "reveals": revealed, "metric": metric,
        "random_items": clue_quantity(count),
        "random_categories": clue_quantity(categories),
        "filter_type": filter_types[0] if filter_types else None,
        "filter_types": filter_types,
        "filter_grade": grade if grade in GRADES else None,
        "unresolved_grade": grade if grade and grade not in GRADES else None,
        "filter_cells": next(iter(areas)) if len(areas) == 1 else None,
        **({"unresolved_scope": unresolved} if unresolved else {}),
        "selector": clue_selector(s),
        "value": answer_grade[1] if answer_grade else value,
        **({"value_text":answer[1]} if metric in (PER_CELL_VALUE, "平均单件价值") and answer is not None else {}),
        "bounds": limits,
        "interpreted": bool(revealed or metric) and unresolved is None,
    }


@dataclass(frozen=True)
class ClueRule:
    reveals: tuple[str, ...]
    metric: str | None
    categories: tuple[str, ...]
    grade: str | None
    cells: int | None
    count: int | None
    random_categories: int | None
    selector: str | None
    scope: Scope | None
    full_artwork: bool = False

    def shares_random_draw(self, other: ClueRule) -> bool:
        """Check whether two disclosures can be evaluated on the same sampled items."""
        return bool(self.reveals and other.reveals and (self.count or self.random_categories or self.selector)
                    and (self.grade, self.cells, self.count, self.random_categories, self.selector)
                    == (other.grade, other.cells, other.count, other.random_categories, other.selector)
                    and set(self.categories) == set(other.categories))

    @classmethod
    def read(cls, clue: dict) -> ClueRule | None:
        text = clue.get("text") or ""
        if (clue.get("filter_cells") is None and MISSING_EXACT_CELL_CHAR.search(text)
                or MISREAD_OUTLINE.search(text) or MISSING_CATEGORY_CHAR.search(text)):
            clue = effect(text)
        if clue.get("unresolved_scope"):
            return None
        seen = clue.get("reveals") or ()
        full_artwork = "完整信息" in seen
        reveals = REVEALS if full_artwork else tuple(field for field in REVEALS if field in seen)
        metric = None if reveals else METRICS.get(clue_metric(clue))
        grade = clue_grade(clue)
        if (clue.get("unresolved_grade") and grade is None) or not (reveals or metric):
            return None
        key = numeric_scope(clue) if not (clue.get("random_items") or clue.get("random_categories")) else None
        categories = tuple(clue.get("filter_types") or ([clue["filter_type"]] if clue.get("filter_type") else ()))
        count = clue.get("random_items")
        random_categories = clue.get("random_categories")
        # Earlier recordings did not consistently save the selector even when the text showed it.
        selector = clue.get("selector") or clue_selector(text)
        if ("随机" in clue.get("text", "") and not (count or random_categories)
                or count is not None and not 1 <= count <= 120
                or random_categories is not None and not 1 <= random_categories <= len(CATEGORIES)):
            return None
        if not reveals and not (key or count or selector or random_categories or len(categories) > 1):
            return None
        return cls(reveals, metric, categories, grade, clue.get("filter_cells"),
                   count, random_categories, selector, key if not reveals else None, full_artwork)


def metric_key(clue: dict) -> tuple:
    return (clue_metric(clue), *(clue.get(name) for name in ("filter_type", "filter_grade", "unresolved_grade",
                                                           "filter_cells", "selector")))


def public_clue_signature(clue: dict) -> tuple:
    metric, *scope = metric_key(clue)
    return (METRICS.get(metric, metric), *scope, tuple(clue.get("reveals") or ()),
            tuple(clue.get("filter_types") or ()), clue.get("random_items"), clue.get("random_categories"),
            clue.get("value"), tuple(sorted((clue.get("bounds") or {}).items())))


@dataclass(frozen=True)
class PublicClueRead:
    round_number: int
    before: dict | None
    samples: tuple[tuple[dict, dict], ...]
    carried_texts: tuple[str, ...] = ()
    ambiguous_texts: tuple[str, ...] = ()


def public_clue_reads(events: Iterable[dict]) -> Iterable[PublicClueRead]:
    """Resolve the public clue when a purchase card lingers after the phase title changes."""
    previous = {}
    buying_cards = defaultdict(set)
    public = defaultdict(lambda: defaultdict(list))
    purchase_overlays = defaultdict(list)
    for event in events:
        turn, phase = event.get("round"), event["phase"]
        if type(turn) is not int or not 1 <= turn <= 4 or "tab" in event or phase not in ("线索购买", "公共线索"):
            continue
        if phase == "线索购买" and "cells" in event:
            previous[turn] = event
        for card in event.get("clues", []):
            stored = card.get("clue") or {}
            raw = stored.get("text")
            if not raw:
                continue
            clue = stored if stored.get("metric_source") == "独立结算盘面" else effect(raw)
            signature = public_clue_signature(clue)
            if phase == "线索购买":
                buying_cards[turn].add(signature)
            elif clue.get("interpreted") or ClueRule.read(clue) is not None:
                readings = public[turn]
                if card.get("button") in ("免费", "购买"):
                    buying_cards[turn].add(signature)
                    purchase_overlays[turn].append((event, clue))
                else:
                    readings[signature].append((event, clue))
    for turn, readings in public.items():
        before = previous.get(turn)
        fresh, carried = [], purchase_overlays[turn].copy()
        for signature, samples in readings.items():
            if signature not in buying_cards[turn] or (len(readings) == 1 and _repeated_public_frames(samples)):
                fresh.append(samples)
            else:
                carried.extend(samples)
        carried_texts = tuple(sorted({clue["text"] for _, clue in carried}))
        if not fresh and len(readings) <= 1:
            yield PublicClueRead(turn, before, (), carried_texts=carried_texts)
            continue
        if len(fresh) != 1 or any(event["seconds"] >= fresh[0][0][0]["seconds"] for event, _ in carried):
            yield PublicClueRead(turn, before, (), carried_texts=carried_texts,
                                 ambiguous_texts=tuple(samples[0][1]["text"] for samples in readings.values()))
            continue
        known = {(cell["row"], cell["column"]) for cell in (before or {}).get("cells", ())}
        # The old card can still be visible while the board briefly dims during the transition.
        stable = [event for event, _ in carried if "cells" in event and known <= (
            {(cell["row"], cell["column"]) for cell in event["cells"]}
            | {tuple(point) for point in event.get("board_occluded_cells", ())})]
        latest = max(stable, key=lambda event: event["seconds"], default=before)
        yield PublicClueRead(turn, latest, tuple(fresh[0]), carried_texts)


def _repeated_public_frames(samples: list[tuple[dict, dict]]) -> bool:
    times = {}
    for event, _ in samples:
        for field in ("video_frame", "capture_ns", "seconds"):
            if type(event.get(field)) in (int, float):
                times.setdefault((field, event[field]), event["seconds"])
                break
    return len(times) >= 2 and max(times.values()) - min(times.values()) >= .4


@dataclass(frozen=True)
class SeenItem:
    anchor: Anchor
    shape: Shape | None = None
    rarity: str | None = None
    category: str | None = None
    known_price: int | None = None


def known_in_group(item: SeenItem, filters: tuple[tuple[str, str | int], ...]) -> bool:
    width, height = item.shape or (0, 0)
    fields = {"品质": item.rarity, "品类": item.category, "占格数": width * height}
    return all(fields.get(kind) == value for kind, value in filters)


@dataclass(frozen=True)
class ClueAnswer:
    items: tuple[SeenItem, ...] = ()
    metric: str | None = None
    number: int | float | str | None = None
    scope: Scope | None = None
    selected_categories: tuple[str, ...] = ()


def late_clue_priority(rule: ClueRule, confirmed: Iterable[ClueAnswer]) -> int:
    """Rank free clues that can still tighten the box estimate in the last round."""
    known = {(clue.scope, clue.metric) for clue in confirmed if clue.number is not None}
    if (ALL, "总价值") in known or (rule.scope, rule.metric) in known:
        return 0
    if rule.scope and rule.metric == "总价值":
        return 5 if rule.scope == ALL else 3
    if rule.full_artwork:
        return 3
    metric_pairs = {"平均单件价值": "总件数", "总件数": "平均单件价值",
                    PER_CELL_VALUE: "总占格数", "总占格数": PER_CELL_VALUE}
    if rule.scope and rule.metric in metric_pairs:
        if (rule.scope, metric_pairs[rule.metric]) in known:
            return 4 if rule.scope == ALL else 3
        if rule.scope == ALL and rule.metric in ("总件数", "总占格数"):
            return 2
    if (rule.scope == ALL and rule.metric == "最高品质"
            or rule.selector in ("最高价值", "最高品质", "占格最多") and rule.metric == "价值"
            or rule.metric == "最高单件价值"):
        return 2
    return 0


def identified_box_values(clues: Iterable[ClueAnswer]) -> tuple[float, ...]:
    whole = defaultdict(set)
    for clue in clues:
        if clue.scope == ALL and type(clue.number) in (int, float):
            whole[clue.metric].add(clue.number)
    totals = whole["总价值"]
    if len(totals) == 1:
        return (float(next(iter(totals))),)
    if totals:
        return ()
    known = {metric:next(iter(values)) for metric, values in whole.items() if len(values) == 1}
    if (limits := cell_value_bounds(known)) is None:
        return ()
    return tuple(map(float, range(limits[0], limits[1]+1)))


def refine_average_candidates(scope: Scope, candidates: tuple[tuple[int, int], ...],
                              pool: tuple[CatalogItem, ...], stats: dict) -> tuple[tuple[int, int], ...]:
    """Apply confirmed clues to the count and value pairs allowed by the printed mean."""
    if not candidates or not pool:
        return ()
    group = stats.get(scope, {})
    whole = stats.get(ALL, {})
    minimum_area = min(item.width * item.height for item in pool)
    maximum_area = max(item.width * item.height for item in pool)
    other_groups = [values for key, values in stats.items() if key and key != scope and key[0] == scope[0]
                    and scope[0] in ("品质", "品类", "占格数")]
    whole_count = whole.get("总件数", 120) - sum(values.get("总件数", 0) for values in other_groups)
    whole_cells = whole.get("总占格数", 120) - sum(values.get("总占格数", 0) for values in other_groups)
    local_count = group.get("总件数")
    local_cells = group.get("总占格数")
    subtotal = group.get("总价值")
    room_value = whole.get("总价值", float("inf")) - sum(values.get("总价值", 0) for values in other_groups)
    minimum_count = ceil(local_cells / maximum_area) if local_cells is not None else 1
    maximum_count = min(whole_count, min(whole_cells, local_cells if local_cells is not None else 120) // minimum_area)
    return tuple((count, price) for count, price in candidates if minimum_count <= count <= maximum_count
                 and (local_count is None or count == local_count) and (subtotal is None or price == subtotal)
                 and price <= room_value)


@dataclass(frozen=True)
class AveragePriceCandidates:
    scope: Scope
    value: float
    display: str
    initial: tuple[tuple[int, int], ...]
    refined: tuple[tuple[int, int], ...]


def area(item: CatalogItem) -> int:
    return item.width * item.height


SELECTORS = {
    "占格最多": (area, max), "占格最少": (area, min),
    "最高品质": (lambda item: GRADES.index(item.rarity), max),
    "最高价值": (lambda item: item.price, max), "最低价值": (lambda item: item.price, min),
}


def answer(rule: ClueRule, slots: tuple[Slot, ...], items: tuple[CatalogItem, ...],
           categories: tuple[str, ...], rng: Random, *, artwork_prices: bool = False) -> ClueAnswer:
    kinds = rule.categories
    if rule.random_categories:
        kinds = tuple(sorted(rng.sample(categories, min(rule.random_categories, len(categories)))))
    selected = [
        (slot, item) for slot, item in zip(slots, items, strict=True)
        if (not kinds or item.category in kinds) and (rule.grade is None or rule.grade == item.rarity)
        and (rule.cells is None or rule.cells == area(item))
    ]
    if selected and rule.selector in SELECTORS:
        key, extreme = SELECTORS[rule.selector]
        target = extreme(key(item) for _, item in selected)
        selected = [(slot, item) for slot, item in selected if key(item) == target]
    if rule.count and len(selected) > rule.count:
        selected = rng.sample(selected, rule.count)
    visible = tuple(SeenItem(
        (slot.top, slot.left),
        (item.width, item.height) if "轮廓" in rule.reveals else None,
        item.rarity if "品质" in rule.reveals or rule.grade is not None else None,
        item.category if ("品类" in rule.reveals or len(rule.categories) == 1
                          or (rule.random_categories and "品质" in rule.reveals)) else None,
        item.price if artwork_prices and rule.full_artwork else None,
    ) for slot, item in selected) if rule.reveals else ()
    metric = rule.metric
    value = None
    if metric == "总件数":
        value = len(selected)
    elif metric == "总价值":
        value = sum(item.price for _, item in selected)
    elif metric == "总占格数":
        value = sum(area(item) for _, item in selected)
    elif selected:
        if metric == PER_CELL_VALUE:
            value = round(sum(item.price for _, item in selected) / sum(area(item) for _, item in selected), 2)
        elif metric in ("平均单件占格数", "平均单件价值"):
            get = area if metric == "平均单件占格数" else lambda item: item.price
            value = round(fmean(get(item) for _, item in selected), 2)
        elif metric in ("价值", "最高单件价值", "最低单件价值", "占格数", "最高品质"):
            only = selected[0][1]
            if metric == "价值":
                value = only.price
            elif metric == "占格数":
                value = area(only)
            elif metric == "最高品质":
                value = max((item.rarity for _, item in selected), key=GRADES.index)
            else:
                extreme = max if metric == "最高单件价值" else min
                value = extreme(item.price for _, item in selected)
    return ClueAnswer(visible, metric, value, rule.scope, kinds if rule.random_categories else ())


def item_keys(shape: Shape | None, rarity: str | None, category: str | None):
    attributes = [(index, field) for index, field in enumerate((shape, rarity, category)) if field is not None]
    for n in range(len(attributes), -1, -1):
        yield from combinations(attributes, n)


@dataclass(frozen=True)
class GroupPrior:
    count: float
    cells: float
    total: float


class CluePrior:
    BOX_DRAWS = 12

    def __init__(self, boxes: CatalogPrior, catalog: dict[Shape, list[CatalogItem]], *, record_average_counts: bool = False):
        rng = Random(3127)
        pools: dict[tuple, list[int]] = defaultdict(list)
        totals: dict[Scope, list[int]] = defaultdict(lambda: [0, 0, 0])
        averages: dict[Scope, Counter[tuple[int, int]]] = defaultdict(Counter)
        catalog_items = {item for items in catalog.values() for item in items}
        self.catalog_prices = frozenset(item.price for item in catalog_items)
        self.categories = tuple(sorted({item.category for item in catalog_items}))
        simulations = 0
        for name in boxes.training_ids:
            for _ in range(self.BOX_DRAWS):
                simulations += 1
                group_prices = defaultdict(list) if record_average_counts else None
                for item in boxes.sample(name, rng):
                    for key in item_keys((item.width, item.height), item.rarity, item.category):
                        pools[key].append(item.price)
                    for scope in (ALL, ("品质", item.rarity), ("品类", item.category), ("占格数", area(item))):
                        totals[scope][0] += 1
                        totals[scope][1] += area(item)
                        totals[scope][2] += item.price
                        if group_prices is not None:
                            group_prices[scope].append(item.price)
                if group_prices is not None:
                    for scope, prices in group_prices.items():
                        averages[scope][sum(prices), len(prices)] += 1
        self.item_prices = {key: fmean(values) for key, values in pools.items()}
        self.pool_floor = {}
        for item in catalog_items:
            for key in item_keys((item.width, item.height), item.rarity, item.category):
                self.pool_floor[key] = min(item.price, self.pool_floor.get(key, item.price))
        self.groups = {
            key: GroupPrior(*(value / simulations for value in group)) for key, group in totals.items()
        }
        self.average_observations = dict(averages)

    def average_conditioned_count(self, scope: Scope, average: float, fallback: float) -> float:
        if average <= 0 or not (observations := self.average_observations.get(scope)):
            return fallback
        # Compare log-price ratios and retain one prior layout's worth of weight for sparse matches.
        weighted_count, mass = max(1., fallback), 1.
        for (total, count), frequency in observations.items():
            if total <= 0:
                continue
            distance = log2(total / (count * average))
            weight = exp(-0.5 * distance * distance) * frequency / self.BOX_DRAWS
            weighted_count += count * weight
            mass += weight
        return weighted_count / mass

    def item_value(self, item: SeenItem) -> tuple[float, int]:
        if item.known_price is not None:
            return item.known_price, item.known_price
        keys = tuple(item_keys(item.shape, item.rarity, item.category))
        estimate = next(self.item_prices[key] for key in keys if key in self.item_prices)
        lower = next(self.pool_floor[key] for key in keys if key in self.pool_floor)
        return max(estimate, lower), lower


def z_price_floor(prior: CluePrior, highest_grade: str | None, group: dict) -> int:
    if highest_grade is not None and highest_grade != "Z":
        return 0
    count = group.get("总件数", 1 if highest_grade == "Z" else 0)
    if type(count) is not int or count <= 0:
        return 0
    floor = count * prior.pool_floor.get(((1, "Z"),), 0)
    known_total = group.get("总价值")
    return floor if known_total is None or known_total >= floor else 0


class ClueBook:
    """Keep one copy of each revealed attribute and quantified group."""

    def __init__(self):
        self.items: dict[Anchor, SeenItem] = {}
        self.groups: dict[Scope, dict[str, int | float]] = defaultdict(dict)
        self.item_lower = 0
        self.maximum_grade = None

    def learn(self, clue: ClueAnswer) -> None:
        for item in clue.items:
            prior = self.items.get(item.anchor, SeenItem(item.anchor))
            self.items[item.anchor] = SeenItem(item.anchor, item.shape or prior.shape,
                                              item.rarity or prior.rarity, item.category or prior.category,
                                              item.known_price if item.known_price is not None else prior.known_price)
        if isinstance(clue.number, (int, float)):
            if clue.scope and clue.metric:
                self.groups[clue.scope][clue.metric] = clue.number
            elif clue.metric in ("价值", "最高单件价值", "最低单件价值"):
                self.item_lower = max(self.item_lower, int(clue.number))
        elif clue.metric == "最高品质" and clue.scope == ALL and clue.number in GRADES:
            self.maximum_grade = GRADES.index(clue.number)

    def revealed_price_floor(self, prior: CluePrior) -> int:
        highest_grade = GRADES[self.maximum_grade] if self.maximum_grade is not None else None
        return max(self.item_lower, z_price_floor(prior, highest_grade, self.groups.get(("品质", "Z"), {})))

    def estimate(self, base: float, prior: CluePrior, *, average_count_bounds: dict | None = None,
                 average_count_hints: dict[Scope, float] | None = None,
                 conditional_average_counts: bool = False,
                 item_baseline_by_grade: bool = False) -> tuple[float, float]:
        whole = self.groups.get(ALL, {})
        exact = whole.get("总价值")
        if exact is not None:
            return float(exact), 8.0
        if (bounds := cell_value_bounds(whole)) is not None:
            return fmean(bounds), 8.0
        # Several groups can overlap. Sum disjoint groups of one kind and
        # combine those estimates without counting an item in two partitions.
        estimates = []
        balances = defaultdict(lambda: [0., 0, 0.])
        floor = self.revealed_price_floor(prior)
        groups = dict(self.groups)
        if self.maximum_grade is not None:
            for grade in GRADES[self.maximum_grade+1:]:
                groups.setdefault(("品质", grade), {"总价值": 0})
        for scope, observed in groups.items():
            if scope[0] == COMPOUND_SCOPE:
                # Joint filters may overlap each other and the ordinary partitions.
                floor = max(floor, group_value_floor(observed) or 0)
                continue
            known = prior.groups.get(scope, GroupPrior(0, 0, 0))
            if (total := observed.get("总价值")) is not None:
                guessed, lower, weight = total, total, 1.0
            elif PER_CELL_VALUE in observed and (cells := observed.get("总占格数", known.cells)):
                limits = cell_value_bounds(observed)
                guessed = cells * observed[PER_CELL_VALUE]
                lower, weight = (limits[0], .6) if limits else (0, .3)
            elif "平均单件价值" in observed:
                count = observed.get("总件数", known.count)
                observed_mean = observed["平均单件价值"]
                if "总件数" not in observed:
                    if average_count_hints and scope in average_count_hints:
                        count = average_count_hints[scope]
                    elif conditional_average_counts:
                        count = prior.average_conditioned_count(scope, observed_mean, count)
                    if average_count_bounds and scope in average_count_bounds:
                        minimum, maximum = average_count_bounds[scope]
                        count = min(maximum, max(minimum, count))
                guessed = count * observed_mean
                lower = max(0, count * (observed_mean - .005)) if "总件数" in observed else 0
                weight = .6 if "总件数" in observed else .3
            elif "总件数" in observed and known.count:
                guessed, lower, weight = known.total * observed["总件数"] / known.count, 0, .22
            elif "总占格数" in observed and known.cells:
                guessed, lower, weight = known.total * observed["总占格数"] / known.cells, 0, .17
            else:
                continue
            part = balances[scope[0]]
            part[0] += guessed - known.total
            part[1] += lower
            part[2] += weight
        for adjustment, lower, weight in balances.values():
            estimates.append((base + adjustment, min(1.6, weight)))
            floor = max(floor, lower)
        if self.items:
            known = [prior.item_value(item) for item in self.items.values()]
            if item_baseline_by_grade:
                # Reveals can target a grade. Its frequency among visible pieces is then not a box-wide sample.
                baseline = sum(prior.item_prices.get(((1, item.rarity),), prior.item_prices[()])
                               for item in self.items.values())
            else:
                baseline = len(known)*prior.item_prices[()]
            adjustment = sum(value for value, _ in known) - baseline
            estimates.append((base + adjustment, min(1.3, len(known)*.12)))
            floor = max(floor, sum(lower for _, lower in known))
        weight = sum(mass for _, mass in estimates)
        center = (base + sum(number * mass for number, mass in estimates)) / (1 + weight)
        return max(1.0, floor, center), weight


class BoardClueMemory:
    """Remember stable grid observations within one match."""

    def __init__(self):
        self.first_shape: dict[BoardRect, float] = {}
        self.first_label: dict[tuple[int, int, str, str], float] = {}
        self.shapes: set[BoardRect] = set()
        self.purchase_shapes: dict[int, set[BoardRect]] = defaultdict(set)
        self.labels: dict[tuple[int, int, str], set[str]] = defaultdict(set)
        self.artwork: dict[BoardRect, set[tuple[str, str | None, int | None]]] = defaultdict(set)

    @staticmethod
    def rectangle(item: dict) -> BoardRect:
        return item["top"], item["left"], item["width"], item["height"]

    @staticmethod
    def overlaps(a: BoardRect, b: BoardRect) -> bool:
        top, left, width, height = a
        other_top, other_left, other_width, other_height = b
        return (top < other_top+other_height and other_top < top+height
                and left < other_left+other_width and other_left < left+width)

    def observe(self, event: dict, at: float | None = None) -> None:
        if event.get("phase") not in BOARD_MEMORY_PHASES or not event.get("cells"):
            return
        at = event.get("seconds") if at is None else at
        if type(at) not in (int, float):
            return
        shapes = {self.rectangle(item) for item in visible_shapes(event)}
        round_ = event.get("round")
        if event["phase"] == "线索购买" and type(round_) is int and 1 <= round_ <= 4:
            self.purchase_shapes[round_].update(shapes)
        for shape in shapes:
            if at-self.first_shape.setdefault(shape, at) >= .25:
                self.shapes.add(shape)
        for match in event.get("item_artwork_matches", ()):
            rect = self.rectangle(match)
            rarity, category = match.get("rarity"), match.get("category")
            if rect not in shapes or rarity not in GRADES or (category is not None and category not in CATEGORIES):
                continue
            price = match.get("price_from_settlements")
            references = match.get("price_reference_matches")
            if (type(price) is not int or price <= 0 or type(references) is not int
                    or references < MIN_ARTWORK_PRICE_REFERENCES):
                price = None
            if category is not None or price is not None:
                self.artwork[rect].add((rarity, category, price))
        for cell in event["cells"]:
            for field in ("rarity", "category_icon"):
                if value := cell.get(field):
                    key = cell["row"], cell["column"], field
                    if at-self.first_label.setdefault((*key, value), at) >= .25:
                        self.labels[key].add(value)

    def labels_in(self, rect: BoardRect, field: str, current: dict) -> set[str]:
        row, col, width, height = rect
        locations = [(r, c, field) for r in range(row, row+height) for c in range(col, col+width)]
        visible = {current[key] for key in locations if key in current}
        return visible or {value for key in locations for value in self.labels.get(key, ())}

    def missing_shapes(self, current: set[BoardRect], catalog: dict[Shape, list[CatalogItem]], *,
                       purchase_round: int | None = None) -> tuple[BoardRect, ...]:
        confirmed = self.shapes if purchase_round is None else self.shapes & self.purchase_shapes.get(purchase_round, set())
        hidden = sorted(rect for rect in confirmed if rect[2:] in catalog
                        and not any(self.overlaps(rect, other) for other in current))
        return tuple(rect for rect in hidden
                     if not any(rect != other and self.overlaps(rect, other) for other in hidden))

    def items(self, view: dict, catalog: dict[Shape, list[CatalogItem]], *,
              include_unpriced_artwork: bool = False,
              confirmed_totals: dict[Scope, int] | None = None) -> tuple[SeenItem, ...]:
        current = {self.rectangle(item): item for item in price_shapes(view, catalog)}
        current_labels = {(cell["row"], cell["column"], key): value for cell in view.get("cells", ())
                          for key in ("rarity", "category_icon") if (value := cell.get(key))}
        current.update(dict.fromkeys(self.missing_shapes(set(current), catalog)))
        known = []
        artwork = {}
        for rect, prior in current.items():
            if prior is not None and not prior["candidates"]:
                continue
            grades = self.labels_in(rect, "rarity", current_labels)
            categories = self.labels_in(rect, "category_icon", current_labels)
            grade = next(iter(grades)) if len(grades) == 1 else None
            category = next(iter(categories)) if len(categories) == 1 else None
            rows = catalog[rect[2:]]
            if not any((grade is None or row.rarity == grade) and (category is None or row.category == category)
                       for row in rows):
                if prior is None:
                    continue
                grade, category = prior["rarity"], prior["category"]
            piece = SeenItem(rect[:2], rect[2:], grade, category)
            known.append(piece)
            matches = self.artwork.get(rect, ())
            if len(matches) == 1:
                art_grade, art_category, art_price = next(iter(matches))
                if ((not grades or grades == {art_grade}) and len(categories) <= 1
                        and (art_category is None or not categories or categories == {art_category})):
                    candidate_category = category or art_category
                    prices = {row.price for row in rows if row.rarity == art_grade
                              and (candidate_category is None or row.category == candidate_category)}
                    if art_price in prices or (include_unpriced_artwork and prices):
                        artwork[piece.anchor] = SeenItem(piece.anchor, piece.shape, art_grade, candidate_category,
                                                        art_price if art_price in prices else None)
        if not artwork:
            return tuple(known)
        blocked = self.artwork_conflicts(known, artwork, catalog, confirmed_totals) if confirmed_totals else set()
        return tuple(artwork.get(piece.anchor, piece) if piece.anchor not in blocked else piece for piece in known)

    @staticmethod
    def artwork_conflicts(known: list[SeenItem], artwork: dict[Anchor, SeenItem],
                          catalog: dict[Shape, list[CatalogItem]], totals: dict[Scope, int]) -> set[Anchor]:
        blocked = set()
        lows = {}
        for scope, total in totals.items():
            filters = () if scope == ALL else scope[1] if scope[0] == COMPOUND_SCOPE else (scope,)
            prices = {item.anchor: item.known_price for item in artwork.values()
                      if item.known_price is not None and known_in_group(item, filters)}
            if not prices:
                continue
            baseline = {}
            for item in known:
                if not known_in_group(item, filters):
                    continue
                if item.anchor not in lows:
                    lows[item.anchor] = min(row.price for row in catalog[item.shape]
                                            if (item.rarity is None or row.rarity == item.rarity)
                                            and (item.category is None or row.category == item.category))
                baseline[item.anchor] = lows[item.anchor]
            # Remove only conflicts introduced by the artwork price, without changing the direct clues.
            if sum(baseline.values()) <= total < sum((baseline | prices).values()):
                blocked.update(prices)
        return blocked


class RecordedClues:
    """Translate visible clues and a current board into the simulation's information set."""

    def __init__(self, *, remember_board: bool = False, use_totals_table: bool = False):
        self.readings = defaultdict(lambda: defaultdict(dict))
        self.receipts = set()
        self.average_texts = defaultdict(set)
        self.board_memory = BoardClueMemory() if remember_board else None
        self.selector_sightings = defaultdict(lambda: defaultdict(dict))
        self.selector_receipts = set()
        self.purchase_selector_texts = defaultdict(set)
        self.table_readings: dict[tuple[Scope, str], dict[tuple[float, float], set[float]]] | None = (
            defaultdict(lambda: defaultdict(set)) if use_totals_table else None
        )

    def observe(self, event: dict, at: float | None = None) -> None:
        if self.board_memory is not None:
            self.board_memory.observe(event, at)
        when = event.get("seconds") if at is None else at
        if self.table_readings is not None and type(when) in (float, int):
            for scope, metric, value, quantum in table_numbers(event.get("totals_table", [])):
                self.table_readings[scope, metric][value, quantum].add(when)
        trial = event.get("experiment") or {}
        receipt = trial.get("visible_result") if trial.get("evidence") == "数值回执" else None
        award = event.get("auction_award") or {}
        award_answer = award.get("visible_result") if award.get("evidence") == "数值回执" else None
        self.observe_selectors(event, when, trial)
        if award_answer:
            self.observe_selectors({"phase": "线索拍卖", "round": award.get("round"),
                                    "video_frame": event.get("video_frame")}, when, award)
        sources = [(card["clue"], False) for card in event.get("clues", [])]
        sources += [(clue, False) for clue in event.get("history", [])]
        if receipt:
            sources.append((receipt, True))
        if award_answer:
            sources.append((award_answer, True))
        unique = set()
        for clue, confirmed in sources:
            value = clue.get("value")
            rule = ClueRule.read(clue)
            if rule is None or rule.metric is None:
                continue
            if type(value) in (int, float):
                if not 0 <= value <= 100_000_000:
                    continue
                if rule.metric in ("占格数", "总占格数", "总件数", "平均单件占格数") and value > 120:
                    continue
            elif rule.metric != "最高品质" or value not in GRADES:
                continue
            if not rule.scope and rule.metric not in ("价值", "最高单件价值", "最低单件价值"):
                continue
            # Unscoped single-item values can be different clues with different answers.
            if not rule.scope and not confirmed:
                continue
            key = rule.scope, rule.metric
            unique.add((key, value))
            if rule.scope and rule.metric in (PER_CELL_VALUE, "平均单件价值"):
                printed = clue.get("value_text") or effect(clue.get("text") or "").get("value_text")
                if printed:
                    self.average_texts[key, value].add(printed.replace(",", ""))
            if confirmed:
                self.receipts.add((key, value))
        frame = event.get("video_frame")
        capture = event.get("capture_ns")
        identity = (("frame", frame) if type(frame) is int else
                    ("capture", capture) if type(capture) is int else ("time", when))
        for key, value in unique:
            frames = self.readings[key][value]
            if type(when) in (int, float):
                frames.setdefault(identity, when)

    def observe_selectors(self, event: dict, when: float | None, trial: dict) -> None:
        turn, phase = event.get("round"), event.get("phase")
        if type(when) not in (int, float) or type(turn) is not int or not 1 <= turn <= 4:
            return
        receipt = trial.get("visible_result") if trial.get("evidence") == "数值回执" else None
        if phase not in ("线索购买", "公共线索") and not (phase == "线索拍卖" and receipt):
            return
        frame = event.get("video_frame")
        identity = ("frame", frame) if type(frame) is int else ("time", when)

        def observe_answer(clue, slot, receipt=False):
            kind = clue.get("selector")
            metric = clue.get("metric")
            value = clue.get("value")
            if (kind not in ("占格最多", "最高品质") or metric not in ("价值", "占格数")
                    or clue.get("random_items") != 1 or clue.get("random_categories") or clue.get("unresolved_grade")
                    or clue.get("filter_grade") or clue.get("filter_type") or clue.get("filter_cells")
                    or type(value) is not int or not 0 < value <= (12 if metric == "占格数" else 100_000_000)):
                return
            signature = kind, metric, value
            if phase == "线索购买" and not receipt:
                self.purchase_selector_texts[turn].add(signature)
                return
            if phase == "公共线索" and signature in self.purchase_selector_texts[turn]:
                return
            key = phase, turn, slot, kind, metric
            self.selector_sightings[key][value].setdefault(identity, when)
            if receipt:
                self.selector_receipts.add((key, value))

        for card in event.get("clues", []):
            if phase == "线索购买" or card.get("button") is None:
                observe_answer(card["clue"], card.get("slot"))
        if phase in ("线索购买", "线索拍卖") and receipt:
            observe_answer(receipt, trial.get("slot"), receipt=True)

    def confirmed_selectors(self):
        for key, group in self.selector_sightings.items():
            if len(group) != 1:
                continue
            value, seen = next(iter(group.items()))
            times = seen.values()
            if (key, value) in self.selector_receipts or len(seen) >= 2 and max(times) - min(times) >= .25:
                yield (*key, value)

    def selector_price_floor(self, prior: CluePrior) -> int:
        return max((value for _, _, _, _, metric, value in self.confirmed_selectors()
                    if metric == "价值" and value in prior.catalog_prices), default=0)

    def confirmed_z_price_floor(self, prior: CluePrior) -> int:
        group = {}
        highest = None
        for scope, metric, value in self.confirmed_numbers():
            if scope == ("品质", "Z"):
                group[metric] = value
            elif scope == ALL and metric == "最高品质":
                highest = value
        return z_price_floor(prior, highest, group)

    def confirmed_numbers(self):
        for (scope, metric), values in self.readings.items():
            for value, frames in values.items():
                if scope is not None and len(values) != 1:
                    continue
                times = frames.values()
                if (((scope, metric), value) in self.receipts or
                        (len(frames) >= 2 and max(times)-min(times) >= .12)):
                    yield scope, metric, value

    def whole_cell_value_bounds(self) -> tuple[int, int] | None:
        return cell_value_bounds({metric: value for scope, metric, value in self.confirmed_numbers() if scope == ALL})

    def confirmed_cell_value_text(self) -> str | None:
        texts = {text for scope, metric, _, text in self.confirmed_average_texts()
                 if scope == ALL and metric == PER_CELL_VALUE}
        return next(iter(texts)) if len(texts) == 1 else None

    def confirmed_average_texts(self):
        for scope, metric, value in self.confirmed_numbers():
            words = self.average_texts.get(((scope, metric), value), ())
            if len(words) == 1:
                yield scope, metric, value, next(iter(words))

    def item_average_groups(self, catalog: dict, pools: dict | None = None) -> tuple[AveragePriceCandidates, ...]:
        stats = defaultdict(dict)
        for scope, metric, value in self.confirmed_numbers():
            stats[scope][metric] = value
        whole = stats[ALL]
        pools = {} if pools is None else pools
        groups = []
        for scope, metric, value, text in self.confirmed_average_texts():
            if metric != "平均单件价值" or value <= 0:
                continue
            if scope not in pools:
                pools[scope] = scoped_items(catalog, scope)
            pool = pools[scope]
            initial = item_average_price_candidates(text, pool, maximum_cells=whole.get("总占格数", 120),
                                                    maximum_count=whole.get("总件数", 120))
            groups.append(AveragePriceCandidates(scope, value, text, initial,
                          refine_average_candidates(scope, initial, pool, stats)))
        return tuple(groups)

    def estimate(self, visible: dict, base: float, prior: CluePrior,
                 catalog: dict[Shape, list[CatalogItem]], *, use_average_counts: bool = False,
                 average_count_hints: dict[Scope, float] | None = None,
                 conditional_average_counts: bool = False,
                 item_baseline_by_grade: bool = False) -> tuple[float, float]:
        book = ClueBook()
        verified_totals = {}
        for scope, metric, value in self.confirmed_numbers():
            book.learn(ClueAnswer(metric=metric, number=value, scope=scope))
            if scope is not None and metric == "总价值" and type(value) is int:
                verified_totals[scope] = value
        if floor := self.selector_price_floor(prior):
            book.learn(ClueAnswer(metric="价值", number=floor))
        for scope, metric, value in self.confirmed_table_values():
            if metric not in book.groups.get(scope, {}):
                book.learn(ClueAnswer(metric=metric, number=value, scope=scope))
        if self.board_memory is not None:
            pieces = self.board_memory.items(visible, catalog, confirmed_totals=verified_totals)
        else:
            pieces = tuple(SeenItem((item["top"], item["left"]), (item["width"], item["height"]),
                                    item["rarity"], item["category"])
                           for item in price_shapes(visible, catalog) if item["candidates"] > 0)
        book.learn(ClueAnswer(items=pieces))
        bounds = ({group.scope:(group.refined[0][0], group.refined[-1][0])
                   for group in self.item_average_groups(catalog) if group.refined} if use_average_counts else None)
        center, precision = book.estimate(base, prior, average_count_bounds=bounds, average_count_hints=average_count_hints,
                                          conditional_average_counts=conditional_average_counts,
                                          item_baseline_by_grade=item_baseline_by_grade)
        return center, 1 + precision

    def confirmed_table_values(self):
        for (scope, metric), readings in (self.table_readings or {}).items():
            if len(readings) != 1:
                continue
            (value, quantum), times = next(iter(readings.items()))
            plain = self.readings.get((scope, metric), {})
            matching = [n for n in plain if isinstance(n, (int, float)) and abs(n-value) <= quantum]
            if len(plain) == len(matching) == 1:
                yield scope, metric, matching[0]
            elif not plain and len(times) >= 2 and max(times)-min(times) >= .25:
                yield scope, metric, max(0, value-quantum)
