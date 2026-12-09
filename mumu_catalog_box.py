"""Generate hidden box prices from observed layouts and compatible catalogue rows."""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import accumulate
import json
from math import exp, gcd, sqrt
from pathlib import Path
from random import Random
from statistics import fmean, quantiles

import numpy as np

from mumu_box_value import CATALOG_PATH, CatalogItem, read_catalog


@dataclass(frozen=True)
class Slot:
    top: int
    left: int
    width: int
    height: int
    rarity: str | None
    category: str | None = None

    @property
    def kind(self) -> tuple[int, int, str | None]:
        return self.width, self.height, self.rarity

    @property
    def rectangle(self) -> tuple[int, int, int, int]:
        return self.top, self.left, self.width, self.height


@dataclass(frozen=True)
class Layout:
    recording: str
    value: int
    slots: tuple[Slot, ...]


@dataclass(frozen=True)
class ValuePlan:
    target_deltas: tuple[int, ...]
    candidates: tuple[tuple[tuple[CatalogItem, int, float], ...], ...]
    suffix_weights: tuple[np.ndarray, ...]


def read_layouts(audit: Path) -> list[Layout]:
    return layouts_from_audit(json.loads(audit.read_text(encoding="utf-8")))


def layouts_from_audit(data: dict) -> list[Layout]:
    layouts = []
    for match in data["matches"]:
        band, value = match.get("catalog_price_range"), match["settled_value"]
        if not band or not match["items"]:
            continue
        if any(c["combined"] != c["clue"] for c in match["checks"]):
            continue
        slots = tuple(Slot(**{field: piece[field] for field in ("top", "left", "width", "height", "rarity")},
                           category=piece.get("category"))
                      for piece in match["items"])
        layouts.append(Layout(f"{data['data_folder']}/{match['match']}", value, slots))
    return layouts


def compatible_items(slot: Slot, pool: list[CatalogItem] | tuple[CatalogItem, ...]) -> tuple[CatalogItem, ...]:
    return tuple(item for item in pool if (slot.rarity is None or item.rarity == slot.rarity)
                 and (slot.category is None or item.category == slot.category))


def empirical_value_ranges(observed: dict[str, int]) -> dict[str, tuple[int, int]]:
    """Let each observed layout cover a local interval in the room's value distribution."""
    totals = sorted(set(observed.values()))
    if len(observed) < 4 or len(totals) < 2:
        return {recording:(value, value) for recording, value in observed.items()}
    lower_quartile, _, upper_quartile = quantiles(observed.values(), method="inclusive")
    bandwidth = round((upper_quartile-lower_quartile)/sqrt(len(observed)))
    intervals = {}
    for index, value in enumerate(totals):
        low, high = max(1, value-bandwidth), value+bandwidth
        if index:
            low = max(low, (totals[index-1]+value+1)//2)
        if index+1 < len(totals):
            high = min(high, (value+totals[index+1])//2)
        intervals[value] = low, high
    return {recording:intervals[value] for recording, value in observed.items()}


def _price_sum_inputs(layout: Layout, catalog: dict[tuple[int, int], list[CatalogItem]],
                      known: dict[Slot, int] | None = None):
    known = known or {}
    prices = [
        sorted({item.price for item in compatible_items(slot, catalog.get((slot.width, slot.height), ()))
                if slot not in known or item.price == known[slot]})
        for slot in layout.slots
    ]
    if not prices or not all(prices) or type(layout.value) is not int:
        return None
    floors = [options[0] for options in prices]
    extra = layout.value - sum(floors)
    variations = [[price-low for price in options] for options, low in zip(prices, floors, strict=True)]
    unit = gcd(*(value for options in variations for value in options)) or 1
    if extra < 0 or extra % unit or extra > sum(options[-1] for options in variations):
        return None
    target = extra // unit
    deltas = [[value//unit for value in options if value <= extra] for options in variations]
    return floors, deltas, unit, target


def _reachable_price_sums(choices, target: int) -> list[int]:
    limit = (1 << (target+1)) - 1
    totals = [1]
    for options in choices:
        following = 0
        for delta in options:
            following |= totals[-1] << delta
        totals.append(following & limit)
    return totals


def _reflected_sums(bits: int, target: int) -> int:
    return int(f"{bits:0{target+1}b}"[::-1], 2)


def feasible_prices(layout: Layout, catalog: dict[tuple[int, int], list[CatalogItem]],
                    known: dict[Slot, int] | None = None) -> dict[Slot, set[int]] | None:
    """Find each slot's prices that can still sum to the verified settlement."""
    if (inputs := _price_sum_inputs(layout, catalog, known)) is None:
        return None
    floors, deltas, unit, target = inputs
    prefix = _reachable_price_sums(deltas, target)
    if not prefix[-1] & (1 << target):
        return None
    suffix = _reachable_price_sums(reversed(deltas), target)
    possible = {}
    for slot, options, low, left, right in zip(layout.slots, deltas, floors, prefix[:-1], suffix[-2::-1], strict=True):
        # Reflect the suffix sums so the same bit position denotes a balanced prefix.
        reflected = _reflected_sums(right, target)
        possible[slot] = {low+delta*unit for delta in options if left & (reflected >> delta)}
    return possible


@dataclass(frozen=True)
class GroupPriceSums:
    base: int
    unit: int
    sums: int

    @property
    def bounds(self) -> tuple[int, int]:
        first = (self.sums & -self.sums).bit_length()-1
        return self.base+first*self.unit, self.base+(self.sums.bit_length()-1)*self.unit

    def intersects(self, low: int, high: int) -> bool:
        first = max(0, (low-self.base+self.unit-1)//self.unit)
        last = min(self.sums.bit_length()-1, (high-self.base)//self.unit)
        return first <= last and bool((self.sums >> first) & ((1 << (last-first+1))-1))


def feasible_group_prices(layout: Layout, catalog: dict[tuple[int, int], list[CatalogItem]],
                          selected: frozenset[Slot]) -> GroupPriceSums | None:
    """Constrain the selected slots' joint value to an attainable whole-box settlement."""
    if not selected.issubset(layout.slots) or (inputs := _price_sum_inputs(layout, catalog)) is None:
        return None
    floors, deltas, unit, target = inputs
    inside, outside = [], []
    base = 0
    for slot, low, options in zip(layout.slots, floors, deltas, strict=True):
        if slot in selected:
            base += low
            inside.append(options)
        else:
            outside.append(options)
    group = _reachable_price_sums(inside, target)[-1]
    rest = _reachable_price_sums(outside, target)[-1]
    sums = group & _reflected_sums(rest, target)
    return GroupPriceSums(base, unit, sums) if sums else None


class CatalogPrior:
    def __init__(self, layouts: list[Layout], training_ids: set[str], catalog: dict, *, category_prior: bool = False,
                 item_prior: bool = False):
        self.layouts = {layout.recording: layout for layout in layouts}
        train = [layout for layout in layouts if layout.recording in training_ids]
        if len(train) < 3:
            raise ValueError("图鉴盘面模型至少需要三局训练集中的已核对盘面")
        self.training_ids = tuple(layout.recording for layout in train)
        self.pools = {}
        for key in {slot.kind for layout in layouts for slot in layout.slots}:
            width, height, grade = key
            self.pools[key] = [item for item in catalog[width, height] if grade is None or item.rarity == grade]
            if not self.pools[key]:
                raise ValueError(f"图鉴中没有对应的藏品 {key}")
        categories = Counter((slot.kind, slot.category) for layout in train for slot in layout.slots
                             if category_prior and slot.category)
        self.category_evidence = sum(categories.values())
        self.category_adjustment = {}
        self.item_observations = Counter()
        if item_prior:
            for layout in train:
                for slot, prices in (feasible_prices(layout,catalog) or {}).items():
                    if len(prices) != 1:
                        continue
                    candidates = {item for item in compatible_items(slot,self.pools[slot.kind]) if item.price in prices}
                    if len(candidates) == 1:
                        self.item_observations[next(iter(candidates))] += 1
        self.training_slots = sum(len(layout.slots) for layout in train)
        for key, candidates in self.pools.items():
            counts_by_type = Counter(item.category for item in candidates)
            observed = sum(categories[key, name] for name in counts_by_type)
            if observed:
                # Smooth counts toward the catalogue mix when only a few items were shown.
                self.category_adjustment[key] = {
                    name: (10 + categories[key, name]*len(candidates)/count)/(10 + observed)
                    for name, count in counts_by_type.items()
                }
        counts = Counter(slot.kind for layout in train for slot in layout.slots)
        target = sum(layout.value for layout in train)
        low, high = 1.0, 1.0e10
        for _ in range(36):
            scale = sqrt(low * high)
            predicted = sum(count * self._weighted(key, scale)[1] for key, count in counts.items())
            if predicted < target:
                low = scale
            else:
                high = scale
        self.scale = sqrt(low * high)
        self.tables = {key: self._weighted(key, self.scale) for key in self.pools}
        self.price_unit = gcd(*(item.price for pool in catalog.values() for item in pool))
        self.value_plans: dict[tuple[str, int, int], ValuePlan | None] = {}

    def item_weight(self, key, item: CatalogItem) -> float:
        return self.category_adjustment.get(key, {}).get(item.category, 1.) * (1.+self.item_observations[item]/3.)

    def _weighted(self, key: tuple[int, int, str | None], scale: float) -> tuple[list[float], float]:
        items = self.pools[key]
        reference = min(item.price for item in items)
        weights = [exp(-(item.price-reference)/scale)*self.item_weight(key,item) for item in items]
        cumulative = list(accumulate(weights))
        return cumulative, sum(w*item.price for w, item in zip(weights, items, strict=True)) / cumulative[-1]

    def expected(self, recording: str) -> float:
        return sum(self.tables[slot.kind][1] for slot in self.layouts[recording].slots)

    def sample(self, recording: str, rng: Random) -> tuple[CatalogItem, ...] | None:
        layout = self.layouts.get(recording)
        if layout is None:
            return None
        items = []
        for slot in layout.slots:
            cumulative, _ = self.tables[slot.kind]
            index = bisect_left(cumulative, rng.random()*cumulative[-1])
            items.append(self.pools[slot.kind][index])
        return tuple(items)

    def _plan_for_values(self, layout: Layout, low: int, high: int) -> ValuePlan | None:
        pools = [compatible_items(slot, self.pools[slot.kind]) for slot in layout.slots]
        if not all(pools) or not self.price_unit:
            return None
        floors = [min(item.price for item in pool) for pool in pools]
        floor_total = sum(floors)
        ceiling_total = sum(max(item.price for item in pool) for pool in pools)
        min_delta = (max(floor_total, low) - floor_total + self.price_unit - 1) // self.price_unit
        max_delta = (min(ceiling_total, high) - floor_total) // self.price_unit
        if max_delta < min_delta:
            return None
        # At a fixed total the exponential price weight has the same product
        # for every assignment. Category and observed item weights still vary.
        extra = max_delta * self.price_unit
        candidates = tuple(tuple((item, (item.price-floor)//self.price_unit,self.item_weight(slot.kind,item))
                                  for item in pool if item.price-floor <= extra)
                           for slot, pool, floor in zip(layout.slots, pools, floors, strict=True))
        suffix = [np.ones(1, dtype=np.float64)]
        for options in reversed(candidates):
            price_weights = defaultdict(float)
            for _, delta, weight in options:
                price_weights[delta] += weight
            tail = suffix[-1]
            totals = np.zeros(min(max_delta+1, len(tail)+max(price_weights)), dtype=np.float64)
            for delta, weight in price_weights.items():
                count = min(len(tail), len(totals)-delta)
                if count > 0:
                    totals[delta:delta+count] += tail[:count]*weight
            suffix.append(totals)
        feasible = tuple(int(delta)+min_delta for delta in np.flatnonzero(suffix[-1][min_delta:] > 0))
        if not feasible:
            return None
        return ValuePlan(feasible, candidates, tuple(reversed(suffix[:-1])))

    def sample_at_settlement(self, recording: str, rng: Random) -> tuple[CatalogItem, ...] | None:
        """Sample compatible items that sum to the recorded box value."""
        layout = self.layouts.get(recording)
        if layout is None:
            return None
        return self.sample_in_range(recording, rng, (layout.value, layout.value))

    def item_frequencies(self, recordings, draws: int = 16, *, ranges: dict[str, tuple[int, int]] | None = None
                         ) -> tuple[dict[CatalogItem, float], int]:
        rng = Random(70291)
        observations = dict.fromkeys(self.item_observations, 0)
        reconstructed = 0
        for recording in recordings:
            for _ in range(draws):
                items = (self.sample_in_range(recording, rng, ranges[recording]) if ranges and recording in ranges
                         else self.sample_at_settlement(recording, rng))
                if items is None:
                    break
                reconstructed += 1
                for item in items:
                    observations[item] = observations.get(item,0)+1
        return ({item:count/reconstructed for item,count in observations.items()} if reconstructed else {},reconstructed)

    def _value_plan(self, recording: str, bounds: tuple[int, int]) -> ValuePlan | None:
        layout = self.layouts.get(recording)
        if layout is None:
            return None
        key = recording, *bounds
        if key not in self.value_plans:
            self.value_plans[key] = self._plan_for_values(layout, *bounds)
        return self.value_plans[key]

    def supports_value_range(self, recording: str, bounds: tuple[int, int]) -> bool:
        return self._value_plan(recording, bounds) is not None

    def sample_in_range(self, recording: str, rng: Random, bounds: tuple[int, int]) -> tuple[CatalogItem, ...] | None:
        """Draw uniformly from the reachable totals, then sample items at that total."""
        plan = self._value_plan(recording, bounds)
        if plan is None:
            return None
        remaining = plan.target_deltas[0] if len(plan.target_deltas) == 1 else rng.choice(plan.target_deltas)
        items = []
        for candidates, suffix in zip(plan.candidates, plan.suffix_weights, strict=True):
            weighted = [(item, delta, weight*suffix[remaining-delta]) for item, delta, weight in candidates
                        if 0 <= remaining-delta < len(suffix)]
            item, delta, _ = rng.choices(weighted, [weight for _, _, weight in weighted])[0]
            items.append(item)
            remaining -= delta
        return tuple(items)


def validate(layouts: list[Layout], catalog: dict, warmup: int = 7,
             *, compare_category_prior: bool = False) -> dict:
    cases = []
    rng = Random(1126)
    for i in range(warmup, len(layouts)):
        past, current = layouts[:i], layouts[i]
        train_ids = {layout.recording for layout in past}
        model = CatalogPrior(layouts, train_ids, catalog)
        values = sorted(sum(item.price for item in model.sample(current.recording, rng)) for _ in range(384))
        cases.append({"observed_layout": current.recording, "actual": current.value,
                      "historical_mean": round(fmean(layout.value for layout in past)),
                      "predicted_mean_from_hidden_layout": round(model.expected(current.recording)),
                      "sample_interval_90": [values[19], values[364]], "price_scale": round(model.scale)})
        if compare_category_prior:
            adjusted = CatalogPrior(layouts, train_ids, catalog, category_prior=True)
            cases[-1]["predicted_with_past_categories"] = round(adjusted.expected(current.recording))
            cases[-1]["earlier_direct_category_labels"] = adjusted.category_evidence
    result = {"layouts": len(layouts), "forward_tests": len(cases),
            "historical_mean_mae": round(fmean(abs(x["historical_mean"]-x["actual"]) for x in cases)) if cases else None,
            "catalog_layout_mae": round(fmean(abs(x["predicted_mean_from_hidden_layout"]-x["actual"])
                                             for x in cases)) if cases else None,
            "interval_hits": sum(x["sample_interval_90"][0] <= x["actual"] <= x["sample_interval_90"][1] for x in cases),
            "matches": cases}
    if compare_category_prior and cases:
        result["catalog_category_prior_mae"] = round(fmean(abs(row["predicted_with_past_categories"]-row["actual"])
                                                           for row in cases))
        result["category_prior_source"] = "较早盘面中有图标证据的品类。线索只显示部分藏品，可能有选择偏差。"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="用结算盘面与图鉴约束模拟出箱价格")
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-category-prior", action="store_true", help="只用较早盘面中确认的品类调整候选概率")
    args = parser.parse_args()
    report = validate(read_layouts(args.audit), read_catalog(CATALOG_PATH),
                      compare_category_prior=args.compare_category_prior)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "matches"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
