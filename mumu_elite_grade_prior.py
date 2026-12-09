"""Estimate the remaining price uncertainty from confirmed counts of rare items."""

from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np

from mumu_box_value import GRADES
from mumu_clue_sim import ALL


RARE_GRADES = ("S", "Z")


def grade_price_record(summary: dict) -> tuple | None:
    layout = summary.get("settlement_layout") or {}
    value = (summary.get("settlement") or {}).get("box_value")
    counts = Counter(piece.get("rarity") for piece in layout.get("items", ()))
    if (not counts or not counts.keys() <= set(GRADES) or type(value) is not int or value <= 0
            or type(layout.get("occupied_cells")) is not int or layout["occupied_cells"] != layout.get("assigned_cells")):
        return None
    return max(counts, key=GRADES.index), *(counts[grade] for grade in RARE_GRADES), value


class EliteGradePrior:
    def __init__(self, summaries):
        self.pools = defaultdict(list)
        for summary in summaries:
            if record := grade_price_record(summary):
                highest, *columns = record
                self.pools[highest].append(columns)
                self.pools[None].append(columns)

    def samples(self, numbers) -> tuple[float, ...]:
        readings = defaultdict(set)
        for scope, metric, value in numbers:
            if scope == ALL and metric == "最高品质" and value in GRADES:
                readings[scope].add(value)
            elif (scope and scope[0] == "品质" and scope[1] in RARE_GRADES and metric == "总件数"
                  and type(value) is int and 0 <= value <= 120):
                readings[scope].add(value)
        counts = tuple((index, next(iter(values))) for index, grade in enumerate(RARE_GRADES)
                       if len(values := readings["品质", grade]) == 1)
        if not counts:
            return ()
        highest = readings[ALL]
        return self.conditioned(next(iter(highest)) if len(highest) == 1 else None, counts)

    @lru_cache(maxsize=128)
    def conditioned(self, highest: str | None, counts: tuple[tuple[int, int], ...]) -> tuple[float, ...]:
        pool = self.pools.get(highest)
        if not pool or len(pool) < 30:
            return ()
        data = np.array(pool, dtype=np.float64)
        fields, target = zip(*counts, strict=True)
        features, price = data[:, fields], data[:, -1]
        wanted = np.asarray(target)
        if np.any(wanted < features.min(axis=0)) or np.any(wanted > features.max(axis=0)):
            return ()
        centered = features - features.mean(axis=0)
        # Resample while moving each older box to the confirmed item counts. Ridge limits
        # the influence of a count with few separate historical observations.
        matrix = centered.T @ centered + 8 * np.eye(len(fields))
        slope = np.maximum(0., np.linalg.solve(matrix, centered.T @ (price - price.mean())))
        adjusted = price + (wanted - features) @ slope
        quantiles = (np.arange(48) + .5) / 48
        return tuple(map(float, np.quantile(adjusted, quantiles)))


def blend_grade_price(values, conditional, mode, *, floor=0., upper=float("inf"), retention=1.):
    if len(values) < 2 or not conditional or mode is None:
        return values
    alternate = tuple(max(floor, value if value <= upper else upper + retention * (value-upper))
                      for value in conditional)
    if mode == "conditioned":
        return alternate
    reference = np.quantile(values, (np.arange(len(alternate))+.5)/len(alternate))
    return (*map(float, reference), *alternate)
