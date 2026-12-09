"""Estimate box values from recorded clues and the observed catalogue, on CPU."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
import json
from math import ceil, floor, gcd, isfinite, log1p
from pathlib import Path
import re
from statistics import fmean, median


ROOT = Path(__file__).resolve().parent
CATALOG_PATH = ROOT / "models" / "藏品数值.json"
MATCH_FOLDERS = (ROOT / "outputs" / "对局统计", ROOT / "outputs" / "大众场-50场-2026-12-03")
GRADES = ("C", "B", "A", "S", "Z")
Z_GRADE_OCR = re.compile(r"乙(?=级(?:的)?(?:藏品|物品))")
CLUE_PHASES = ("线索购买", "公共线索", "线索拍卖", "抢拍阶段")
PER_CELL_VALUE = "平均每格价值"
PER_CELL_PRICE_TEXT = re.compile(
    r"(?:每格|单格|单位格)(?:的)?(?:平均(?:价值|价格|单价)|均价)"
    r"|平均(?:每格|单格|单位格)(?:的)?(?:价值|价格|单价)|(?:每格|单格)价值的平均值"
)


def match_order(name: str) -> tuple[int, int, str]:
    match = re.fullmatch(r"第(\d+)局-第(\d+)次", name)
    return (int(match[1]), int(match[2]), name) if match else (0, 0, name)


def visible_shapes(data: dict) -> list[dict]:
    outlines = {(c["row"], c["column"]) for c in data.get("cells", []) if c.get("outline")}
    neighbors = defaultdict(set)
    for edge in data.get("outline_links", []):
        a, b = tuple(edge["from"]), tuple(edge["to"])
        neighbors[a].add(b)
        neighbors[b].add(a)
    shapes = []
    while outlines:
        seed = min(outlines)
        area = {seed}
        frontier = [seed]
        while frontier:
            added = neighbors[frontier.pop()] - area
            frontier.extend(added)
            area.update(added)
        outlines.difference_update(area)
        rows, cols = zip(*area)
        height, width = max(rows)-min(rows)+1, max(cols)-min(cols)+1
        if height * width == len(area):
            shapes.append({"top": min(rows), "left": min(cols), "height": height, "width": width})
    return shapes


@dataclass(frozen=True)
class CatalogItem:
    category: str
    rarity: str
    width: int
    height: int
    price: int


def read_catalog(path: Path) -> dict[tuple[int, int], list[CatalogItem]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    catalog = defaultdict(list)
    rows = [CatalogItem(**row) for row in raw["items"]]
    if len(rows) != raw["rows"] or sum(item.price for item in rows) != raw["price_sum"]:
        raise ValueError("藏品数据的行数或价格合计与导出记录不符")
    for item in rows:
        catalog[item.width, item.height].append(item)
    return dict(catalog)


def price_shapes(view: dict, catalog: dict[tuple[int, int], list[CatalogItem]]) -> list[dict]:
    priced = []
    cells = {(cell["row"], cell["column"]): cell for cell in view.get("cells", [])}
    for shape in visible_shapes(view):
        top, left, width, height = (shape[k] for k in ("top", "left", "width", "height"))
        inside = [cells.get((r, c), {}) for r in range(top, top+height) for c in range(left, left+width)]
        colors = {cell["rarity"] for cell in inside if cell.get("rarity") in GRADES}
        categories = {cell["category_icon"] for cell in inside if cell.get("category_icon")}
        color = next(iter(colors)) if len(colors) == 1 else None
        category = next(iter(categories)) if len(categories) == 1 else None
        prices = [item.price for item in catalog.get((width, height), ())
                  if (not color or item.rarity == color) and (not category or item.category == category)]
        if len(colors) > 1 or len(categories) > 1:
            prices = []
        priced.append({**shape, "rarity": color, "category": category, "candidates": len(prices),
                       "minimum": min(prices) if prices else None,
                       "median": int(median(prices)) if prices else None,
                       "maximum": max(prices) if prices else None})
    return priced


def clue_grade(clue: dict) -> str | None:
    grade = clue.get("filter_grade")
    if grade in GRADES:
        return grade
    if clue.get("unresolved_grade") == "乙" and Z_GRADE_OCR.search(clue.get("text", "")):
        return "Z"
    return None


SimpleScope = tuple[str, str | int]
Scope = SimpleScope | tuple[str, tuple[SimpleScope, ...]]
COMPOUND_SCOPE = "组合"


def numeric_scope(clue: dict) -> Scope | None:
    text = clue.get("text", "")
    grade = clue_grade(clue)
    category = clue.get("filter_type") or None
    cells = clue.get("filter_cells")
    if (clue.get("selector") or clue.get("unresolved_scope") or (clue.get("unresolved_grade") and grade is None)
            or len(clue.get("filter_types") or ()) > 1
            or (cells is not None and not (type(cells) is int and 1 <= cells <= 12))):
        return None
    filters = tuple((kind, value) for kind, value in (("品质", grade), ("品类", category), ("占格数", cells))
                    if value is not None)
    if len(filters) > 1:
        return COMPOUND_SCOPE, filters
    if filters:
        return filters[0]
    if re.search(r"(?:所有|全部|本场|全场|全箱|整箱|箱内|盲盒内)(?:的)?(?:藏品|物品)", text):
        return "全箱", "全部"
    return None


def table_numbers(rows: list[dict]):
    """Yield scoped statistics with the precision of the text shown in the table."""
    columns = {"总件数": "总件数", "总价值": "总价值", "平均单价": "平均单件价值", "总占格数": "总占格数"}
    for row in rows:
        scope = row.get("scope")
        if scope == "品质" and row.get("grade") in GRADES:
            group = "品质", row["grade"]
        elif scope == "品类" and row.get("category_icon"):
            group = "品类", row["category_icon"]
        elif scope == "占格数" and row.get("cells") in (1, 2, 4, 6, 9, 12):
            group = "占格数", row["cells"]
        elif scope == "全部":
            group = "全箱", "全部"
        else:
            continue
        for label, metric in columns.items():
            text = row.get(label)
            if not isinstance(text, str):
                continue
            found = re.fullmatch(r"(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d{1,2}))?([KM])?", text.upper())
            if not found:
                continue
            digits, decimal, unit = found.groups()
            multiplier = {"K": 1000, "M": 1_000_000}.get(unit, 1)
            value = int(digits.replace(",", ""))*multiplier
            if decimal:
                value += int(decimal)*multiplier / 10**len(decimal)
            if metric in ("总件数", "总占格数"):
                maximum = 120 // group[1] if metric == "总件数" and scope == "占格数" else 120
                if unit or decimal or value > maximum:
                    continue
                if metric == "总占格数" and scope == "占格数" and value % group[1]:
                    continue
            if value <= 100_000_000:
                quantum = multiplier / 10**len(decimal or "") if unit else 0.
                yield group, metric, value, quantum


def clue_metric(clue: dict) -> str | None:
    metric = clue.get("metric")
    if metric == "平均单件价值" and PER_CELL_PRICE_TEXT.search(clue.get("text") or ""):
        return PER_CELL_VALUE
    return metric


def cell_value_bounds(stats: dict) -> tuple[int, int] | None:
    cells, average = stats.get("总占格数"), stats.get(PER_CELL_VALUE)
    if (type(cells) is not int or not 0 < cells <= 120 or type(average) not in (float, int)
            or not isfinite(average) or average < 0):
        return None
    margin = .5 if type(average) is int else .005
    low = max(0, ceil(cells * (average - margin) - 1e-8))
    high = floor(cells * (average + margin) + 1e-8)
    return (low, high) if low <= high else None


def cell_average_price_candidates(displayed: str, price_unit: int, *,
                                  minimum_cells: int = 1, maximum_cells: int = 120) -> tuple[tuple[int, int], ...]:
    """Use a two-decimal unit price and a catalog price lattice to infer possible whole-box totals."""
    number = displayed.replace(",", "")
    if (type(price_unit) is not int or price_unit <= 1 or not 1 <= minimum_cells <= maximum_cells <= 120
            or not re.fullmatch(r"\d+\.\d{2}", number)):
        return ()
    average = Fraction(number)
    half = Fraction(1, 200)
    possible = []
    for cells in range(minimum_cells, maximum_cells+1):
        low = max(1, ceil((average-half)*cells/price_unit))
        high = floor((average+half)*cells/price_unit)
        possible.extend((cells, price*price_unit) for price in range(low, high+1))
    return tuple(possible)


def scoped_items(catalog: dict[tuple[int, int], list[CatalogItem]], scope: Scope) -> tuple[CatalogItem, ...]:
    filters = dict(scope[1]) if scope[0] == COMPOUND_SCOPE else {scope[0]: scope[1]}
    return tuple(item for (width, height), items in catalog.items() for item in items
                 if filters.get("占格数", width * height) == width * height
                 and filters.get("品质", item.rarity) == item.rarity
                 and filters.get("品类", item.category) == item.category)


def item_average_price_candidates(displayed: str, pool: tuple[CatalogItem, ...], *,
                                  maximum_cells: int = 120, maximum_count: int = 120) -> tuple[tuple[int, int], ...]:
    """Return counts and subtotals compatible with the displayed average and catalog denominations."""
    word = re.fullmatch(r"\d+(?:\.(\d{1,2}))?", displayed.replace(",", ""))
    if (not pool or word is None or type(maximum_cells) is not int or type(maximum_count) is not int
            or not (0 < maximum_cells <= 120 and 0 < maximum_count <= 120)):
        return ()
    average = Fraction(word[0])
    if average <= 0:
        return ()
    half = Fraction(1, 2 * 10**len(word[1] or ""))
    smallest = min(item.width * item.height for item in pool)
    prices = {item.price for item in pool}
    lowest, highest = min(prices), max(prices)
    stride = gcd(*(price - lowest for price in prices))
    compatible = []
    for count in range(1, min(maximum_count, maximum_cells // smallest) + 1):
        lower = max(count * lowest, ceil(count * (average - half)))
        upper = min(count * highest, floor(count * (average + half)))
        base = count * lowest
        if not stride:
            if lower <= base <= upper:
                compatible.append((count, base))
            continue
        first = base + (lower - base + stride - 1) // stride * stride
        compatible.extend((count, subtotal) for subtotal in range(first, upper + 1, stride))
    return tuple(compatible)


def group_value_floor(stats: dict) -> int | None:
    count, average, total = (stats.get(key) for key in ("总件数", "平均单件价值", "总价值"))
    if total is not None:
        return floor(total)
    estimates = []
    if count is not None and average is not None:
        estimates.append(max(0, floor(count * (average - .005))))
    if (bounds := cell_value_bounds(stats)) is not None:
        estimates.append(bounds[0])
    return max(estimates, default=None)


def clue_totals(events: list[dict]) -> dict:
    values = defaultdict(set)
    for event in events:
        for clue in [*(c["clue"] for c in event.get("clues", [])), *event.get("history", [])]:
            metric, value = clue_metric(clue), clue.get("value")
            if (metric not in ("总价值", "总件数", "平均单件价值", "总占格数", PER_CELL_VALUE)
                    or not isinstance(value, (int, float))
                    or not isfinite(value) or value < 0 or not (scope := numeric_scope(clue))):
                continue
            if metric in ("总件数", "总占格数") and not (isinstance(value, int) and value <= 120):
                continue
            values[scope, metric].add(value)
    resolved = defaultdict(dict)
    for (scope, metric), amounts in values.items():
        if len(amounts) == 1:
            resolved[scope][metric] = next(iter(amounts))
    sums = defaultdict(int)
    used = []
    full_value = None
    for (kind, scope), stats in sorted(resolved.items()):
        lower = group_value_floor(stats)
        if lower is None:
            continue
        if kind == "全箱" and stats.get("总价值") is not None:
            full_value = lower
        if kind == COMPOUND_SCOPE:
            sums[kind] = max(sums[kind], lower)
        else:
            sums[kind] += lower
        used.append({"kind": kind, "scope": scope, "lower": lower, "metrics": stats})
    return {"lower": max(sums.values(), default=0), "exact_full_value": full_value, "components": used,
            "conflicted_metrics": sum(len(amounts) > 1 for amounts in values.values())}


@dataclass(frozen=True)
class ValueSample:
    path: str
    value: int
    seen_at: float
    view: dict
    numeric: dict
    items: list[dict]

    @property
    def catalog_lower(self) -> int:
        return sum(item["minimum"] or 0 for item in self.items)

    def features(self) -> tuple[float, ...]:
        estimate = self.view.get("estimate") or (0, 0)
        rarity_cells = Counter(cell.get("rarity") for cell in self.view.get("cells", []))
        return (log1p(max(self.catalog_lower, self.numeric["lower"])) / 6,
                log1p(estimate[0]) / 8, log1p(estimate[1]) / 10,
                len(self.items) / 8,
                *(rarity_cells[level] / 15 for level in ("C", "B", "A", "S", "Z")))


def complete_settlement(result: dict) -> bool:
    value, cost, net = (result.get(key) for key in ("box_value", "winner_cost", "winner_net"))
    if result.get("outcome") == "无人问津":
        return type(value) is int and value > 0 and cost is None and net is None and type(result.get("my_delta")) is int
    return all(type(number) is int for number in (value, cost, net)) and value - cost == net


def read_value_samples(folders: tuple[Path, ...], catalog: dict) -> list[ValueSample]:
    samples = []
    for folder in folders:
        for path in sorted(folder.glob("*/summary.json"), key=lambda file: match_order(file.parent.name)):
            try:
                result = json.loads(path.read_text(encoding="utf-8")).get("settlement") or {}
                events = [json.loads(line) for line in path.with_name("events.jsonl").read_text(encoding="utf-8").splitlines()]
            except (FileNotFoundError, json.JSONDecodeError):
                continue
            value = result.get("box_value")
            if not complete_settlement(result) or value <= 0:
                continue
            first_final = next((e for e in events if e.get("phase") == "最终拍卖"), None)
            if not first_final:
                continue
            # Use the earliest bid screen with a visible board, before later outcome screens.
            view = next((e for e in events if e.get("phase") == "最终拍卖" and e.get("cells")
                         and e["seconds"]-first_final["seconds"] <= 2.5), first_final)
            seen_at = view["seconds"]
            clue_events = [e for e in events if e["seconds"] < first_final["seconds"] and
                           (e.get("phase") in CLUE_PHASES or e.get("history"))]
            samples.append(ValueSample(f"{folder.name}/{path.parent.name}", value, seen_at, view,
                                       clue_totals(clue_events), price_shapes(view, catalog)))
    return samples


def estimate_value(sample: ValueSample, past: list[ValueSample]) -> float:
    target = sample.features()
    ordered = sorted((sum((a-b)**2 for a, b in zip(target, old.features(), strict=True)), i, old)
                     for i, old in enumerate(past))[:6]
    # Keep the historical mean as a fallback when similar earlier boxes are sparse.
    weight, total = 2.0, 2.0 * fmean(s.value for s in past)
    for distance, _, old in ordered:
        confidence = 1 / (1 + 3 * distance)
        weight += confidence
        total += confidence * old.value
    return total / weight


def replay_estimates(samples: list[ValueSample], warmup: int = 7) -> dict:
    reports = []
    for i, s in enumerate(samples):
        band = s.view.get("estimate")
        known = max(s.catalog_lower, s.numeric["lower"])
        reports.append({"match": s.path, "snapshot_seconds": s.seen_at, "settled": s.value,
                        "catalog_minimum_seen": s.catalog_lower,
                        "numeric": s.numeric, "lower_exceeds_settlement": known > s.value,
                        "reference_range_read": band, "reference_range_contains_settlement":
                        band[0] <= s.value <= band[1] if band else None,
                        "shapes": s.items,
                        "prior_only": round(fmean(p.value for p in samples[:i])) if i >= warmup else None,
                        "with_clues": round(estimate_value(s, samples[:i])) if i >= warmup else None})
    tests = [r for r in reports if r["prior_only"] is not None]
    return {"box_samples": len(samples), "forward_tests": len(tests),
            "prior_mae": round(fmean(abs(r["prior_only"]-r["settled"]) for r in tests)) if tests else None,
            "clue_mae": round(fmean(abs(r["with_clues"]-r["settled"]) for r in tests)) if tests else None,
            "boxes_with_priced_shapes": sum(any(s["candidates"] for s in r["shapes"]) for r in reports),
            "floor_conflicts": sum(r["lower_exceeds_settlement"] for r in reports),
            "reference_range_checks": dict(Counter(str(r["reference_range_contains_settlement"]) for r in reports)),
            "matches": reports}


def main() -> int:
    parser = argparse.ArgumentParser(description="按录像时间顺序验证对局线索的估值效果")
    parser.add_argument("--catalog", type=Path, default=CATALOG_PATH)
    parser.add_argument("--data", type=Path, action="append")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    catalog = read_catalog(args.catalog)
    report = replay_estimates(read_value_samples(tuple(args.data or MATCH_FOLDERS), catalog))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "matches"}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
