"""Compare blind-box total distributions on chronological settlement holdouts."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from math import erf, inf, log, sqrt
from pathlib import Path
from random import Random
from statistics import fmean, median, stdev
from typing import Callable


BOX_BOUNDS = (200_000, 400_000)
CDF = Callable[[float], float]


def settled_totals(journal: Path, last: int) -> dict[int, int]:
    values = {}
    for line in journal.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row["event"] != "完成一局" or row["count"] > last:
            continue
        amount = (row.get("settlement") or {}).get("box_value")
        if type(amount) is int and amount > 0:
            values.setdefault(row["count"], amount)
    return values


def normal(values: list[int]) -> CDF:
    center, denominator = fmean(values), max(stdev(values), 1)*sqrt(2)
    return lambda value: .5*(1+erf((value-center)/denominator))


def within_box(value: float) -> float:
    low, high = BOX_BOUNDS
    return min(1., max(0., (value-low)/(high-low)))


def distributions(values: list[int]) -> dict[str, CDF]:
    gaussian = normal(values)
    low, high = BOX_BOUNDS
    bottom, top = gaussian(low), gaussian(high)
    # The slope integrates to one and shrinks toward a flat prior by 24 samples.
    slope = max(-.9, min(.9, 6*sum(within_box(v)-.5 for v in values)/(len(values)+24)))
    bins = Counter(min(4, int(within_box(value)*5)) for value in values)
    masses = [(bins[k]+8)/(len(values)+40) for k in range(5)]

    def tilted(value):
        point = within_box(value)
        return point+slope*point*(point-1)

    def box_bins(value):
        point = within_box(value)*5
        index = min(4, int(point))
        return sum(masses[:index])+masses[index]*(point-index)

    return {"无界高斯":gaussian, "20万至40万均匀":within_box,
            "有界高斯":lambda value: min(1., max(0., (gaussian(value)-bottom)/(top-bottom))),
            "有界线性倾斜":tilted, "平滑五分箱":box_bins}


def score(cdf: CDF, values: list[int]) -> tuple[dict, list[float]]:
    low, high = BOX_BOUNDS
    width = high-low
    # A fine midpoint grid includes the fitted normal's tails well beyond the observed support.
    start = min(0, min(values)-width)
    stop = max(650_000, max(values)+width)
    step = 100
    grid = [(q+step/2,cdf(q+step/2)) for q in range(start, stop, step)]
    errors = [sum((p-(value >= actual))**2 for value,p in grid)*step for actual in values]
    bin_width = (high-low)//10
    probabilities = []
    for actual in values:
        q = high-bin_width if actual == high else low+(actual-low)//bin_width*bin_width
        probabilities.append(max(0., cdf(q+bin_width)-cdf(q)))
    log_score = fmean(log(value) if value > 0 else -inf for value in probabilities)
    return {"平均分布误差":round(fmean(errors), 1),
            "2万档平均对数概率":round(log_score, 5) if log_score != -inf else None,
            "落在20万至40万外的预测概率":round(cdf(low)+1-cdf(high), 5)}, errors


def run_report(values: dict[int, int]) -> dict:
    training = [amount for number,amount in values.items() if number <= 97]
    pools = {"第98至119局":[amount for number,amount in values.items() if 98 <= number <= 119],
             "第120局起":[amount for number,amount in values.items() if number >= 120]}
    outcomes = {}
    for window, numbers in pools.items():
        if not numbers:
            continue
        model_scores = {name:score(cdf,numbers) for name,cdf in distributions(training).items()}
        reference = model_scores["20万至40万均匀"][1]
        for metrics, errors in model_scores.values():
            differences = [a-b for a,b in zip(errors,reference,strict=True)]
            rng = Random(12211)
            intervals = sorted(fmean(rng.choices(differences,k=len(differences))) for _ in range(2000))
            metrics.update({"相对均匀的误差变化":round(fmean(differences), 1),
                            "误差变化95%区间":[round(intervals[50],1),round(intervals[1949],1)]})
        outcomes[window] = {"局数":len(numbers),"均值":round(fmean(numbers)),
                            "预测结果":{name:value[0] for name,value in model_scores.items()}}
    all_values = list(values.values())
    low, high = BOX_BOUNDS
    return {"拟合截至":97,"拟合局数":len(training),"实际局数":len(values),"实际均值":round(fmean(all_values)),
            "中位数":median(all_values),"最小":min(all_values),"最大":max(all_values),
            "范围外对局":[number for number,value in values.items() if not low <= value <= high],"留出":outcomes}


def simulated_totals(values: list[int], bounds: tuple[int, int] | None = BOX_BOUNDS) -> dict:
    result = {"局数":len(values),"最小":min(values),"最大":max(values),"均值":round(fmean(values)),
              "不同总价数":len(set(values)),
              "标准差":round(stdev(values), 1) if len(values) > 1 else 0}
    if bounds is not None:
        low, high = bounds
        label = "20万至40万之外" if bounds == BOX_BOUNDS else "指定范围之外"
        result[label] = sum(not low <= value <= high for value in values)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--last", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    totals = settled_totals(args.journal, args.last)
    if sum(number <= 97 for number in totals) < 3:
        raise ValueError("需要至少三局可核对的较早结算")
    report = run_report(totals)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for group, row in report["留出"].items():
        print(group,row["局数"],{name:x["平均分布误差"] for name,x in row["预测结果"].items()},flush=True)


if __name__ == "__main__":
    main()
