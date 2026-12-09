"""Validate numeric clue wording against independently settled boards."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import re

from mumu_box_value import PER_CELL_VALUE, item_average_price_candidates, numeric_scope, scoped_items
from mumu_clue_evidence import (catalog_group, check_catalog_group, check_exact_number, check_partial_category,
                               check_value, partial_category_bounds)
from mumu_clue_sim import ALL, CLUE_NUMBER, CLUE_PUNCTUATION, CLUE_UNIT, ClueRule, RecordedClues, effect


METRICS = ("总件数", "总占格数", "总价值", "平均单件占格数", "平均单件价值", PER_CELL_VALUE)
ANSWER = re.compile(rf"(为|是)\s*([+-]?{CLUE_NUMBER}|\?)\s*({CLUE_UNIT}){CLUE_PUNCTUATION}$")


def wording(clue: dict) -> str | None:
    if (clue.get("reveals") or clue.get("random_items") or clue.get("random_categories")
            or numeric_scope(clue) is None):
        return None
    text = clue.get("text") or ""
    if any(marker in text for marker in ("随机", "抽取", "任选", "任意")):
        return None
    match = ANSWER.search(text)
    return text[:match.start()]+match[1]+"?"+(match[3] or "") if match else None


def apply_learned_metric(clue: dict, learned: dict[str, str]) -> dict:
    if clue.get("metric") in METRICS or not learned:
        return clue
    if (metric := learned.get(wording(clue))) in METRICS:
        updated = {**clue, "metric":metric, "interpreted":True, "metric_source":"独立结算盘面"}
        if metric in ("平均单件价值", PER_CELL_VALUE) and type(clue.get("value")) in (int, float):
            if answer := ANSWER.search(clue["text"]):
                updated["value_text"] = answer[2]
        return updated
    return clue


def numeric_checks(events: list[dict], box: int, layout: dict, catalog: dict | None = None) -> list[dict]:
    reads = defaultdict(dict)
    printed = defaultdict(set)
    memory = RecordedClues() if catalog else None
    reached_final = False
    for event in events:
        phase = event.get("phase")
        reached_final |= phase == "最终拍卖"
        ordinary = (not reached_final and phase in ("线索购买", "公共线索", "线索拍卖")
                    and "tab" not in event and not event.get("model_clue"))
        award = event.get("auction_award") or {}
        awarded_clue = award.get("visible_result") if award.get("evidence") == "数值回执" else None
        if not ordinary and not awarded_clue:
            continue
        if memory is not None:
            memory.observe(event if ordinary else {"auction_award": award, "seconds": event.get("seconds")})
        when = event.get("seconds")
        if type(when) not in (float, int):
            continue
        frame = event.get("video_frame")
        identity = ("录像", frame) if type(frame) is int else ("画面时点", when)
        sources = [(awarded_clue, True)] if awarded_clue else []
        if ordinary:
            experiment = event.get("experiment") or {}
            sources.extend((card["clue"], False) for card in event.get("clues", ())
                           if card.get("button") in (None, "已获得", "已购买", "成交"))
            if experiment.get("evidence") == "数值回执" and (receipt := experiment.get("visible_result")):
                sources.append((receipt, True))
        for clue, confirmed in sources:
            parsed = effect(clue["text"])
            template, value = wording(parsed), parsed.get("value")
            if template is None or type(value) not in (int, float):
                continue
            key = template, value
            printed[key].add(ANSWER.search(parsed["text"])[2].replace(",", ""))
            sample = reads[key]
            sample.setdefault(identity, when)
            if confirmed:
                sample["回执"] = when

    table = defaultdict(list)
    for (template, value), samples in reads.items():
        times = samples.values()
        if "回执" in samples or len(times) >= 2 and max(times)-min(times) >= .12:
            table[template].append((value, min(times)))
    checks = []
    groups = {}
    partial = {}
    pools = {}
    average_groups = ({(group.scope, group.display):group.refined
                      for group in memory.item_average_groups(catalog, pools)} if memory is not None else {})
    complete = bool(layout and layout.get("items") and layout.get("assigned_cells") == layout.get("occupied_cells"))
    for template, observations in table.items():
        if len(observations) != 1:
            checks.append({"句式":template, "状态":"同局读数不一致"})
            continue
        value, at = observations[0]
        parsed = effect(template)
        scope = numeric_scope(parsed)
        current = ClueRule.read(parsed)
        current_metric = current.metric if current and current.metric in METRICS else None
        proofs = {metric: check_value(scope, metric, value, box, layout)
                  for metric in (METRICS if complete else (current_metric,) if current_metric else ())}
        group = None
        if (catalog and complete and scope and scope != ALL
                and current_metric in (None, "总价值", "平均单件价值", PER_CELL_VALUE)):
            if scope not in groups:
                groups[scope] = catalog_group(layout, scope, box, catalog)
            group = groups[scope]
            if group and group[0] is not None:
                prices, pieces = group
                lower, upper = prices.bounds
                if lower == upper:
                    exact = {"总价值": lower}
                    if pieces:
                        exact["平均单件价值"] = lower / len(pieces)
                        exact[PER_CELL_VALUE] = lower / sum(piece.width * piece.height for piece in pieces)
                    proofs.update({metric: check_exact_number(metric, value, amount) for metric, amount in exact.items()})
        candidates = {metric: result["独立结算值"] for metric, result in proofs.items()
                      if result["状态"] == "独立结算吻合"}
        exact_metrics = [metric for metric, result in proofs.items() if "独立结算值" in result]
        check = {"句式":template, "范围":scope, "读数":value, "时点":at, "现有解释":current_metric,
                 "状态":proofs.get(current_metric, {}).get("状态", "陌生线索"), "完整结算盘面":complete,
                 "吻合解释":candidates, "独立可核对指标":exact_metrics}
        if catalog and complete and scope != ALL and current_metric in ("总价值", "平均单件价值", PER_CELL_VALUE):
            if scope and scope[0] == "品类" and group is None:
                if scope not in partial:
                    partial[scope] = partial_category_bounds(layout, scope[1], box, catalog)
                check["图鉴核对"] = check_partial_category(partial[scope], current_metric, value)
            else:
                check["图鉴核对"] = check_catalog_group(group, current_metric, value)
        words = printed[template, value]
        if catalog and current_metric == "平均单件价值" and value > 0 and len(words) == 1:
            if scope not in pools:
                pools[scope] = scoped_items(catalog, scope)
            word = next(iter(words))
            options = item_average_price_candidates(word, pools[scope])
            check["终拍前均价反推"] = {
                "画面数字": word, "候选件数": sorted({count for count, _ in options}),
                "候选分组总价范围": [min(price for _, price in options), max(price for _, price in options)] if options else None,
            }
            group_key = scope, word
            if group_key in average_groups:
                refined = average_groups[group_key]
                check["终拍前均价反推"].update({
                    "结合已确认线索的候选件数": sorted({count for count, _ in refined}),
                    "结合已确认线索的分组总价范围": [min(price for _, price in refined), max(price for _, price in refined)]
                                                    if refined else None,
                })
        checks.append(check)
    return checks


class MetricLearner:
    def __init__(self, path: Path):
        self.path = path
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            entries = {}
        self.entries = entries if isinstance(entries, dict) else {}

    def rules(self, room: str) -> dict[str, str]:
        return {text: row["已核实指标"] for text, row in self.entries.get(room, {}).items() if row.get("已核实指标")}

    def record(self, room: str, match: str, checks: list[dict]) -> dict[str, str | None]:
        old = self.rules(room)
        entries = deepcopy(self.entries.get(room, {}))
        changed = False
        for check in checks:
            if check.get("现有解释") is not None or not check.get("完整结算盘面") or not check.get("范围"):
                continue
            tested = check.get("独立可核对指标")
            if tested is None and tuple(check["范围"]) == ALL:
                tested = METRICS
            if not tested:
                continue
            entry = entries.setdefault(check["句式"], {"结算样本":{}})
            samples = entry["结算样本"]
            if match in samples:
                continue
            samples[match] = {"读数":check["读数"], "吻合解释":list(check["吻合解释"]), "独立可核对指标":list(tested)}
            if len(samples) > 20:
                samples.pop(next(iter(samples)))
            remaining = set(METRICS)
            for sample in samples.values():
                remaining.difference_update(set(sample.get("独立可核对指标", METRICS)) - set(sample["吻合解释"]))
            entry["已核实指标"] = None
            if len(remaining) == 1:
                metric = next(iter(remaining))
                support = [sample["读数"] for sample in samples.values() if metric in sample["吻合解释"]]
                if len(support) >= 3 and len(set(support)) >= 2:
                    entry["已核实指标"] = metric
            changed = True
        if changed:
            revised = {**self.entries, room:entries}
            pending = self.path.with_suffix(".tmp")
            pending.write_text(json.dumps(revised, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
            pending.replace(self.path)
            self.entries = revised
        new = self.rules(room)
        return {key:new.get(key) for key in old.keys() | new.keys() if old.get(key) != new.get(key)}
