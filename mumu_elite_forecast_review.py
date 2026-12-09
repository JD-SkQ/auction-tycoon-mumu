"""Compare box-value forecasts using clues visible at each recorded quote."""

from __future__ import annotations

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from dataclasses import replace
from datetime import datetime
import json
from math import isfinite
from pathlib import Path
from statistics import fmean, median

import numpy as np

from mumu_box_value import CATALOG_PATH, GRADES, read_catalog
from mumu_clue_sim import ALL
from mumu_elite_match_review import save
from mumu_elite_rollout import (EliteGuide, EliteRollout, elite_rounds, recorded_top_price, reference_cap_collapsed,
                                reply_delays_for_rounds, retain_reference_samples)
from mumu_generic_selfplay import paired_interval, recorded_room_context
from mumu_live_batch import read_journal
from mumu_live_policy import (LIVE_PROFIT_AGGRESSION, ROYAL_EVIDENCE_EXPONENTS, ROYAL_ZERO_RISK_TAIL, ProfitRoundPolicy,
                              forecast_quantiles, rescale_forecast, worst_decile)
from mumu_market_replay import ranked_amounts, recorded_final_controls
from mumu_value_calibration import distribution_scores


MODELS = ("现行", "历史整箱分布", "历史估值残差各半", "加入市场报价后的残差各半", "仅校正均值")
QUANTILES = np.linspace(.02, .98, 32)
RISK_LIMIT = LIVE_PROFIT_AGGRESSION.level/200
REFERENCE_MODELS = {"现行":"forecast", "始终保留上界以上估值":"unbounded_forecast",
                    "参考上界低于历史箱价P10时完整保留":"prior_guard_forecast",
                    "参考上界低于线索推断P10时完整保留":"clue_guard_forecast"}
ROYAL_COUNT_FORECAST = "按全箱件数对照历史盘面"
ROYAL_COUNT_GRADE_FORECAST = "按全箱件数和最高品质对照历史盘面"
ROYAL_AVERAGE_COUNT_FORECAST = "按相近分组均价推断件数"
ROYAL_DISCRETE_COUNT_FORECAST = "按图鉴可行件数和早期布局估值"
ROYAL_ERROR_FORECAST = "历局终拍估值误差各半"
ROYAL_ERROR_WARMUP = 12
ROYAL_REFERENCE_RETENTIONS = {"现行":0., "保留上界以上距离的四分之一":.25,
                              "保留上界以上距离的一半":.5, "完整保留上界以上估值":1.}
ROYAL_POINT_REFERENCE = "仅在参考估值为单值时保留上方一半"
ROYAL_COLLAPSED_REFERENCE = "仅在上界压平全部样本时保留上方一半"
ROYAL_COLLAPSED_WITH_RESERVE = "压平时保留上方一半并留一成原上界样本"
ROYAL_REFERENCE_CASES = (*ROYAL_REFERENCE_RETENTIONS, ROYAL_POINT_REFERENCE,
                         ROYAL_COLLAPSED_REFERENCE, ROYAL_COLLAPSED_WITH_RESERVE, ROYAL_ZERO_RISK_TAIL)
MATCHED_LAYOUT_FORECAST = "匹配已见轮廓与品质"
MATCHED_GRADE_TOTALS_FORECAST = "匹配轮廓与各品质件数和占格"
MATCHED_SELECTOR_CELLS_FORECAST = "历史盘面额外匹配选择器占格"


def verified_quote_samples(event: dict, price: int, step: int, entry: int) -> tuple | None:
    panel, note = event.get("my_bid_panel") or {}, event.get("model_bid") or {}
    wallet, spent = event.get("wallet"), event.get("this_round_spent")
    amount, attempts = panel.get("amount"), panel.get("attempts_left")
    ranks = ranked_amounts(event.get("leaderboard", ()))
    samples = note.get("box_price_samples")
    if (type(wallet) is not int or price > wallet or type(spent) is not int or spent < 0
            or type(amount) is not int or amount > price or type(attempts) is not int or attempts < 1
            or ranks is None or ranks["1P"] >= price or max(ranks.values()) != panel.get("highest")
            or event.get("bid_increments", {}).get("small") != step
            or note.get("target") != price or not isinstance(samples, (tuple, list)) or len(samples) < 2
            or any(type(value) not in (int, float) or not isfinite(value) for value in samples)
            or min(samples) == max(samples)):
        return None
    cost = price + spent + entry
    if note.get("if_won_total_cost") != cost or round(fmean(value < cost for value in samples), 4) != note.get("if_won_loss_probability"):
        return None
    return tuple(samples)


def first_forecast(events, guide: EliteGuide, opening: int, step: int, entry: int, *, require_legal=False,
                   use_logged_samples=False):
    for event in events:
        if event.get("model_clue"):
            if event.get("auction_award"):
                guide.observe(event)
            continue
        guide.observe(event)
        if event.get("phase") != "最终拍卖" or not (panel := event.get("my_bid_panel")):
            continue
        ranks = {item["seat"]: item.get("amount") for item in event.get("leaderboard", ())}
        timer, spent = event.get("timer"), event.get("this_round_spent")
        if (type(timer) is not int or not 3 <= timer <= 10 or type(spent) is not int or spent < 0
                or set(ranks) != {"1P", "2P", "3P", "4P"} or ranks["1P"] != 0
                or any(type(price) is not int or price < 0 for price in ranks.values())
                or max(ranks.values()) != panel.get("highest")):
            continue
        opponents = tuple(sorted((amount for seat, amount in ranks.items() if seat != "1P"), reverse=True))
        minimum = opponents[0]+step if opponents[0] else opening
        wallet, attempts = event.get("wallet"), panel.get("attempts_left")
        legal = type(wallet) is int and minimum <= wallet and type(attempts) is int and attempts > 0
        if require_legal and not legal:
            continue
        cost = minimum+spent+entry
        if use_logged_samples:
            if (samples := verified_quote_samples(event, minimum, step, entry)) is None:
                continue
            guide.confirmed_z_floor = guide.clues.confirmed_z_price_floor(guide.prior)
        else:
            samples = guide.box_values(event)
        return {"event":event, "forecast":samples, "quote_cost":cost,
                "quote_legal":legal, "opponents":opponents, "minimum":minimum}
    return None


def settled_inventory(summary: dict) -> tuple[int, str | None, int] | None:
    layout = summary.get("settlement_layout") or {}
    pieces = layout.get("items") or ()
    occupied, assigned = layout.get("occupied_cells"), layout.get("assigned_cells")
    value = (summary.get("settlement") or {}).get("box_value")
    if not pieces or type(occupied) is not int or occupied != assigned or type(value) is not int or value <= 0:
        return None
    grades = {piece.get("rarity") for piece in pieces}
    highest = max(grades, key=GRADES.index) if grades <= set(GRADES) else None
    return len(pieces), highest, value


def settled_layout_profile(summary: dict):
    if not (inventory := settled_inventory(summary)) or inventory[1] is None:
        return None
    pieces = summary["settlement_layout"]["items"]
    graded = Counter(((piece["width"], piece["height"]), piece["rarity"]) for piece in pieces)
    shapes = Counter((piece["width"], piece["height"]) for piece in pieces)
    size_by_grade = Counter(piece["rarity"] for piece in pieces)
    cells_by_grade = Counter()
    for piece in pieces:
        cells_by_grade[piece["rarity"]] += piece["width"] * piece["height"]
    return (*inventory, shapes, graded, size_by_grade, cells_by_grade)


def matches_selector_cells(profile, selectors) -> bool:
    _, highest, _, shapes, graded, *_ = profile
    best_grade_areas = {width*height for (width,height), grade in graded if grade == highest}
    max_area = max((width*height for width,height in shapes), default=0)
    return all((selector == "最高品质" and cells in best_grade_areas)
               or (selector == "占格最多" and cells == max_area) for selector, cells in selectors)


def layout_matched_prices(observed, count, highest, history, *, grade_totals=(), selector_cells=()):
    if len(history) < 12 or (len(observed) < 3 and count is None and highest is None and not (grade_totals or selector_cells)):
        return (), 0
    shapes = Counter(item.shape for item in observed)
    graded = Counter((item.shape,item.rarity) for item in observed if item.rarity is not None)
    same_grade = [row for row in history if row[1] == highest]
    pool = same_grade if len(same_grade) >= 5 else history
    if selector_cells:
        consistent = [row for row in pool if matches_selector_cells(row, selector_cells)]
        if len(consistent) < 5:
            return (), len(consistent)
        pool = consistent

    def distance(profile):
        size, _, _, shapes_at_settlement, grades_at_settlement, size_by_grade, cells_by_grade = profile
        missing_shapes = sum((shapes-shapes_at_settlement).values())
        missing_grades = sum((graded-grades_at_settlement).values())
        size_gap = abs(size-count) if type(count) is int and count > 0 else 0
        total_gap = sum(abs((size_by_grade if metric == "总件数" else cells_by_grade)[grade]-value)
                        / (2 if metric == "总件数" else 6) for grade, metric, value in grade_totals)
        return 2*missing_shapes+missing_grades+size_gap/2+total_gap

    nearby = sorted(reversed(pool), key=distance)[:24]
    prices = tuple(value*count/size if type(count) is int and count > 0 else value for size, _, value, *_ in nearby)
    return prices, len(nearby)


def blend_layout_prices(baseline, matched_prices):
    return tuple(map(float, np.quantile(baseline, QUANTILES))) + tuple(map(float, np.quantile(matched_prices, QUANTILES)))


def matched_layout_forecast(guide, event, baseline, history, *, grade_totals=(), selector_cells=()):
    if len(baseline) == 1:
        return None, 0
    clues = guide.clues
    stats = {metric:value for scope,metric,value in clues.confirmed_numbers() if scope == ALL}
    observed = clues.board_memory.items(guide.visible.latest_board, guide.catalog)
    prices, matched = layout_matched_prices(observed, stats.get("总件数"), stats.get("最高品质"), history,
                                           grade_totals=grade_totals, selector_cells=selector_cells)
    if not prices:
        return None, matched
    lower, upper = event.get("estimate") or (0, float("inf"))
    floor = max(lower, clues.selector_price_floor(guide.prior), guide.confirmed_z_floor or 0)
    upper = upper if upper >= floor else float("inf")
    bounded = [max(floor, price if price <= upper else upper+guide.reference_upper_retention*(price-upper)) for price in prices]
    return blend_layout_prices(baseline, bounded), matched


def royal_count_forecasts(guide, row, baseline, historical):
    if len(baseline) == 1:
        return {}
    stats = {metric:value for scope,metric,value in guide.clues.confirmed_numbers() if scope == ALL}
    total = stats.get("总件数")
    if type(total) is not int or not 1 <= total <= 120 or len(historical) < 8:
        return {}
    low, high = row.get("estimate") or (0, float("inf"))
    low = max(low, guide.clues.selector_price_floor(guide.prior), guide.confirmed_z_floor or 0)
    high = high if high >= low else float("inf")

    def mixed(boxes):
        near = sorted(boxes, key=lambda box:abs(box[0]-total))[:12]
        comparable = [max(low, min(high, value*total/count)) for count, _, value in near]
        return baseline + tuple(map(float, np.quantile(comparable, (np.arange(len(baseline))+.5)/len(baseline))))

    options = {ROYAL_COUNT_FORECAST:mixed(historical)}
    grade = stats.get("最高品质")
    same_grade = [box for box in historical if grade is not None and box[1] == grade]
    if len(same_grade) >= 4:
        options[ROYAL_COUNT_GRADE_FORECAST] = mixed(same_grade)
    return options


def royal_error_forecast(values, earlier, floor):
    """Mix the current estimate with one normalized forecast error per earlier board."""
    interval = forecast_quantiles(values)
    spread = interval["p90"] - interval["p10"]
    if spread <= 0 or len(earlier) < ROYAL_ERROR_WARMUP:
        return None
    errors = np.quantile(earlier, QUANTILES)
    recalibrated = np.maximum(floor, interval["p50"] + spread * errors)
    return (*map(float, np.quantile(values, QUANTILES)), *map(float, recalibrated))


def royal_area_count_hints(guide, history):
    """Estimate unknown area-group counts using only earlier settled shapes."""
    guesses = {}
    if len(history) < 12:
        return guesses, 0
    for group in guide.clues.item_average_groups(guide.catalog):
        if group.scope[0] != "占格数" or not group.refined:
            continue
        cell_count = group.scope[1]
        counts = sorted({count for count, _ in group.refined})
        earlier_counts = Counter(sum(quantity for (width, height), quantity in shapes.items() if width*height == cell_count)
                                 for _, _, _, shapes, *_ in history)
        # Give nearby historical counts some influence when the printed average excludes them.
        weights = tuple(sum(frequency * .5**abs(observed-count) for observed, frequency in earlier_counts.items())
                        for count in counts)
        guesses[group.scope] = {"件数":sum(count*weight for count, weight in zip(counts, weights, strict=True))/sum(weights),
                               "可行件数":counts, "此前件数":dict(sorted(earlier_counts.items())),
                               "分组最低价":min(value for _, value in group.refined)}
    # Different occupied-cell counts make disjoint groups, so their lower bounds add.
    return guesses, sum(row["分组最低价"] for row in guesses.values())


def royal_reference_supports(guide, event, baseline):
    lower, upper = event.get("estimate") or (0, None)
    point = lower == upper and lower > 0
    collapsed = reference_cap_collapsed(event, baseline)
    options = {label:guide.box_values(event, reference_upper_retention=fraction) if fraction else baseline
               for label,fraction in ROYAL_REFERENCE_RETENTIONS.items()}
    half = options["保留上界以上距离的一半"]
    options[ROYAL_POINT_REFERENCE] = half if point else baseline
    options[ROYAL_COLLAPSED_REFERENCE] = half if collapsed else baseline
    options[ROYAL_COLLAPSED_WITH_RESERVE] = retain_reference_samples(half, baseline) if collapsed else baseline
    return options


def royal_quote_replay(events, guide, rules, cap, truth, widths, historical=(), layout_history=(), *,
                       earlier_errors=None, reference_tail_guard=None):
    opening, step, entry = (rules[key] for key in ("final_opening", "bid_step", "entry_fee"))
    rows = {}
    board_error = None
    area_hints = None
    for event in recorded_final_controls(events):
        if event.get("model_clue"):
            if event.get("auction_award"):
                guide.observe(event)
            continue
        guide.observe(event)
        if event.get("phase") != "最终拍卖":
            area_hints = None
        if event.get("phase") != "最终拍卖" or not (panel := event.get("my_bid_panel")):
            continue
        ranks = {item["seat"]:item.get("amount") for item in event.get("leaderboard", ())}
        timer, spent, wallet = (event.get(key) for key in ("timer", "this_round_spent", "wallet"))
        attempts, amount, highest = (panel.get(key) for key in ("attempts_left", "amount", "highest"))
        if (earlier_errors is not None and board_error is None and type(timer) is int and timer >= 3
                and event.get("estimate") and ranked_amounts(event.get("leaderboard", ())) is not None):
            prices = forecast_quantiles(guide.box_values(event))
            spread = prices["p90"] - prices["p10"]
            if spread > 0:
                board_error = (truth - prices["p50"]) / spread
        if (set(ranks) != {"1P", "2P", "3P", "4P"} or any(type(price) is not int or price < 0 for price in ranks.values())
                or highest != max(ranks.values()) or highest > 0 and ranks["1P"] == highest
                or any(type(value) is not int for value in (timer, spent, wallet, attempts, amount))
                or not 2 <= timer <= 10 or attempts < 1 or event.get("bid_increments", {}).get("small") != step):
            continue
        target = highest+step if highest else opening
        if target > min(wallet, cap) or amount > target:
            continue
        note = event.get("model_bid") or {}
        recorded = note.get("target") == target and note.get("if_won_total_cost") == target+spent+entry
        key = ranks["1P"], target, attempts
        if key in rows and not recorded:
            continue
        cost = target+spent+entry
        supports = {}
        for label, width in widths.items():
            guide.forecast_width = width
            values = guide.box_values(event)
            supports[label] = values
            if label == "现行" and historical:
                supports.update(royal_count_forecasts(guide, event, values, historical))
                if (similar := matched_layout_forecast(guide, event, values, layout_history)[0]) is not None:
                    supports[MATCHED_LAYOUT_FORECAST] = similar
        guide.forecast_width = widths["现行"]
        if earlier_errors is not None:
            lower, _ = event.get("estimate") or (0, float("inf"))
            floor = max(lower, guide.clues.selector_price_floor(guide.prior), guide.confirmed_z_floor or 0)
            if (calibrated := royal_error_forecast(supports["现行"], earlier_errors, floor)) is not None:
                supports[ROYAL_ERROR_FORECAST] = calibrated
        for label, exponent in ROYAL_EVIDENCE_EXPONENTS.items():
            supports[label] = guide.box_values(event, evidence_exponent=exponent)
        supports[ROYAL_AVERAGE_COUNT_FORECAST] = guide.box_values(
            event, conditional_average_counts=True)
        if layout_history and len(supports["现行"]) > 1 and guide.clues.whole_cell_value_bounds() is None:
            if area_hints is None:
                area_hints = royal_area_count_hints(guide, layout_history)
            hints, group_floor = area_hints
            if hints:
                fitted = guide.box_values(event, average_count_hints={scope:row["件数"] for scope,row in hints.items()})
                supports[ROYAL_DISCRETE_COUNT_FORECAST] = tuple(max(group_floor, value) for value in fitted)
        forecasts = {label:{"估值":forecast_quantiles(values), "中标亏损概率":fmean(value < cost for value in values),
                            "估值均值":round(fmean(values)), "中标最差一成平均净额":round(worst_decile(values)-cost)}
                     for label, values in supports.items()}
        if reference_tail_guard is not None:
            width, tail_steps = reference_tail_guard
            references = {}
            base_values = supports["现行"]
            reference_values = royal_reference_supports(guide, event, base_values)
            reference_values[ROYAL_ZERO_RISK_TAIL] = (supports["保留历史箱价离散度"]
                if len(base_values) > 1 and cost <= min(base_values) else base_values)
            for label, values in reference_values.items():
                wide = guide.wider_risk_values(event, values, width)
                risk = fmean(value < cost for value in values)
                wide_risk = fmean(value < cost for value in wide)
                loss = cost-worst_decile(wide)
                references[label] = {"估值":forecast_quantiles(values), "中标亏损概率":risk,
                                     "宽区间中标亏损概率":wide_risk, "宽区间最差一成平均净额":round(-loss),
                                     "按现行风险保护可报价":max(risk,wide_risk) <= RISK_LIMIT and loss <= tail_steps*step}
            references[ROYAL_ZERO_RISK_TAIL]["按现行风险保护可报价"] &= references["现行"]["按现行风险保护可报价"]
        if area_hints and area_hints[0]:
            reference_floor = max((event.get("estimate") or (0,))[0], guide.confirmed_z_floor or 0,
                                  guide.clues.selector_price_floor(guide.prior))
            floors = {"现行":reference_floor, ROYAL_DISCRETE_COUNT_FORECAST:max(reference_floor, area_hints[1])}
            for label, floor in floors.items():
                if label not in supports:
                    continue
                wide = rescale_forecast(supports[label], 1.5, floor)
                forecasts[label].update({"宽区间中标亏损概率":fmean(value < cost for value in wide),
                                         "宽区间中标最差一成平均净额":round(worst_decile(wide)-cost)})
        checked = None
        if recorded:
            risk = note["if_won_loss_probability"]
            live = note["box_price_distribution"]
            tail_net = note.get("if_won_worst_decile_mean_net")
            checked = {"状态":note["status"], "估值均值":note["estimated_value"], "估值":live, "中标亏损概率":risk,
                       "估值及风险完全复现":live == forecasts["现行"]["估值"] and round(forecasts["现行"]["中标亏损概率"], 4) == risk,
                       "中标最差一成平均净额":tail_net,
                       "一档尾部保护新增拦截":risk <= RISK_LIMIT and (tail_net if tail_net is not None else live["p10"]-cost) < -step}
            if samples := note.get("box_price_samples"):
                checked["原始样本复算一致"] = (forecast_quantiles(samples) == live and
                    round(fmean(value < cost for value in samples), 4) == risk and round(worst_decile(samples)-cost) == tail_net)
        rows[key] = {"秒":event["seconds"], "倒计时":timer, "我方已有出价":ranks["1P"], "报价":target, "费用合计":cost,
                     "结算总价":truth, "若中标净额":truth-cost, "估值方案":forecasts, "实盘决策":checked}
        if reference_tail_guard is not None:
            rows[key].update(参考估值=event.get("estimate"), 参考估值方案=references, 截图=event.get("image"))
        if area_hints and area_hints[0]:
            rows[key]["均价件数证据"] = {f"{scope[1]}格":hint for scope,hint in area_hints[0].items()}
            rows[key]["不重叠分组总价下界"] = area_hints[1]
    return list(rows.values()), board_error


def royal_cap_shadow(events: list[dict], guide: EliteGuide, rules: dict, cap: int, extra_steps: int,
                     *, tail_guard: tuple[float, float] | None) -> list[dict]:
    step, opening = rules["bid_step"], rules["final_opening"]
    limit = cap+extra_steps*step
    policy = ProfitRoundPolicy(guide, opening=opening, step=step, jump=rules["large_raise"],
                               attempts=rules["bid_attempts"], dynamic_controls=True,
                               entry_fee=rules["entry_fee"], guard_first_bid=True, max_price=limit,
                               tail_guard=tail_guard)
    quotes = {}
    highest_seen = None
    for row in recorded_final_controls(events):
        if row.get("model_clue"):
            continue
        panel = row.get("my_bid_panel") or {}
        now = row.get("seconds")
        ranks = ranked_amounts(row.get("leaderboard", [])) if row.get("phase") == "最终拍卖" else None
        if ranks is None or panel.get("highest") != (highest := max(ranks.values())) or type(now) not in (int, float):
            guide.observe(row)
            continue
        if highest != highest_seen:
            highest_seen = highest
            policy.highest_seen, policy.highest_since = highest, now
        live = row.get("model_bid") or {}
        if live.get("status") in ("出价回执已确认", "最低出价实际金额变化"):
            if type(number := live.get("bid_number")) is int:
                policy.bid_number = number
        target = highest+step if highest else opening
        if live.get("status") == "达到场次阶段报价上限" and live.get("cap") == cap and live.get("target") == target <= limit:
            quotes.setdefault(target, {"报价":target, "实盘拦截帧":row.get("image"), "实盘倒计时":row.get("timer")})
        quote = quotes.get(target)
        if quote is None or quote.get("影子建议按钮"):
            guide.observe(row)
            continue
        # Each observed price gets an independent possible start. Only real receipts affect later prices.
        policy.plan = None
        button, note = policy.decision(row, now)
        if note is not None:
            quote.update({"影子状态":note["status"], "影子画面":row.get("image"), "影子倒计时":row.get("timer"),
                          "影子全成本":note.get("if_won_total_cost"), "影子估值":note.get("box_price_distribution"),
                          "影子中标亏损概率":note.get("if_won_loss_probability"),
                          "影子中标扩大估值亏损概率":note.get("wider_win_loss_probability"),
                          "影子中标扩大估值最差一成平均收益":note.get("wider_worst_decile_mean_net"),
                          "影子出价收益":note.get("expected_bid_increment"), "影子等待收益":note.get("expected_wait_increment")})
        if button:
            quote.update({"影子建议按钮":button, "影子画面":row.get("image"), "影子倒计时":row.get("timer")})
    return list(quotes.values())


def royal_quote_report(active: Path, *, extra_cap_steps: int = 0, count_prior: bool = False,
                       error_calibration: bool = False, reference_upper: bool = False,
                       release_snapshot: Path | None = None) -> dict:
    import torch

    from mumu_elite_rollout import final_box_and_rivals, read_model_release
    from mumu_royal_rollout import RoyalRollout, royal_validation, trained_cap

    plan = RoyalRollout(active/"富豪场模型发布配置.json", active)
    matches = plan.rounds()
    release = read_model_release(release_snapshot or Path(plan.data["release"]))
    approval = royal_validation(release, {match.key for match in matches})
    if not approval:
        raise ValueError("需要已验收的富豪场模型及其录像")
    trained = set(release["completed_real_rounds_at_training"])
    prices = Path(plan.data["room_prices"])
    rules = json.loads(prices.read_text(encoding="utf-8"))
    checkpoint = torch.load(release["model"], map_location="cpu", weights_only=True)
    make, training, _, encoder, info = recorded_room_context(list(plan.folders), prices, Path(plan.data["layout_audit"]),
        coin_scale=checkpoint["coin_scale"], training_ids=trained, validation_ids=set(approval["held_out"]),
        empirical_mean=True, read_card_stars=True, record_average_counts=True)
    prior = make(training[0], 0, recorded=True).prior
    catalog = read_catalog(CATALOG_PATH)
    widths = {"现行":plan.forecast_width, "区间扩大到1.25倍":1.25*plan.forecast_width,
              "区间扩大到1.5倍":1.5*plan.forecast_width}
    tail_guard = "中标最差一成平均亏损不超过一档"
    if reference_upper and plan.tail_guard is None:
        raise ValueError("参考估值对照需要富豪场已配置的终拍尾损保护")
    begin = max(index for index, match in enumerate(matches) if match.key in trained)+1
    by_round = []
    shadow = []
    past_errors = {}
    inventories = [settled_inventory(match.summary) for match in matches] if count_prior else []
    layouts = [settled_layout_profile(match.summary) for match in matches] if count_prior else []
    delays = ([reply_delays_for_rounds(plan.folders, (match,), rules["final_opening"], rules["bid_step"])
               for match in matches] if extra_cap_steps else [])
    journal = read_journal(active/"batch.jsonl") if extra_cap_steps or reference_upper else ()
    starts = {row["folder"]:row.get("royal_rollout") or {} for row in journal if row.get("event") == "开始一局"}
    completed = {row["folder"]:row for row in journal if row.get("event") == "完成一局"}
    for index, match in enumerate(matches[begin:], begin):
        past = matches[:index]
        cap = trained_cap(past, rules)
        if cap is None or match.summary.get("recording_continuation"):
            continue
        cap = min(cap, approval["cap"])
        totals, rivals = final_box_and_rivals(item.summary for item in past)
        guide = EliteGuide(encoder, None, prior, catalog, info["盲盒估值先验"], 0, totals=totals,
                           role=match.summary.get("lobby_role") or "通用角色", opening=rules["final_opening"],
                           step=rules["bid_step"], jump=rules["large_raise"],
                           forecast_width=plan.forecast_width)
        _, name = match.key.split("/", 1)
        settlement = match.summary["settlement"]
        truth = settlement["box_value"]
        events = read_journal(active/name/"events.jsonl")
        historical = tuple(box for box in inventories[:index] if box is not None)
        layout_history = tuple(item for item in layouts[:index] if item is not None)
        quotes, error = royal_quote_replay(events, guide, rules, cap, truth, widths, historical, layout_history,
                                           earlier_errors=tuple(past_errors.values()) if error_calibration else None,
                                           reference_tail_guard=plan.tail_guard if reference_upper else None)
        if quotes:
            by_round.append({"盘面":match.key, "报价上限":cap, "报价":quotes})
            if error_calibration or reference_upper:
                rival_price = recorded_top_price(match.summary, step=rules["bid_step"], opening=rules["final_opening"])
                by_round[-1].update(误差样本数=len(past_errors), 实录终拍最高价=rival_price,
                                    本人实录中标=settlement.get("own_won"), 实录钱包净额=settlement["my_delta"])
            if reference_upper:
                by_round[-1].update(实盘局次=(completed.get(name, {}).get("goal_net") or {}).get("confirmed_rounds"),
                                    实盘模型=starts.get(name, {}).get("trained_model"),
                                    实盘已确认报价=sorted({bid["target"] for bid in match.summary.get("model_bids", ())
                                        if bid.get("status") == "出价回执已确认" and type(bid.get("target")) is int}))
        if error is not None:
            past_errors[match.key] = error
        live = starts.get(name, {})
        if (extra_cap_steps and live.get("trained_model") == release["model_sha256"] and type(live.get("cap")) is int
                and settlement.get("own_won") is False and any(
                    (event.get("model_bid") or {}).get("status") == "达到场次阶段报价上限" for event in events)):
            rival = recorded_top_price(match.summary, step=rules["bid_step"], opening=rules["final_opening"])
            shadow_guide = EliteGuide(encoder, None, prior, catalog, info["盲盒估值先验"], 0, totals=totals,
                                      role=match.summary.get("lobby_role") or "通用角色", opening=rules["final_opening"],
                                      step=rules["bid_step"],
                                      jump=rules["large_raise"], forecast_width=plan.forecast_width, rival_prices=rivals,
                                      reply_delays=tuple(delay for earlier in delays[:index] for delay in earlier))
            extra_quotes = royal_cap_shadow(events, shadow_guide, rules, live["cap"], extra_cap_steps,
                                            tail_guard=plan.tail_guard)
            for quote in extra_quotes:
                if type(cost := quote.get("影子全成本")) is int:
                    quote["若中标净额"] = truth-cost
                    quote["若中标相对实盘净额"] = truth-cost-settlement["my_delta"]
                quote["可超过实录末价"] = quote["报价"] > rival if rival else None
            if extra_quotes:
                shadow.append({"盘面":match.key, "结算总价":truth, "实盘净收益":settlement["my_delta"],
                               "实盘对手末价":rival or None, "实盘上限":live["cap"], "报价":extra_quotes})

    scores = {}
    for label in (*widths, *ROYAL_EVIDENCE_EXPONENTS, ROYAL_AVERAGE_COUNT_FORECAST, ROYAL_DISCRETE_COUNT_FORECAST, tail_guard):
        compared, errors, admitted, blocked = [], [], [], []
        for group in by_round:
            errors_in_round = []
            for row in group["报价"]:
                current = row["估值方案"]["现行"]
                estimate = row["估值方案"].get(label, current)
                risk = estimate["中标亏损概率"]
                net = row["若中标净额"]
                allowed = risk <= RISK_LIMIT and (label != tail_guard or estimate["中标最差一成平均净额"] >= -rules["bid_step"])
                errors_in_round.append((risk-(net < 0))**2)
                if allowed:
                    admitted.append(net)
                if allowed != (current["中标亏损概率"] <= RISK_LIMIT):
                    change = {"盘面":group["盘面"], "报价":row["报价"], "若中标净额":net,
                              "引用实盘决策":bool(row["实盘决策"])}
                    (compared if allowed else blocked).append(change)
            errors.append(fmean(errors_in_round))
        scores[label] = {"盘面等权Brier":round(fmean(errors), 5) if errors else None,
                         "放行数":len(admitted), "放行亏损数":sum(net < 0 for net in admitted),
                         "新增放行":compared, "新增拦截":blocked}
    live_rows = [row["实盘决策"] for group in by_round for row in group["报价"] if row["实盘决策"]]
    result = {"场次":"富豪场", "已核实对局":len(matches), "模型SHA256":release["model_sha256"], "藏品先验训练录像":sorted(trained),
            "口径":"在真实报价轨迹上重建可提交的最低报价，逐盘只使用此前盒值。重建估值和实盘日志分别核对。若中标净额用于度量风险，后续竞价未反事实重放。",
            "独立盘面":len(by_round), "实盘决策核对":{"有原始决策":len(live_rows),
                "估值及风险完全复现":sum(row["估值及风险完全复现"] for row in live_rows),
                "一档尾部保护会新增拦截":sum(row["一档尾部保护新增拦截"] for row in live_rows)},
            "结果":scores, "逐局":by_round,
            "均价条件件数口径": "对照模型只调整件数未知的均价组。用较早盘面中的图鉴相容样本推断件数，按均价的对数距离加权，样本少时回归历史平均件数。",
            "线索收窄对照": {"现行": .5, **ROYAL_EVIDENCE_EXPONENTS,
                             "口径": "保留估值中心、报价前参考界限和已核实总价。只改变历史箱价偏差随线索累积缩小的程度。"}}
    if error_calibration:
        result["终拍历史误差校准"] = royal_calibration_scores(by_round, past_errors)
    if reference_upper:
        result["参考估值上限对照"] = royal_reference_scores(by_round)
    if extra_cap_steps:
        first_actions = [quote for group in shadow
                         if (quote := next((q for q in group["报价"] if q.get("影子建议按钮")), None))]
        result["报价上限影子对照"] = {"放宽档数":extra_cap_steps,
            "回放终拍尾损保护":plan.data.get("terminal_tail_guard"), "有实盘上限拦截的盘面":len(shadow),
            "出现可开始报价的盘面":len(first_actions),
            "第一条建议即可超过实录末价且若中标净额增加的盘面":sum(q["可超过实录末价"] is True and
                q.get("若中标相对实盘净额", 0) > 0 for q in first_actions),
            "口径":"在实盘因阶段上限拦截的报价上测试更高上限，沿用当前富豪场尾损保护，只用各局此前结算作为估值与对手先验。每个价位独立检查能否开始操作，盘面汇总取最早的一次建议。确认回执和对手新反应需要另行模拟。",
            "逐盘":shadow}
    if count_prior:
        count_scores = {}
        for label in (ROYAL_COUNT_FORECAST, ROYAL_COUNT_GRADE_FORECAST, MATCHED_LAYOUT_FORECAST):
            pairs = []
            for group in by_round:
                readings = [row for row in group["报价"] if label in row["估值方案"]]
                if readings:
                    row = next((r for r in readings if r["实盘决策"] is not None), readings[0])
                    options = row["估值方案"]
                    pairs.append({"盘面":group["盘面"], "报价":row["报价"], "若中标净额":row["若中标净额"],
                                  "现行":options["现行"]["中标亏损概率"], "候选":options[label]["中标亏损概率"]})
            count_scores[label] = {"独立盘面":len(pairs), "逐盘":pairs}
            if pairs:
                for name in ("现行", "候选"):
                    count_scores[label][name] = {"Brier":round(fmean((r[name]-(r["若中标净额"] < 0))**2 for r in pairs), 5),
                                                "放行若中标亏损":sum(r[name] <= RISK_LIMIT and r["若中标净额"] < 0 for r in pairs)}
        result["件数历史先验对照"] = {"口径":"件数方案需要确认的全箱件数，取件数最近的十二局并按件数缩放。轮廓方案按已见形状、品质和可确认的全箱线索匹配此前完整布局。历史盘面和现行估值各占一半。每盘取一笔，优先使用有实盘决策的报价。",
                                      "结果":count_scores}
    return result


def royal_reference_scores(groups):
    outcomes = {}
    for label in ROYAL_REFERENCE_CASES:
        added, removed, scores, changed = [], [], [], []
        for group in groups:
            errors = []
            for quote in group["报价"]:
                options = quote["参考估值方案"]
                baseline = options["现行"]["按现行风险保护可报价"]
                candidate = options[label]
                allowed = candidate["按现行风险保护可报价"]
                net = quote["若中标净额"]
                errors.append((candidate["中标亏损概率"] - (net < 0)) ** 2)
                if candidate["估值"] != options["现行"]["估值"]:
                    changed.append(group["盘面"])
                if baseline != allowed:
                    change = {key:quote[key] for key in ("秒", "倒计时", "报价", "若中标净额", "参考估值", "截图")}
                    change.update(盘面=group["盘面"], 实盘局次=group.get("实盘局次"),
                                  实录终拍最高价=group.get("实录终拍最高价"),
                                  实录钱包净额=group.get("实录钱包净额"), 本人实录中标=group.get("本人实录中标"),
                                  实盘确认此价=quote["报价"] in (group.get("实盘已确认报价") or ()),
                                  现行=options["现行"], 候选=candidate)
                    (added if allowed else removed).append(change)
            scores.append(fmean(errors))
        outcomes[label] = {"盘面等权Brier":round(fmean(scores),5) if scores else None,
                           "估值有变化的独立盘数":len(set(changed)),
                           "新增放行盘数":len({row["盘面"] for row in added}),
                           "新增若中标亏损的报价数":sum(row["若中标净额"] < 0 for row in added),
                           "新增放行":added, "新增拦截":removed}
    return outcomes


def royal_calibration_scores(groups, past_errors):
    compared = []
    for group in groups:
        for row in group["报价"]:
            estimates = row["估值方案"]
            if ROYAL_ERROR_FORECAST not in estimates:
                continue
            topped = type(group["实录终拍最高价"]) is int and group["实录终拍最高价"] > 0 and (
                row["报价"] > group["实录终拍最高价"] or
                group["本人实录中标"] is True and row["报价"] == group["实录终拍最高价"])
            compared.append({"盘面":group["盘面"], "误差样本数":group["误差样本数"], "秒":row["秒"], "报价":row["报价"],
                             "当价若中标净额":row["若中标净额"], "实录钱包净额":group["实录钱包净额"],
                             "达到实录成交参照":topped, "引用实盘决策":row["实盘决策"] is not None,
                             "中标亏损概率":{label: estimates[label]["中标亏损概率"]
                                         for label in ("现行", ROYAL_ERROR_FORECAST)}})

    def crosscheck(rows):
        errors = {}
        changes = []
        for row in rows:
            probabilities = row["中标亏损概率"]
            original, candidate = (probabilities[name] for name in ("现行", ROYAL_ERROR_FORECAST))
            loss = row["当价若中标净额"] < 0
            errors.setdefault(row["盘面"], []).append(((candidate - loss)**2, (original - loss)**2))
            if (original <= RISK_LIMIT) != (candidate <= RISK_LIMIT):
                changes.append({**row, "变化":"新增放行" if candidate <= RISK_LIMIT else "新增拦截"})
        deltas = [1000 * fmean(new - old for new, old in items) for items in errors.values()]
        original_error = fmean(fmean(old for _, old in items) for items in errors.values()) if errors else None
        return {"独立盘面":len(errors), "可比较报价":len(rows),
                "原盘面等权Brier":round(original_error, 5) if errors else None,
                "校准盘面等权Brier":round(original_error + fmean(deltas)/1000, 5) if errors else None,
                "Brier差95%区间":[round(bound/1000, 5) for bound in paired_interval(deltas)] if len(deltas) > 1 else None,
                "逐笔变化":changes}

    return {"口径":"只使用各局此前终拍前可读估值与结算误差，每盘记一次。误差按当时P90与P10差值缩放，和现有箱值分布各占一半。"
                  "达到实录成交参照表示超过实录末价，或该价为本人实录成交。改价后的对手反应与是否成交仍待验证。",
            "起用最少历史盘面":ROYAL_ERROR_WARMUP, "历史盘面误差":past_errors,
            "结果":{label:crosscheck(subset) for label, subset in (
                ("可比报价", compared), ("含原始模型决定", [row for row in compared if row["引用实盘决策"]]),
                ("达到实录成交参照", [row for row in compared if row["达到实录成交参照"]]))},
            "逐笔":compared}


def followup_trial(active: Path, snapshot: Path) -> dict:
    from mumu_bid_windows import CounterofferSample, LeadHistory
    from mumu_elite_rollout import verified_room_rounds
    from mumu_market_behavior import wallet_records
    from mumu_opponent_replies import ReplyCase
    from mumu_reply_windows import fit_profile, room_replies

    frozen = json.loads(snapshot.read_text(encoding="utf-8"))
    room = frozen.get("场次", "富豪场")
    opening, step = frozen.get("起拍价", 600_000), frozen.get("加价档位", 500_000)
    training = []
    for row in frozen["冻结拟合录像"]:
        for raw in row["报价回放"]:
            case = ReplyCase(**{**raw, "reply":CounterofferSample(**raw["reply"]) if raw["reply"] else None,
                                "history":LeadHistory(**raw["history"]) if raw["history"] else None})
            training.append((case, row["结算总价"]))
    absolute = fit_profile([case for case,_ in training], "price_clock_bidders", censor_deadline=True)
    relative = fit_profile([replace(case, price=round(1_000_000*case.price/value)) for case,value in training],
                           "price_clock_bidders", censor_deadline=True)
    wallets = wallet_records([active])
    anchor = frozen["截至实盘局"]
    limit = frozen.get("目标独立盘面数", frozen.get("最少独立富豪盘面"))
    if type(limit) is not int or limit <= 0:
        raise ValueError("跟价核验的目标盘面数须为正整数")
    numbers = {row.key: (wallets.get(row.key, {}).get("goal_net") or {}).get("confirmed_rounds", 0)
               for row in verified_room_rounds((active,), room)}
    eligible = sorted((row for row in room_replies((active,), room, opening, step)
                       if row.own_bid and numbers.get(row.identity, 0) > anchor), key=lambda row:numbers[row.identity])
    held = []
    for row in eligible:
        cases = {case.price:case for case in row.cases if case.lead_seat == 0 and type(case.clock) is int and case.clock >= 5}
        if not cases:
            continue
        events = read_journal(active/row.identity.split("/", 1)[1]/"events.jsonl")
        confirmed = {(note.get("bid_number"), note.get("target")) for event in events if (note := event.get("model_bid"))
                     and note.get("status") == "出价回执已确认"}
        settled = wallets[row.identity].get("settlement") or {}
        bids = []
        for event in events:
            note = event.get("model_bid") or {}
            price, samples = note.get("target"), note.get("box_price_samples") or ()
            if (note.get("status") != "按平均净收益出价" or (note.get("bid_number"), price) not in confirmed
                    or len(samples) < 2 or price not in cases):
                continue
            case = cases.pop(price)
            actual = bool(case.reply and case.reply.delay <= 5)
            baseline = absolute.chance(price, case.clock, case.bidders, 0., 5.)
            replies = tuple(relative.chance(round(1_000_000*price/max(value, 1)), case.clock, case.bidders, 0., 5.)
                            for value in samples)
            record = {"报价":price, "剩余秒":case.clock, "可见竞价席":case.bidders, "五秒内确有跟价":actual,
                      "按绝对价预测":baseline, "用报价前估值分布预测":fmean(replies),
                      "该报价最终中标":bool(settled.get("own_won") and row.own_bid == price), "报价帧":event.get("image")}
            cost, value = note.get("if_won_total_cost"), settled.get("box_value")
            if type(cost) is int and type(value) is int:
                lower = tuple(sample < cost for sample in samples)
                quiet = tuple(1-reply for reply in replies)
                record.update({"报价全成本":cost, "若该报价中标净额":value-cost, "原估值若中标亏损概率":fmean(lower),
                               "估计五秒无人跟价条件下亏损概率":sum(weight*loss for weight,loss in zip(quiet,lower,strict=True))
                                   /sum(quiet) if sum(quiet) else None})
            bids.append(record)
        if bids:
            held.append({"实盘累计":numbers[row.identity], "对局":row.identity, "报价":bids})
            if len(held) == limit:
                break
    scores = {"目标盘面":limit, "已核实盘面":len(held), "已核实报价":sum(len(row["报价"]) for row in held)}
    if held:
        base, candidate = ([fmean((bid[name]-bid["五秒内确有跟价"])**2 for bid in row["报价"]) for row in held]
                           for name in ("按绝对价预测", "用报价前估值分布预测"))
        scores.update({"绝对价Brier":round(fmean(base), 5), "报价前估值分布Brier":round(fmean(candidate), 5),
                       "按盘面重抽误差差值95%区间":[round(value/1000, 5) for value in paired_interval(
                           [(new-old)*1000 for new,old in zip(candidate, base, strict=True)])] if len(held) > 1 else None})
        quiet_rounds = [bids for row in held if (bids := [bid for bid in row["报价"] if not bid["五秒内确有跟价"]
                         and bid.get("估计五秒无人跟价条件下亏损概率") is not None])]
        if quiet_rounds:
            scores["实盘五秒内无人跟价的风险核对"] = {"独立盘面":len(quiet_rounds), **{
                name:round(fmean(fmean((bid[name]-(bid["若该报价中标净额"] < 0))**2 for bid in bids)
                                 for bids in quiet_rounds), 5)
                for name in ("原估值若中标亏损概率", "估计五秒无人跟价条件下亏损概率")}}
    return {"场次":room, "冻结快照":str(snapshot), "结果":scores, "逐盘":held}


def reference_forecasts(guide: EliteGuide, event: dict, earlier, values) -> dict:
    retention = guide.reference_upper_retention
    guide.reference_upper_retention = 1.
    try:
        unbounded = guide.box_values(event)
    finally:
        guide.reference_upper_retention = retention
    upper = (event.get("estimate") or (0, None))[1]
    lower_prior = forecast_quantiles(earlier)["p10"]
    lower_clues = forecast_quantiles(unbounded)["p10"]
    return {"reference_upper":upper, "lower_prior":lower_prior, "lower_clues":lower_clues, "forecast":values,
            "unbounded_forecast":unbounded,
            "prior_guard_forecast":unbounded if upper is not None and upper < lower_prior else values,
            "clue_guard_forecast":unbounded if upper is not None and upper < lower_clues else values}


def late_offer_event(events, match, *, step: int, opening: int, verified_entry: int | None = None):
    settlement = match.summary["settlement"]
    if settlement.get("own_won") is not False:
        return None
    rival = recorded_top_price(match.summary, step=step, opening=opening)
    if rival <= 0:
        return None
    if verified_entry is not None:
        standings = ranked_amounts(match.summary.get("last_visible_final_ranking", ()))
        if standings is None or standings["1P"] >= rival:
            return None
    for event in events:
        note = event.get("model_bid") or {}
        clock, cost, price = event.get("timer"), note.get("if_won_total_cost"), note.get("target")
        if (event.get("phase") != "最终拍卖" or type(clock) is not int or not 3 <= clock <= 10
                or type(cost) is not int or type(price) is not int or price != rival+step
                or (event.get("my_bid_panel") or {}).get("highest") != rival):
            continue
        offer = {"match":match.key, "target":settlement["box_value"], "quote_cost":cost, "quote_price":price,
                 "observed_net":settlement["my_delta"], "seconds":event["seconds"], "clock":clock,
                 "bid_step":step, "logged_risk":note.get("if_won_loss_probability")}
        if verified_entry is not None:
            if (samples := verified_quote_samples(event, price, step, verified_entry)) is None:
                continue
            offer["forecast"] = samples
        return event, offer
    return None


def reference_late_quote(events, match, guide, earlier, *, step: int, opening: int):
    if (offer := late_offer_event(events, match, step=step, opening=opening)) is None:
        return None
    event, quote = offer
    guide.observe(event)
    return {**quote, "floor":(event.get("estimate") or (0,))[0],
            **reference_forecasts(guide, event, earlier, guide.box_values(event))}


def evidence_snapshot(guide, event, values, scale, layout_history):
    numbers = tuple(guide.clues.confirmed_numbers())
    count = next((value for scope,metric,value in numbers if scope == ALL and metric == "总件数"), None)
    highest = next((value for scope,metric,value in numbers if scope == ALL and metric == "最高品质"), None)
    observed = guide.clues.board_memory.items(guide.visible.latest_board, guide.catalog)
    graded = sum(item.rarity is not None for item in observed)
    amounts = sum(metric == "总价值" for _,metric,_ in numbers)
    interval = forecast_quantiles(values)
    similar, matched_count = matched_layout_forecast(guide, event, values, layout_history)
    grade_totals = tuple((scope[1], metric, value) for scope, metric, value in numbers
                         if scope and scope[0] == "品质" and metric in ("总件数", "总占格数")
                         and type(value) is int and 0 <= value <= 120)
    estimate_with_grade_totals = (matched_layout_forecast(guide, event, values, layout_history, grade_totals=grade_totals)[0]
                                  if grade_totals else similar)
    selector_cells = tuple(sorted({(selector, value) for _, _, _, selector, metric, value in guide.clues.confirmed_selectors()
                                   if metric == "占格数" and selector in ("最高品质", "占格最多")}))
    selector_forecast, selector_matches = (matched_layout_forecast(guide, event, values, layout_history, grade_totals=grade_totals,
                                                                   selector_cells=selector_cells)
                                            if selector_cells else (None, 0))
    return {"evidence_context":(len(observed)/40, graded/40, float(count is not None),
                                float(highest is not None), amounts/4,
                                (interval["p90"]-interval["p10"])/scale, fmean(values)/scale),
            "observable_clues":{"稳定可见藏品":len(observed), "可见品质的藏品":graded,
                                "已确认总件数":count, "已确认最高品质":highest, "已确认金额分组":amounts,
                                "已确认的分品质件数或占格":grade_totals, "已确认选择器占格":selector_cells},
            MATCHED_GRADE_TOTALS_FORECAST:estimate_with_grade_totals or values,
            MATCHED_SELECTOR_CELLS_FORECAST:selector_forecast or estimate_with_grade_totals or values,
            "符合选择器占格的匹配盘面数":selector_matches,
            MATCHED_LAYOUT_FORECAST:similar or values, "相近已结算盘面数":matched_count}


def records(rollout: EliteRollout, initial_count: int = 20, *,
            compare_average_counts: bool = False, compare_evidence_precision: bool = False,
            compare_reference_upper: bool = False, calibrate_evidence: bool = False,
            prospective: tuple[int, dict] | None = None) -> tuple[list[dict], list[str]]:
    matches = [row for row in elite_rounds(rollout.folders) if row.summary["settlement"].get("box_value")]
    collect_layouts = calibrate_evidence or prospective is not None
    if collect_layouts:
        from mumu_market_behavior import wallet_records

        journals = prospective[1] if prospective is not None else wallet_records(rollout.folders)
        matches = sorted((match for match in matches if journals.get(match.key, {}).get("time")),
                         key=lambda match:datetime.fromisoformat(journals[match.key]["time"]).timestamp())
    first = {row.key for row in matches[:initial_count]}
    rest = {row.key for row in matches[initial_count:]}
    prices = Path(rollout.data["room_prices"])
    rules = json.loads(prices.read_text(encoding="utf-8"))
    make, training, _, encoder, info = recorded_room_context(list(rollout.folders), prices,
        Path(rollout.data["layout_audit"]), training_ids=first, validation_ids=rest)
    world = next(box for sample in training if (box := make(sample, 0, recorded=True)) is not None)
    folders = {folder.name:folder for folder in rollout.folders}
    catalog = read_catalog(CATALOG_PATH)
    step, opening = rules["bid_step"], rules["final_opening"]
    known, rows, layouts = [], [], []
    for match in matches:
        total = match.summary["settlement"]["box_value"]
        earlier = tuple(known)
        known.append(total)
        layout_history = tuple(layouts)
        if collect_layouts and (layout := settled_layout_profile(match.summary)) is not None:
            layouts.append(layout)
        if match.key in first or match.summary.get("recording_continuation"):
            continue
        if prospective is not None:
            number = (journals[match.key].get("goal_net") or {}).get("confirmed_rounds")
            if type(number) is not int or number <= prospective[0]:
                continue
        folder, name = match.key.split("/", 1)
        guide = EliteGuide(encoder, None, world.prior, catalog, info["盲盒估值先验"], 0, totals=earlier,
                           role=match.summary.get("lobby_role") or "通用角色", step=step, jump=rules["large_raise"],
                           reference_upper_retention=rollout.reference_upper_retention, forecast_width=rollout.forecast_width)
        events = read_journal(folders[folder] / name / "events.jsonl")
        first_quote = first_forecast(events, guide, opening, step, rules["entry_fee"],
                                     use_logged_samples=prospective is not None)
        if first_quote is None or len(first_quote["forecast"]) == 1:
            continue
        event, values, bids = first_quote["event"], first_quote["forecast"], first_quote["opponents"]
        floor_sources = {"参考估值下界":(event.get("estimate") or (0,))[0],
                         "已确认Z级下界":guide.confirmed_z_floor or 0,
                         "已确认藏品价格下界":guide.clues.selector_price_floor(guide.prior)}
        floor = max(floor_sources.values())
        scale = median(earlier)
        rows.append({"match":match.key, "target":total, "forecast":values, "floor":floor, "floor_sources":floor_sources,
                     "quote_cost":first_quote["quote_cost"], "quote_legal":first_quote["quote_legal"],
                     "maximum_quote_cost":event["wallet"]+event["this_round_spent"]+rules["entry_fee"]
                     if first_quote["quote_legal"] else None, "bid_step":step,
                     "scale":scale, "prior":tuple(max(floor, value) for value in earlier),
                     "market":(bids[0]/scale, bids[1]/scale, sum(price > 0 for price in bids)/3),
                     "error":(total-fmean(values))/scale})
        if prospective is not None:
            # Preserve the logged samples when scoring, including how the live forecast applied its own floor.
            rows[-1].update(number=number, frame=event.get("image"), quote=first_quote["minimum"], floor=0,
                            **evidence_snapshot(guide, event, values, scale, layout_history))
            remaining = events[next(index for index, frame in enumerate(events) if frame is event):]
            if (offer := late_offer_event(remaining, match, step=step, opening=opening,
                                         verified_entry=rules["entry_fee"])) is not None:
                late_frame, late = offer
                for frame in remaining:
                    if frame is not event and (not frame.get("model_clue") or frame.get("auction_award")):
                        guide.observe(frame)
                    if frame is late_frame:
                        break
                guide.confirmed_z_floor = guide.clues.confirmed_z_price_floor(guide.prior)
                rows[-1]["late_evidence"] = {**late, "number":number, "frame":late_frame.get("image"), "floor":0,
                                             **evidence_snapshot(guide, late_frame, late["forecast"], scale, layout_history)}
            continue
        if compare_average_counts:
            rows[-1]["average_count_forecast"] = guide.box_values(event, use_average_counts=True)
        if compare_evidence_precision or calibrate_evidence:
            rows[-1]["weaker_evidence_forecast"] = guide.box_values(event, evidence_exponent=.25)
            rows[-1]["unscaled_evidence_forecast"] = guide.box_values(event, evidence_exponent=0.)
        if calibrate_evidence:
            rows[-1].update(evidence_snapshot(guide, event, values, scale, layout_history))
            later = events[next(index for index, frame in enumerate(events) if frame is event)+1:]
            if (offer := late_offer_event(later, match, step=step, opening=opening)) is not None:
                late_event, late = offer
                for frame in later:
                    if not frame.get("model_clue") or frame.get("auction_award"):
                        guide.observe(frame)
                    if frame is late_event:
                        break
                recreated = guide.box_values(late_event)
                raw = tuple(late_event["model_bid"].get("box_price_samples") or ())
                late_values = raw or recreated
                if len(late_values) > 1:
                    rows[-1]["late_evidence"] = {**late, "scale":scale, "forecast":late_values,
                        "logged_forecast_used":bool(raw), "weaker_evidence_forecast":guide.box_values(late_event, evidence_exponent=.25),
                        "floor":max((late_event.get("estimate") or (0,))[0], guide.confirmed_z_floor or 0,
                                    guide.clues.selector_price_floor(guide.prior)),
                        **evidence_snapshot(guide, late_event, late_values, scale, layout_history)}
        if compare_reference_upper:
            rows[-1].update(reference_forecasts(guide, event, earlier, values))
            rows[-1]["late_reference_quote"] = reference_late_quote(events, match, guide, earlier, step=step, opening=opening)
    return rows, info["训练录像"]


def forecast_options(row: dict, past: list[dict]) -> dict[str, tuple[float, ...]]:
    raw = row["forecast"]
    center, floor, scale = fmean(raw), row["floor"], row["scale"]
    features = np.array([sample["market"] for sample in past])
    errors = np.array([sample["error"] for sample in past])
    mean, std = features.mean(axis=0), np.maximum(.10, features.std(axis=0))
    design = (features-mean)/std
    coefficient = np.linalg.solve(design.T@design+12.*np.eye(features.shape[1]), design.T@(errors-errors.mean()))
    market_shift = np.clip(((np.array(row["market"])-mean)/std)@coefficient, -.35, .35)
    conditional = errors - design@coefficient + market_shift

    def blend(residuals):
        estimates = np.maximum(floor, center+scale*residuals)
        return tuple(map(float, np.quantile(raw, QUANTILES))) + tuple(map(float, np.quantile(estimates, QUANTILES)))

    bias = float(np.clip(errors.mean(), -.35, .35))*scale
    return dict(zip(MODELS, (raw, row["prior"], blend(errors), blend(conditional),
                            tuple(max(floor, price+bias) for price in raw)), strict=True))


def report(rows: list[dict], fitted: list[str]) -> dict:
    if len(rows) < 20:
        raise ValueError("至少需要20局可复核的首笔报价前盘面与结算")
    results = [{**row, "options":forecast_options(row, rows[:index])} for index, row in enumerate(rows) if index >= 10]
    midpoint = len(results)//2

    def score(group, name):
        forecasts = [{**row, "forecast":row["options"][name]} for row in group]
        metric = distribution_scores(forecasts, 1.)
        accepted = [row for row in forecasts if fmean(price < row["quote_cost"] for price in row["forecast"]) <= RISK_LIMIT]
        metric.update(平均绝对误差=round(fmean(abs(row["target"]-fmean(row["forecast"])) for row in forecasts)),
                      风险门槛放行=len(accepted), 放行若中标会亏=sum(row["target"] < row["quote_cost"] for row in accepted))
        return metric

    return {
        "藏品先验拟合盘面":fitted,
        "回放口径":"藏品先验使用最早20局中的可复算盘面。每笔比较只用此前结算校准。本席尚未报价且倒计时3至10秒，以实际结算总价作对照。",
        "结果":{label:{name:score(group, name) for name in MODELS}
                for label, group in (("向前校准前段", results[:midpoint]), ("向前校准后段", results[midpoint:]))},
        "逐局":[{"对局":row["match"], "实际总价":row["target"], "报价及费用":row["quote_cost"],
                 "估值":{name:forecast_quantiles(values) for name, values in row["options"].items()},
                 "若中标的亏损概率":{name:round(fmean(price < row["quote_cost"] for price in values), 4)
                                    for name, values in row["options"].items()}}
                for row in results],
    }


def valuation_rank(values: list[float], truth: int) -> float:
    """Measure the realized value's position in a discrete forecast, including tail misses."""
    if truth < values[0]:
        return -.5/len(values)
    if truth > values[-1]:
        return 1+.5/len(values)
    return (bisect_left(values, truth)+bisect_right(values, truth))/(2*len(values))


def risk_calibration_report(rows: list[dict], fitted: list[str]) -> dict:
    history = []
    evidence = []
    for row in rows:
        values = sorted(row["forecast"])
        cost = row["quote_cost"]
        if len(history) >= 12 and row["quote_legal"]:
            raw = bisect_left(values, cost)/len(values)
            recent = history[-16:]
            # Shrink both estimates back to the existing forecast. Keep directly observed bounds.
            options = {"当前":raw}
            for name, earlier in (("历局分位校准", history), ("最近16局分位校准", recent)):
                options[name] = (24*raw + sum(rank <= raw for rank in earlier))/(24+len(earlier)) if cost > row["floor"] else 0.
            evidence.append({"对局":row["match"], "最低报价加费用":cost, "结算总价":row["target"],
                             "当时估值样本":len(values), "校准样本":len(history), "亏损概率":options})
        history.append(valuation_rank(values, row["target"]))
    if len(evidence) < 12:
        raise ValueError("用于风险校准的历史录像不足十二局可报价盘面")

    def scores(group, name):
        estimates = [row["亏损概率"][name] for row in group]
        respective = [row["亏损概率"]["当前"] for row in group]
        profits = [row["结算总价"]-row["最低报价加费用"] for row in group]
        errors = [(p-(profit < 0))**2 for p,profit in zip(estimates, profits, strict=True)]
        reference = [(p-(profit < 0))**2 for p,profit in zip(respective, profits, strict=True)]
        delta = [1000*(new-old) for new,old in zip(errors, reference, strict=True)]
        permitted = [profit for p,profit in zip(estimates, profits, strict=True) if p <= RISK_LIMIT]
        added = [profit for p,q,profit in zip(estimates, respective, profits, strict=True) if p <= RISK_LIMIT < q]
        dropped = [profit for p,q,profit in zip(estimates, respective, profits, strict=True) if q <= RISK_LIMIT < p]
        return {"独立盘面":len(group), "Brier":round(fmean(errors), 4),
                "相对当前Brier差95%区间":[round(bound/1000, 5) for bound in paired_interval(delta)],
                "放行":len(permitted), "放行后若中标会亏":sum(profit < 0 for profit in permitted),
                "新增放行若中标净额":added, "新增拦截若中标净额":dropped}

    pivot = len(evidence)//2
    return {"口径":"新贵场实录首次可报价盘面，只用此前盘面的结算校准亏损概率。"
                   "以现有22.5%门槛对照，若中标净额只用于辨别风险，不能推断改价后是否会中标。",
            "藏品先验训练录像":fitted, "结果":{
                section:{name:scores(group, name) for name in evidence[0]["亏损概率"]}
                for section, group in (("前段", evidence[:pivot]), ("新留出后段", evidence[pivot:]))},
            "逐局":evidence}


def compare_forecasts(group: list[dict], names: dict[str, str]) -> dict:
    if not group:
        return {}
    scores = {}
    baseline_error = [(fmean(price < row["quote_cost"] for price in row["forecast"])
                       - (row["target"] < row["quote_cost"]))**2 for row in group]
    for name, field in names.items():
        rewrites = [{**row, "forecast":row[field]} for row in group]
        risk = [fmean(price < row["quote_cost"] for price in row[field]) for row in group]
        margins = [row["target"]-row["quote_cost"] for row in group]
        scores[name] = {**distribution_scores(rewrites, 1.),
                        "均值绝对误差":round(fmean(abs(fmean(row[field])-row["target"]) for row in group)),
                        "相对现行Brier差95%区间":[round(value/1000, 5) for value in paired_interval([
                            1000*((chance-(margin < 0))**2-old)
                            for chance, margin, old in zip(risk, margins, baseline_error, strict=True)])] if len(group) > 1 else None,
                        "放行":sum(chance <= RISK_LIMIT for chance in risk),
                        "放行且按该价中标会亏":sum(chance <= RISK_LIMIT and margin < 0
                                                for chance, margin in zip(risk, margins, strict=True))}
    return scores


def average_count_report(rows: list[dict], fitted: list[str]) -> dict:
    eligible = [row for row in rows if row["quote_legal"]]
    if not eligible:
        raise ValueError("缺少可以核对首笔最低报价、估值与实际结算的录像")
    names = {"现行":"forecast", "均价约束件数":"average_count_forecast"}

    changes = [row for row in eligible if row["forecast"] != row["average_count_forecast"]]
    return {"口径":"保留现有估值范围和风险门槛。对于已有均价且件数未知的分组，将以往的平均件数约束在终拍前得出的候选范围内。"
                   "比较余额与报价次数允许最低报价的实盘画面。结算只用于事后验证。",
            "藏品先验训练录像":fitted, "可报价局数":len(eligible), "影响估值局数":len(changes),
            "结果":{"全部可报价局":compare_forecasts(eligible, names),
                    "按时间取后半":compare_forecasts(eligible[len(eligible)//2:], names),
                    "估值改变局":compare_forecasts(changes, names)},
            "逐局改变":[{"对局":row["match"],"结算总价":row["target"],"报价总成本":row["quote_cost"],
                         "估值":{name:forecast_quantiles(row[field]) for name, field in names.items()},
                         "中标亏损概率":{name:round(fmean(price < row["quote_cost"] for price in row[field]), 4)
                                         for name, field in names.items()}} for row in changes]}


def quote_ladder_report(rows: list[dict], fitted: list[str]) -> dict:
    baseline = MODELS[0]
    calibrated = MODELS[3]
    conservative = "两种估值取较高亏损概率"
    options = (baseline, MODELS[1], MODELS[2], calibrated, conservative)
    evidence = []
    for index, row in enumerate(rows):
        if index < 12 or not row["quote_legal"]:
            continue
        forecasts = forecast_options(row, rows[:index])
        quotes = []
        for raise_steps in (0, 1, 4):
            cost = row["quote_cost"]+raise_steps*row["bid_step"]
            if cost > row["maximum_quote_cost"]:
                continue
            estimates = {name:fmean(price < cost for price in forecasts[name]) for name in options[:-1]}
            estimates[conservative] = max(estimates[baseline], estimates[calibrated])
            quotes.append({"高于最低报价的档数":raise_steps, "全部费用":cost, "若中标净额":row["target"]-cost,
                           "亏损概率":estimates})
        evidence.append({"盘面":row["match"], "报价阶梯":quotes})
    if len(evidence) < 12:
        raise ValueError("可核对报价的独立盘面不足十二局")

    def score(group, raise_steps, name):
        cases = [quote for row in group for quote in row["报价阶梯"] if quote["高于最低报价的档数"] == raise_steps]
        if not cases:
            return {"盘面":0}
        errors = []
        shifts = []
        accepted = []
        blocked = []
        added = []
        for quote in cases:
            net = quote["若中标净额"]
            risk, base_risk = (quote["亏损概率"][key] for key in (name, baseline))
            loss = net < 0
            error = (risk-loss)**2
            errors.append(error)
            shifts.append(1000*(error-(base_risk-loss)**2))
            if risk <= RISK_LIMIT:
                accepted.append(net)
                if base_risk > RISK_LIMIT:
                    added.append(net)
            elif base_risk <= RISK_LIMIT:
                blocked.append(net)
        return {"盘面":len(cases), "Brier":round(fmean(errors),5),
                "相对现行Brier差95%区间":[round(bound/1000,5) for bound in paired_interval(shifts)],
                "放行":len(accepted), "若中标会亏":sum(net < 0 for net in accepted),
                "相对现行新增放行的若中标净额":added, "相对现行新增拦截的若中标净额":blocked}

    pivot = len(evidence)//2
    return {"口径":"每局只用首次可报价时看到的信息。概率校准只使用此前结算。"
                   "在同一画面核对最低价、上浮一档和上浮四档，没有假定该价格实际会成交。",
            "藏品先验训练录像":fitted,
            "结果":{section:{str(steps):{name:score(group, steps, name) for name in options} for steps in (0, 1, 4)}
                    for section, group in (("前段", evidence[:pivot]), ("后段", evidence[pivot:]))},
            "逐局":evidence}


def evidence_precision_report(rows: list[dict], fitted: list[str]) -> dict:
    eligible = [row for row in rows if row["quote_legal"]]
    if not eligible:
        raise ValueError("缺少可复核的首笔报价盘面")
    names = {"现行":"forecast", "线索对区间的收窄减半":"weaker_evidence_forecast",
             "线索不缩窄估值区间":"unscaled_evidence_forecast"}
    pivot = len(eligible)//2
    return {"口径":"固定藏品估价、早期箱价、可见上下界及实盘估值倍率。仅比较估值区间随线索增加的收窄幅度。",
            "藏品先验训练录像":fitted,
            "证据收窄指数":[.5, .25, 0.],
            "真实箱值低于使用中的下界":[{"盘面":row["match"], "结算总价":row["target"], **row["floor_sources"]}
                                   for row in eligible if row["target"] < row["floor"]],
            "结果":{label:compare_forecasts(group, names)
                    for label, group in (("时间前半", eligible[:pivot]), ("时间后半", eligible[pivot:]))},
            "逐局":[{"盘面":row["match"], "结算总价":row["target"], "报价总成本":row["quote_cost"],
                     "估值":{name:forecast_quantiles(row[field]) for name, field in names.items()},
                     "中标亏损概率":{name:round(fmean(price < row["quote_cost"] for price in row[field]),4)
                                  for name, field in names.items()}}
                    for row in eligible]}


def calibrated_residuals(row: dict, previous: list[dict]) -> dict[str, tuple[float, ...]]:
    incumbent = np.quantile(row["forecast"], QUANTILES)
    center = fmean(row["forecast"])
    contextual = np.asarray([p["evidence_context"] for p in previous])
    scales = np.maximum(contextual.std(axis=0), .15)
    distance = np.linalg.norm((contextual-np.asarray(row["evidence_context"]))/scales, axis=1)
    errors = np.asarray([p["error"] for p in previous])
    nearest = np.argsort(distance, kind="stable")[:24]

    def mixed(pool):
        forecasts = np.maximum(row["floor"], center+row["scale"]*np.quantile(pool, QUANTILES))
        return tuple(map(float, incumbent)) + tuple(map(float, forecasts))

    return {"历史误差各半":mixed(errors), "相近盘面历史误差各半":mixed(errors[nearest])}


def evidence_residual_report(rows: list[dict], fitted: list[str]) -> dict:
    checked = []
    late = []
    for index, row in enumerate(rows):
        if row["quote_legal"] and index >= 25:
            checked.append({**row, **calibrated_residuals(row, rows[:index])})
            if opportunity := row.get("late_evidence"):
                late.append({**opportunity, **calibrated_residuals(opportunity, rows[:index])})
    if len(checked) < 20:
        raise ValueError("相近盘面误差复核需要至少20个留出报价盘面")
    names = {"现行":"forecast", "线索对区间的收窄减半":"weaker_evidence_forecast",
             "历史误差各半":"历史误差各半", "相近盘面历史误差各半":"相近盘面历史误差各半",
             MATCHED_LAYOUT_FORECAST:MATCHED_LAYOUT_FORECAST, MATCHED_GRADE_TOTALS_FORECAST:MATCHED_GRADE_TOTALS_FORECAST}
    groups = {"全部":checked, "较早":checked[:-35], "最新35盘":checked[-35:],
              "有可比结算布局的盘面":[row for row in checked if row["相近已结算盘面数"]],
              "有分品质件数或占格的盘面":[row for row in checked if row["observable_clues"]["已确认的分品质件数或占格"]]}
    details = []
    for row in checked:
        cost = row["quote_cost"]
        probabilities = {name:round(fmean(value < cost for value in row[field]), 5) for name,field in names.items()}
        details.append({"盘面":row["match"], "线索":row["observable_clues"], "结算总价":row["target"], "报价全成本":cost,
                        "用于轮廓匹配的历史盘面数":row["相近已结算盘面数"],
                        "若中标净额":row["target"]-cost, "中标亏损概率":probabilities,
                        "估值":{name:forecast_quantiles(row[field]) for name,field in names.items()}})
    late_quotes = []
    for row in late:
        cost = row["quote_cost"]
        risk = {name:round(fmean(value < cost for value in row[field]), 5) for name,field in names.items()}
        advantage = row["target"]-cost-row["observed_net"]
        late_quotes.append({"盘面":row["match"], "报价":row["quote_price"], "倒计时":row["clock"],
                            "若中标比实盘多赚":advantage, "多跟一档并回价后的同条件净增量":advantage-2*row["bid_step"],
                            "使用原始实盘估值样本":row["logged_forecast_used"], "中标亏损概率":risk})
    return {"口径":"按账本结算时间排序，每盘只使用此前实盘。相近误差方案按线索和估值区间匹配，轮廓方案用已见形状、品质和当时确认的全箱线索匹配历史结算布局。分品质方案额外对照当时确认的该品质件数和占格数。候选方案都保留一半现行估值。当前盘面的结算只作事后评分。",
            "藏品先验训练录像":fitted, "结果":{name:compare_forecasts(group, names) for name,group in groups.items() if group},
            "末段超过实录最高价一档":{
                "口径":"对照实际有人中标、我方未中标的录像，只检查首笔画面之后，领先价已达到实录最高报价且我方可再报一档的时点。"
                       "净增量假设我方中标，另一列假设对手加一档、我方再加一档后中标。",
                "盘面数":len(late), "使用原始估值样本的盘面数":sum(row["logged_forecast_used"] for row in late),
                "若中标比实盘多赚的盘面数":sum(row["若中标比实盘多赚"] > 0 for row in late_quotes),
                "多跟一档并回价后仍比实盘多赚的盘面数":sum(row["多跟一档并回价后的同条件净增量"] > 0 for row in late_quotes),
                "不挑盘面均按此价中标的平均净增量":round(fmean(row["若中标比实盘多赚"] for row in late_quotes))
                if late_quotes else None,
                "结果":compare_forecasts(late, names),
                "使用原始估值样本的结果":compare_forecasts([row for row in late if row["logged_forecast_used"]], names),
                "逐盘":late_quotes},
            "逐盘":details}


def grade_forecast_trial(active: Path, snapshot: Path) -> dict:
    from mumu_market_behavior import wallet_records

    frozen = json.loads(snapshot.read_text(encoding="utf-8"))
    anchor = frozen["起点（之后的盘面用于前瞻复核）"]
    target = frozen.get("目标独立盘面数", 20)
    if (type(anchor) is not int or anchor < 1 or type(target) is not int or target < 1
            or frozen["当前风险门槛"] != RISK_LIMIT):
        raise ValueError("品质件数前瞻复核需要固定的局次、盘面数和中标风险门槛")
    plan = EliteRollout(active/"新贵场模型发布配置.json", active)
    journal = wallet_records(list(plan.folders))
    rows, fitted = records(plan, prospective=(anchor, journal))
    rows = rows[:target]
    names = {"实盘原始估值":"forecast", MATCHED_LAYOUT_FORECAST:MATCHED_LAYOUT_FORECAST,
             MATCHED_GRADE_TOTALS_FORECAST:MATCHED_GRADE_TOTALS_FORECAST}
    completed = sum(row.get("room") == "新贵场" and (row.get("goal_net") or {}).get("confirmed_rounds", 0) > anchor
                    for row in journal.values())
    def evidence(row, quote):
        cost = row["quote_cost"]
        return {"实盘累计":row["number"], "盘面":row["match"], "报价":quote,
                "报价画面":row["frame"], "费用合计":cost, "结算总价":row["target"],
                "若中标净额":row["target"]-cost, "线索":row["observable_clues"],
                "概率":{label:round(fmean(value < cost for value in row[field]), 5)
                        for label,field in names.items()}}

    late = [row["late_evidence"] for row in rows if row.get("late_evidence")]
    late_details = []
    for row in late:
        detail = {**evidence(row, row["quote_price"]), "倒计时":row["clock"],
                  "若对手跟一档且我方回一档后中标净额":row["target"]-row["quote_cost"]-2*row["bid_step"]}
        ledger = journal[row["match"]]
        if ledger.get("net_source") == "结算页与大厅一致":
            actual = (ledger.get("settlement") or {}).get("my_delta")
            if type(actual) is int:
                detail.update(实盘净额=actual, 若中标比实盘多赚=detail["若中标净额"]-actual)
        late_details.append(detail)
    with_grade = [row for row in rows if row["observable_clues"]["已确认的分品质件数或占格"]]
    return {"起点局次":anchor, "目标盘面":target, "新贵场后续已结算":completed, "原始报价可核实":len(rows),
            "已有分品质件数或占格":len(with_grade), "藏品先验训练录像":fitted,
            "口径":"每盘只取我方尚未报价时第一笔带有原始估值样本和完整成本的最低合法报价。"
                   "匹配方案只用报价前已经确认的线索和更早结算的盘面。净额按该报价成交计算。",
            "结果":compare_forecasts(rows, names), "有分品质线索的结果":compare_forecasts(with_grade, names),
            "逐盘":[evidence(row, row["quote"]) for row in rows],
            "实录最高对手价再加一档":{"口径":"在上述各盘里，找出当时确实出现过的最低跟价，且比录像里对手最终报价高一档。"
                                  "我方中标及双方各再加一档均为假设，用来对照收益和风险。",
                                  "盘面":len(late), "结果":compare_forecasts(late, names), "逐盘":late_details}}


def reference_upper_report(rows: list[dict], fitted: list[str]) -> dict:
    eligible = [row for row in rows if row["quote_legal"]]
    if not eligible:
        raise ValueError("缺少可核对的首笔报价盘面")
    names = REFERENCE_MODELS
    recent = eligible[-35:]
    recent_ids = {row["match"] for row in recent}
    groups = {"较早盘面":eligible[:-len(recent)], "最新35盘":recent}
    changes = {name:[] for name in names if name != "现行"}
    for row in eligible:
        before = fmean(value < row["quote_cost"] for value in row["forecast"])
        for label in changes:
            risk = fmean(value < row["quote_cost"] for value in row[names[label]])
            if before > RISK_LIMIT >= risk:
                changes[label].append({"盘面":row["match"], "参考估值上界":row["reference_upper"],
                    "历史箱价P10":row["lower_prior"], "仅用线索推断P10":row["lower_clues"],
                    "最低报价的总成本":row["quote_cost"], "若中标净额":row["target"]-row["quote_cost"],
                    "现行风险":round(before, 4), "调整后风险":round(risk, 4), "属于最新35盘":row["match"] in recent_ids})
    late = [row["late_reference_quote"] for row in eligible if row["late_reference_quote"] is not None]
    late_detail = []
    for row in late:
        margin = row["target"]-row["quote_cost"]-row["observed_net"]
        late_detail.append({"盘面":row["match"], "报价":row["quote_price"], "倒计时":row["clock"],
            "若中标比实盘多赚":margin, "对手多跟一档且我方跟回后的差额":margin-2*row["bid_step"],
            "实盘风险":row["logged_risk"], "重建风险":{label:round(fmean(price < row["quote_cost"] for price in row[field]),4)
                for label,field in names.items()}})
    return {"口径":"固定盘面、估值宽度、确认线索与首笔风险保护，只调整参考上界。各局历史分位数只用此前结算。"
                   "按实际成交后的盒值对照首笔可报价盘面，若中标净额不能推断对手收到改价后的动作。",
            "藏品先验训练录像":fitted, "结果":{label:compare_forecasts(group, names) for label, group in groups.items()},
            "相对现行新增放行":changes, "最新留出盘面":[row["match"] for row in recent],
            "超过实录对手最终价一档":{"口径":"只核对当时画面实际出现的机会。重放估值与实盘日志分别保留。",
                "全部":compare_forecasts(late, names), "后35盘":compare_forecasts(
                    [row for row in late if row["match"] in recent_ids], names), "逐盘":late_detail}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--risk-calibration", action="store_true", help="检验只用此前结算校准首笔中标亏损概率")
    mode.add_argument("--average-counts", action="store_true", help="检验用均价候选范围约束估价件数")
    mode.add_argument("--quote-ladder", action="store_true", help="复核同一实盘画面最低价及上浮报价的估值风险")
    mode.add_argument("--evidence-precision", action="store_true", help="复核线索证据如何收窄估值区间")
    mode.add_argument("--evidence-residuals", action="store_true", help="按报价前可见线索匹配较早盘面的估值误差")
    mode.add_argument("--royal-quotes", action="store_true", help="重放富豪场逐笔可报价盘面并比较亏损风险")
    mode.add_argument("--followup-snapshot", "--royal-followup-snapshot", type=Path,
                      help="用此前冻结模型核对后续实际报价后的跟价")
    mode.add_argument("--grade-forecast-snapshot", type=Path, help="按冻结日期复核实盘原始估值与分品质估值")
    mode.add_argument("--reference-upper", action="store_true", help="检验何时应保留参考估值上界以上的样本")
    parser.add_argument("--royal-extra-cap-steps", type=int, default=0, help="富豪场额外复核实盘上限以上的若干档")
    parser.add_argument("--royal-count-prior", action="store_true", help="富豪场按已确认全箱件数复核估值")
    parser.add_argument("--royal-error-calibration", action="store_true", help="用此前富豪场实录终拍误差校准中标风险")
    parser.add_argument("--royal-reference-upper", action="store_true", help="保持风险保护，比较参考估值上界以上样本的保留比例")
    parser.add_argument("--royal-release-snapshot", type=Path, help="用已冻结的富豪场发布清单复算当时的藏品先验和阶段报价上限")
    args = parser.parse_args()
    if args.royal_extra_cap_steps < 0 or args.royal_extra_cap_steps and not args.royal_quotes:
        parser.error("额外报价档数只能用于富豪场报价复核，且须为非负整数")
    if args.royal_count_prior and not args.royal_quotes:
        parser.error("全箱件数先验需要富豪场报价复核")
    if args.royal_error_calibration and not args.royal_quotes:
        parser.error("历局终拍误差校准需要富豪场报价复核")
    if args.royal_reference_upper and not args.royal_quotes:
        parser.error("参考估值上界对照需要富豪场报价复核")
    if args.royal_release_snapshot and not args.royal_quotes:
        parser.error("富豪场发布快照需要富豪场报价复核")
    active = args.active.resolve()
    evaluate = (reference_upper_report if args.reference_upper else quote_ladder_report if args.quote_ladder
                else evidence_residual_report if args.evidence_residuals
                else evidence_precision_report if args.evidence_precision
                else average_count_report if args.average_counts else risk_calibration_report if args.risk_calibration else report)
    result = (grade_forecast_trial(active, args.grade_forecast_snapshot) if args.grade_forecast_snapshot else
              followup_trial(active, args.followup_snapshot) if args.followup_snapshot else
              royal_quote_report(active, extra_cap_steps=args.royal_extra_cap_steps, count_prior=args.royal_count_prior,
                                 error_calibration=args.royal_error_calibration,
                                 reference_upper=args.royal_reference_upper,
                                 release_snapshot=args.royal_release_snapshot) if args.royal_quotes else
              evaluate(*records(EliteRollout(active / "新贵场模型发布配置.json", active),
                                compare_average_counts=args.average_counts, compare_evidence_precision=args.evidence_precision,
                                compare_reference_upper=args.reference_upper, calibrate_evidence=args.evidence_residuals)))
    save(args.output, result)
    print(json.dumps(result["结果"], ensure_ascii=False))
