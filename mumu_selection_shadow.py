"""Check a selected final-bid model against quotes as they appeared in the recordings."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import fmean
import warnings

from mumu_auction_sim import FINAL_ATTEMPTS
from mumu_bid_windows import ExecutionWindows
from mumu_box_value import CATALOG_PATH, read_catalog
from mumu_catalog_box import CatalogPrior, layouts_from_audit
from mumu_clue_observer import audit_settlements
from mumu_clue_sim import ALL, CluePrior, RecordedClues
from mumu_elite_rollout import EliteRollout, elite_rounds
from mumu_final_shadow import VisibleMatch
from mumu_generic_selfplay import FINAL, PASS
from mumu_live_policy import LIVE_PROFIT_AGGRESSION
from mumu_market_replay import observed_window, ranked_amounts
from mumu_model_selection import final_features


def fitted_prior(folders, ids, catalog):
    layouts = [layout for folder in folders for layout in layouts_from_audit(audit_settlements(folder))
               if layout.recording in ids]
    if len({layout.recording for layout in layouts}) != len(ids):
        raise ValueError("选型报告的训练盘面与本地结算图不一致")
    prior = CluePrior(CatalogPrior(layouts, ids, catalog, category_prior=True, item_prior=True), catalog)
    totals = tuple(layout.value for layout in layouts)
    return prior, fmean(totals), totals


def raw_and_reference(memory, board, prior, catalog, center, totals, band):
    estimate, evidence = memory.estimate(board, center, prior, catalog)
    exact = {value for scope, metric, value in memory.confirmed_numbers()
             if scope == ALL and metric == "总价值" and type(value) in (int, float) and value > 0}
    if len(exact) == 1:
        value = float(next(iter(exact)))
        return value, evidence, (value,)
    lo, hi = band or (0., float("inf"))
    scale = max(1., evidence)**.5
    prices = tuple(min(hi, max(lo, estimate+(total-center)/scale)) for total in totals)
    return estimate, evidence, prices


def tap_plan(panel, target, minimum, step, jump, timer, lowest_available):
    amount = panel.get("amount")
    if type(amount) is not int or amount > target:
        return None
    if amount == target and panel.get("confirm_enabled"):
        return "确认出价", .20
    if amount < target and target == minimum and lowest_available and timer > 1:
        return "最低出价", .20
    gap = target-amount
    jumps, gap = divmod(gap, jump) if panel.get("jump_enabled") else (0, gap)
    steps, remainder = divmod(gap, step)
    timing = ExecutionWindows((), ())
    if (jumps or steps) and not remainder and (not steps or panel.get("raise_enabled")) and timing.can_finish_bid(
            timer, jumps+steps, jump=False):
        return "固定金额", timing.required_time(jumps+steps, jump=False)
    return None


def quote_states(rows, prior, catalog, center, totals, opening, step, jump, role, attempts, window_seconds):
    match = VisibleMatch(bid_step=step, bid_offsets=(0, step, jump), role=role)
    memory = RecordedClues(remember_board=True)
    last_key = offer_time = band = wallet = spent = None
    for index, row in enumerate(rows):
        if row.get("model_bid") or row.get("model_clue"):
            continue
        if type(row.get("wallet")) is int:
            wallet = row["wallet"]
        if type(row.get("this_round_spent")) is int:
            spent = row["this_round_spent"]
        before = match.live_highest
        match.observe(row)
        if row.get("phase") != "最终拍卖":
            memory.observe(row)
            continue
        if row.get("estimate"):
            band = row["estimate"]
        if match.live_highest > before:
            offer_time = row["seconds"]
        panel = row.get("my_bid_panel") or {}
        ranks = ranked_amounts(row.get("leaderboard", []))
        timer = row.get("timer")
        if (ranks is None or ranks != match.last_amounts or panel.get("highest") != match.live_highest
                or ranks["1P"] or panel.get("attempts_left") != attempts or type(timer) is not int
                or not 0 < timer <= window_seconds or type(wallet) is not int or type(spent) is not int
                or row.get("bid_increments", {}).get("small", step) != step):
            last_key = None
            continue
        key = tuple(sorted(ranks.items())), panel.get("amount")
        quote_id = row["seconds"]
        repeat = last_key is not None and key == last_key[0] and quote_id > last_key[1]
        last_key = key, quote_id
        if not repeat:
            continue
        minimum = match.live_highest+step if match.live_highest else opening
        legal = {PASS:0, **{action:minimum+offset for action, offset in enumerate((0, step, jump), FINAL)
                           if minimum+offset <= wallet}}
        if len(legal) == 1:
            continue
        estimate, evidence, values = raw_and_reference(memory, match.latest_board, prior, catalog, center, totals, band)
        view = match.priced_view(row, catalog, estimate, evidence, wallet, spent, attempts, legal)
        elapsed = max(0., quote_id-offer_time) if offer_time is not None else None
        view = replace(view, opening_price=opening, seconds_since_offer=elapsed)
        yield index, view, values, minimum


def classify(rows, states, model, unit, threshold, step, jump):
    if not states:
        return [], {}
    features = []
    actions = []
    for _, view, values, _ in states:
        choices = tuple(action for action in view.legal_prices if action >= FINAL)
        actions.append(choices)
        for estimate in (view.estimate, fmean(values)):
            shaped = replace(view, estimate=estimate)
            features.extend(final_features(shaped, action, unit) for action in choices)
    predictions = iter(model.predict(features))
    quotes = []
    first = {}
    for (index, view, values, minimum), choices in zip(states, actions, strict=True):
        raw, reference = ({action:float(next(predictions)) for action in choices} for _ in range(2))

        def select(scores):
            action = max(scores, key=scores.__getitem__)
            return action if scores[action] > threshold else PASS

        primary, sensitivity = select(raw), select(reference)
        identity = (view.legal_prices[FINAL], view.timer_seconds, primary, sensitivity)
        if quotes and quotes[-1]["identity"] == identity:
            continue
        row = rows[index]
        target = view.legal_prices[primary]
        margin = fmean(LIVE_PROFIT_AGGRESSION.loss_adjusted_profit(value-target) for value in values) if primary else None
        plan = tap_plan(row["my_bid_panel"], target, minimum, step, jump, view.timer_seconds,
                        row.get("lowest_bid_available") and margin > step) if primary else None
        info = {"identity":identity, "时点":row["seconds"], "剩余秒数":view.timer_seconds,
                "截图":row.get("image"), "录像帧":row.get("video_frame"), "面板已选金额":row["my_bid_panel"].get("amount"),
                "当前最低报价":minimum,
                "原始估值":round(view.estimate), "按实盘参考价修正估值":round(fmean(values)),
                "原始建议":target, "修正估值后建议":view.legal_prices[sensitivity],
                "预计相对等待增益":round(raw[primary]*unit) if primary else 0,
                "成交时风险调整后毛利":round(margin) if margin is not None else None}
        if plan:
            button, required = plan
            info.update({"输入方案":button, "报价窗口":observed_window(rows, index, required)["status"]})
        quotes.append(info)
        if primary:
            first.setdefault("原始建议", info)
            if primary == sensitivity:
                first.setdefault("两种估值一致", info)
                if margin > 0 and plan and info["报价窗口"] == "可见时间充足":
                    first.setdefault("可执行且预估毛利为正", info)
    for quote in quotes:
        quote.pop("identity")
    return quotes, first


def summarize(records):
    label = "可执行且预估毛利为正"
    modes = {"原始建议":Counter(), "两种估值一致":Counter(), label:Counter()}
    for row in records:
        for mode, tape in modes.items():
            signal = row["各口径首笔建议"].get(mode)
            if not signal:
                continue
            price = signal["原始建议"]
            tape["建议出价的盘面"] += 1
            tape["建议高于当时最低价"] += price > signal["当前最低报价"]
            tape["建议高于最终盒值"] += price > row["结算盒值"]
            if row["自身全程未报价"]:
                tape["原实盘未报价的盘面"] += 1
                tape["高于录像中的对手终价"] += price > row["对手最高报价"]
    return {"盘面数":len(records), "可用报价时点":sum(row["有效报价时点"] for row in records),
            "没有可复算报价的盘面":sum(not row["有效报价时点"] for row in records),
            "两个估值口径的动作差异":sum(row["估值口径改变动作时点"] for row in records),
            "各口径对比":{mode:dict(counts) for mode, counts in modes.items()}}


def main():
    import joblib
    from sklearn.exceptions import InconsistentVersionWarning

    parser = argparse.ArgumentParser(description=__doc__)
    source_dir = parser.add_mutually_exclusive_group(required=True)
    source_dir.add_argument("--active", type=Path)
    source_dir.add_argument("--data", type=Path, action="append")
    parser.add_argument("--room-prices", type=Path)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--forest", action="store_true", help="回放报告中的最佳随机森林候选")
    args = parser.parse_args()
    source = json.loads(args.report.read_text(encoding="utf-8"))
    if sha256(args.selection.read_bytes()).hexdigest() != source["模型SHA256"]:
        raise ValueError("模型文件与选型报告的校验值不一致")
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        saved = joblib.load(args.selection)
    candidate = (saved.get("forest_review") if args.forest else
                 {"estimator":saved["estimator"], "cutoff":saved["cutoff"], "label":saved["selected"]})
    if saved["room"] != "新贵场" or candidate is None or candidate["estimator"] is None:
        raise ValueError("选型文件没有新贵场的可回放预测模型")
    if args.active is not None:
        active = args.active.resolve()
        rollout = EliteRollout(active/"新贵场模型发布配置.json", active)
        data, prices = rollout.folders, Path(rollout.data["room_prices"])
    else:
        if args.room_prices is None:
            parser.error("指定录像目录时须同时指定 --room-prices")
        data, prices = tuple(args.data), args.room_prices
    rules = json.loads(prices.read_text(encoding="utf-8"))
    opening, step, jump = (rules[key] for key in ("final_opening", "bid_step", "large_raise"))
    attempts = rules.get("bid_attempts", FINAL_ATTEMPTS)
    catalog = read_catalog(CATALOG_PATH)
    fitted = set(source["训练盘面"])
    tuned = set(source["选型盘面"])
    held = set(source["复核盘面"])
    prior, center, totals = fitted_prior(data, fitted, catalog)
    folders = {folder.name:folder for folder in data}
    groups = {"模拟独立复核盘面的实盘录像":[], "未参与拟合和选型的其他录像":[]}
    window = saved.get("window_seconds", 10)
    for match in elite_rounds(data):
        if match.key in fitted or match.key in tuned or match.summary.get("recording_continuation"):
            continue
        name, folder = match.key.split("/", 1)
        path = folders[name]/folder/"events.jsonl"
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        final = ranked_amounts(match.summary.get("last_visible_final_ranking", []))
        settlement = match.summary["settlement"]
        if final is None or type(settlement.get("box_value")) is not int:
            continue
        role = match.summary.get("lobby_role") or "通用角色"
        states = list(quote_states(rows, prior, catalog, center, totals, opening, step, jump, role, attempts, window))
        quotes, first = classify(rows, states, candidate["estimator"], saved["coin_unit"], candidate["cutoff"], step, jump)
        records = groups["模拟独立复核盘面的实盘录像" if match.key in held else "未参与拟合和选型的其他录像"]
        records.append({"录像":match.key, "角色":role, "结算盒值":settlement["box_value"],
                        "对手最高报价":max(final[seat] for seat in ("2P", "3P", "4P")),
                        "自身全程未报价":final["1P"] == 0, "自身实盘净收益":settlement["my_delta"],
                        "有效报价时点":len(quotes), "各口径首笔建议":first,
                        "估值口径改变动作时点":sum(q["原始建议"] != q["修正估值后建议"] for q in quotes),
                        "逐时点":quotes})
    result = {"模型":candidate["label"], "模型校验值":source["模型SHA256"],
              "盘口口径":f"只看我方首笔实际出价前、倒计时{window}秒以内连续两次一致的报价",
              "选型时各策略共用出价窗口":source.get("受评策略共用出价窗口秒数"),
              "说明":"结算值和对手最后报价仅用于事后检查。录像无法确定对手遇到新报价时会怎样反应。",
              "对照":{key:summarize(rows) for key, rows in groups.items()}, "逐录像":groups}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result["对照"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
