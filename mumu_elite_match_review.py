"""Review consecutive matches as their settlement and recording become available."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from time import monotonic, sleep

from mumu_box_value import CATALOG_PATH, read_catalog
from mumu_live_batch import process_lock, read_journal, saved_summary
from mumu_clue_metric_learning import numeric_checks
from mumu_clue_receipts import with_recovered_auction_receipts
from mumu_clue_sim import ClueAnswer, ClueRule, RecordedClues, effect, late_clue_priority
from mumu_clue_withdrawal import audit_withdrawal_costs
from mumu_elite_rollout import recorded_top_price
from mumu_market_replay import ranked_amounts

REVIEW_VERSION = 23


def in_rush_purchase_window(row: dict) -> bool:
    return (row.get("phase") == "线索购买" and (bool(row.get("purchase_rush_announced"))
            or "抢拍" in row.get("purchase_seats", {}).values()))


def confirmed_rush_purchases(rows: list[dict]) -> list[dict]:
    submitted = set()
    confirmed = {}
    for row in rows:
        if row.get("phase") != "线索购买":
            continue
        action, turn = row.get("action") or "", row.get("round")
        if in_rush_purchase_window(row):
            note = row.get("model_clue") or {}
            if note.get("status") in ("已提交免费线索", "已提交付费购买"):
                submitted.add((turn, note.get("slot"), note.get("price")))
            elif attempt := re.fullmatch(r"免费选购(?:重试)? R[2-4] 槽位([1-3])", action):
                submitted.add((turn, int(attempt[1]), 0))
        trial = row.get("experiment")
        if not trial or not action.startswith(("免费选购界面已变化", "付费购买界面已变化")):
            continue
        key = turn, trial.get("slot"), trial.get("price")
        if key not in submitted or type(key[2]) is not int or key[2] < 0:
            continue
        confirmed.setdefault(key, {"轮次":turn, "槽位":key[1], "价格":key[2], "到账时点":row.get("seconds"),
                                  "画面":row.get("image"), "线索":(trial.get("visible_result") or {}).get("text"),
                                  "证据":trial.get("evidence")})
    return list(confirmed.values())


def clue_auction_price_changes(rows: list[dict]) -> list[dict]:
    submissions = {}
    changes = {}
    for row in rows:
        note = row.get("model_clue") or {}
        status = note.get("status")
        key = note.get("turn"), note.get("slot"), note.get("price")
        if status == "已提交线索竞价":
            submissions[key] = row
        elif status in ("线索竞价回执金额变化", "线索竞价实际支出高于已核对报价"):
            start = submissions.get(key, {})
            entry = changes.setdefault(key, {"轮次":key[0], "槽位":key[1], "计划报价":key[2],
                                             "提交画面":start.get("image"), "证据":[]})
            if status == "线索竞价回执金额变化":
                card = next((card for card in row.get("clues", ()) if card.get("slot") == key[1]), {})
                amount = next((bid.get("amount") for bid in card.get("visible_bids", ()) if bid.get("seat") == "1P"), None)
                if type(amount) is int:
                    entry["榜上本人报价"] = amount
            else:
                before, after = start.get("this_round_spent"), row.get("this_round_spent")
                if type(before) is int and type(after) is int and after >= before:
                    entry["实际扣款"] = after-before
            entry["证据"].append({"时点":row.get("seconds"), "画面":row.get("image"), "状态":status})
        elif key in changes and status in ("线索报价已被超过", "线索竞价成交已核实", "线索竞价未核实成交"):
            changes[key]["后续状态"] = status
    return list(changes.values())


def unaffordable_final_offer(events: list[dict], terms: dict) -> dict | None:
    step, opening = terms.get("step"), terms.get("opening")
    if type(step) is not int or step <= 0:
        return None
    prices = {}
    for event in events:
        timer, wallet = event.get("timer"), event.get("wallet")
        if (event.get("phase") != "最终拍卖" or type(timer) is not int or not 1 <= timer <= 10
                or type(wallet) is not int or wallet < 0 or type(event.get("seconds")) not in (int,float)):
            continue
        bids = {entry["seat"]:entry.get("amount") for entry in event.get("leaderboard", ())}
        if (set(bids) != {"1P", "2P", "3P", "4P"} or bids["1P"] != 0
                or any(type(price) is not int or price < 0 for price in bids.values())):
            continue
        high = max(bids.values())
        if (event.get("my_bid_panel") or {}).get("highest") != high:
            continue
        quote = high + step if high else opening
        if type(quote) is int and quote > 0:
            prices[event["seconds"]] = quote, wallet
    if len(prices) < 2 or any(quote <= wallet for quote, wallet in prices.values()):
        return None
    earliest = min(prices)
    quote, wallet = prices[earliest]
    return {"首个核实时点":earliest, "当时最低合法报价":quote, "可用余额":wallet,
            "报价窗口已核对画面":len(prices), "最少差额":min(q - w for q, w in prices.values())}


def bid_execution(events: list[dict]) -> dict[tuple[int, int], dict]:
    executions = {}
    decisions = {}
    pending = None
    overtaken_since = None
    for row in events:
        phase = row.get("phase")
        if phase != "最终拍卖":
            if phase == "暂未识别到对局界面":
                overtaken_since = None
                continue
            if phase == "出价过低提示" and pending and (submitted := executions[pending].get("提交")):
                at, sent = row.get("seconds"), submitted["时点"]
                if all(type(value) in (int, float) for value in (at, sent)) and 0 <= at-sent <= 2.5:
                    executions[pending].update(状态="出价过低被拒绝", 拒绝提示={
                        "时点": at, "画面": row.get("image"), "录像帧": row.get("video_frame")})
            pending = None
            overtaken_since = None
            decisions.clear()
            continue
        note = row.get("model_bid") or {}
        status = note.get("status")
        target = note.get("requested") if status == "最低出价实际金额变化" else note.get("target")
        key = note.get("bid_number"), target
        panel = row.get("my_bid_panel") or {}
        ranks = ranked_amounts(row.get("leaderboard", []))
        frame = {"时点":row.get("seconds"), "画面":row.get("image"), "录像帧":row.get("video_frame")}
        if status in ("按平均净收益出价", "提前预填报价") and all(type(value) is int for value in key):
            opportunity = {**frame, "倒计时":row.get("timer")}
            decisions.setdefault(key, opportunity)
            if status == "按平均净收益出价":
                execution = executions.setdefault(key, {"状态":"模型决定出价，未记录点击"})
                execution.setdefault("首次决定", decisions[key])
                execution.setdefault("明确出价决定", opportunity)
        if note.get("prefill_steps") == 2 and all(type(value) is int for value in key):
            if status == "领先预填已点击":
                execution = executions.setdefault(key, {"状态":"领先预填两档，未提交"})
                execution["领先时第二档"] = {"点击":{**frame, "倒计时":row.get("timer"),
                                                       "剩余报价次数":note.get("attempts_before")}}
            elif status == "领先预填已核对" and (prefill := executions.get(key, {}).get("领先时第二档")):
                prefill["核对"] = {**frame, "仍领先":note.get("still_leading"), "剩余报价次数":note.get("attempts_left")}
        if status == "点击前报价复核拦截" and all(type(value) is int for value in key):
            execution = executions.setdefault(key, {"状态":"点击前复核拦截"})
            if "提交" not in execution and "回执" not in execution:
                execution["状态"] = "点击前复核拦截"
            execution.setdefault("点击前拦截", []).append({**frame, "倒计时":row.get("timer"),
                                                        "按键":note.get("button"), "原因":note.get("reason")})
        if status == "已点出价按钮" and all(type(value) is int for value in key):
            execution = executions.setdefault(key, {})
            if key in decisions and "首次决定" not in execution:
                execution["首次决定"] = decisions[key]
            click = {**frame, "按键":note.get("button"), "报价次数":panel.get("attempts_left"), "倒计时":row.get("timer")}
            if note.get("button") in ("确认出价", "最低出价"):
                click["我方报价"] = ranks["1P"] if ranks else None
                execution.update(状态="已提交，回执待核实", 提交=click)
            else:
                execution.setdefault("预填序列", []).append(click)
                execution.update(状态="已预填，确认待核实", 预填=click)
            pending = key
            overtaken_since = None
        if status in ("出价回执已确认", "最低出价实际金额变化", "确认回执金额不符，停止出价") and all(type(value) is int for value in key):
            executions.setdefault(key, {}).update(
                状态="已确认" if status == "出价回执已确认" else "实际成交报价有变动",
                回执={**frame, "实际报价":note.get("accepted", target)})
            execution = executions[key]
            if (status == "出价回执已确认" and (prefill := execution.get("领先时第二档"))
                    and prefill.get("核对") and (submission := execution.get("提交"))
                    and submission["按键"] == "确认出价" and not execution.get("预填序列")
                    and type(submitted_quota := submission["报价次数"]) is int
                    and submitted_quota == prefill["核对"]["剩余报价次数"]):
                prefill["直接确认并收到回执"] = True
            if pending == key:
                pending = None
        if pending is None:
            continue
        execution = executions[pending]
        submitted = execution.get("提交")
        attempts = (submitted or execution["预填"])["报价次数"]
        if (type(attempts) is not int or panel.get("attempts_left") != attempts or ranks is None
                or panel.get("highest") != max(ranks.values()) or ranks["1P"] >= pending[1]):
            overtaken_since = None
            continue
        rival, high = max(((seat, amount) for seat, amount in ranks.items() if seat != "1P"),
                          key=lambda item: item[1])
        if high < pending[1]:
            timer = row.get("timer")
            if (not submitted and type(timer) is int and timer > 0 and panel.get("amount") == pending[1]
                    and panel.get("confirm_label") == "确认出价" and panel.get("confirm_enabled") is True):
                execution.setdefault("预填后首次可见确认", {**frame, "倒计时":timer, "对手最高价":high})
            overtaken_since = None
            continue
        if submitted:
            if (ranks["1P"] != submitted["我方报价"] or panel.get("confirm_label") != "请提高出价"
                    or panel.get("confirm_enabled") or type(frame["时点"]) not in (int, float)):
                overtaken_since = None
                continue
            if overtaken_since is None:
                overtaken_since = frame
                continue
            if frame["时点"]-overtaken_since["时点"] < .12:
                continue
        execution.update(状态="确认后对手抢先报价" if submitted else "预填后对手抢先报价",
                         对手报价={**frame, "席位":rival, "金额":high, "我方报价":ranks["1P"], "剩余报价次数":attempts})
        if submitted:
            execution["对手报价"]["首次读到"] = overtaken_since
        pending = None
    return executions


def verified_execution_times(folders: list[Path], match_ids: set[str]) -> list[dict]:
    samples = []
    for folder in folders:
        for path in sorted(folder.glob("*/events.jsonl")):
            identity = f"{folder.name}/{path.parent.name}"
            if identity not in match_ids:
                continue
            for (_, quote), execution in bid_execution(read_journal(path)).items():
                if (execution["状态"] != "已确认" or execution["回执"]["实际报价"] != quote
                        or "明确出价决定" not in execution or "提交" not in execution):
                    continue
                first, decided, sent, receipt = (execution[key]["时点"]
                                               for key in ("首次决定", "明确出价决定", "提交", "回执"))
                if (any(type(when) not in (int, float) for when in (first, decided, sent, receipt))
                        or not (first <= decided <= sent <= decided+8 and sent <= receipt <= sent+4)):
                    continue
                prefill = execution.get("预填序列", ())
                before_decision = sum(click["时点"] < decided for click in prefill)
                after_decision = len(prefill)-before_decision
                button = execution["提交"]["按键"]
                samples.append({"对局":identity, "报价":quote, "提交按键":button, "预填次数":len(prefill),
                                "决定前预填次数":before_decision, "决定后调价次数":after_decision,
                                "路径":"预填后提交" if after_decision else "直接提交",
                                "决定时倒计时":execution["首次决定"]["倒计时"],
                                "明确出价时倒计时":execution["明确出价决定"]["倒计时"],
                                "首个决策到确认用时":round(sent-first, 2),
                                "明确决定到提交用时":round(sent-decided, 2),
                                "确认到回执":round(receipt-sent, 2)})
    return samples


def save(path: Path, data: dict) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def remaining_free_choices(events: list[dict], decisions: list[dict]) -> dict | None:
    waits = [row for row in decisions if (row.get("phase") == "线索购买" and row.get("round") == 4
             and row.get("choice") == 0 and (row.get("free_left") or 0) > 0
             and any(key != "0" and price == 0 for key, price in row.get("eligible", {}).items()))]
    if not waits:
        return None
    memory = RecordedClues()
    index = 0
    candidates = {}
    for wait in waits:
        while index < len(events) and events[index]["seconds"] < wait["seconds"]:
            event = events[index]
            if "tab" not in event and not event.get("model_clue"):
                memory.observe(event)
            index += 1
        known = [ClueAnswer(scope=scope, metric=metric, number=value)
                 for scope, metric, value in memory.confirmed_numbers()]
        for card in wait.get("menu", []):
            action = str(card["action"])
            if card["price"] != 0 or wait["eligible"].get(action) != 0:
                continue
            text = card["text"]
            rule = ClueRule.read(effect(text))
            priority = late_clue_priority(rule, known) if rule else 0
            candidates[text] = max(priority, candidates.get(text, 0))
    return {"首次等待": waits[0]["seconds"], "末次等待": waits[-1]["seconds"], "当时剩余免费名额": waits[-1]["free_left"],
            "免费候选": [{"线索": text, "补充估值优先级": rank} for text, rank in candidates.items()]}


def settlement_ledger(settlement: dict, summary: dict, charges: dict | None, start: dict) -> dict:
    entry = (summary.get("lobby_bankroll_start") or {}).get("shown_entry_fee")
    if type(entry) is not int or entry < 0:
        entry = start.get("profit_entry_fee")
    spending = (charges or {}).get("displayed_total")
    winner_net, actual = (settlement.get(key) for key in ("winner_net", "my_delta"))
    own_won = settlement.get("own_won")
    compensation = max(0, -winner_net)//4 if own_won is False and type(winner_net) is int else None
    checked = None
    if own_won is True and type(winner_net) is int:
        checked = winner_net
    elif compensation is not None and type(entry) is int and entry >= 0 and type(spending) is int and spending >= 0:
        checked = compensation-entry-spending
    return {"入场费":entry, "线索与抢拍实付":spending, "按成交差额计算的补偿":compensation,
            "按账目复算净收益":checked, "结算与复算差额":actual-checked if type(actual) is int and checked is not None else None}


def verified_rival_final_bid(standings: list[dict], settlement: dict, terms: dict) -> int | None:
    amounts = ranked_amounts(standings)
    opening, step = terms.get("opening"), terms.get("step")
    if amounts is None or not all(type(value) is int and value > 0 for value in (opening, step)):
        return None
    if settlement.get("outcome") == "无人问津":
        return 0 if not any(amounts.values()) else None
    summary = {"settlement": settlement, "last_visible_final_ranking": standings}
    if not recorded_top_price(summary, opening=opening, step=step):
        return None
    rival = max(amounts[seat] for seat in ("2P", "3P", "4P"))
    if settlement.get("own_won") is True and amounts["1P"] <= rival:
        return None
    if settlement.get("own_won") is False and rival <= amounts["1P"]:
        return None
    return rival


def review(folder: Path, result: dict, start: dict, catalog: dict | None = None) -> dict:
    name = result["folder"]
    original = folder / name
    recovery = result.get("recovery_folder")
    summary = saved_summary(original)
    tail = saved_summary(folder / recovery) if recovery else {}
    segments = [list(with_recovered_auction_receipts(read_journal(original / "events.jsonl")))]
    if recovery:
        segments.append(list(with_recovered_auction_receipts(read_journal(folder / recovery / "events.jsonl"))))
    late_choices = [choice for segment, info in zip(segments, (summary, tail))
                    if (choice := remaining_free_choices(segment, info.get("clue_decisions", []))) is not None]
    events = [row for segment in segments for row in segment]
    settlement = result["settlement"]
    box = settlement.get("box_value")
    screenshot = result.get("settlement_screenshot") or summary.get("settlement_frame")
    screenshot = (original / Path(screenshot).name).resolve() if screenshot else None
    if screenshot is not None and not screenshot.is_file() and recovery:
        screenshot = (folder / recovery / screenshot.name).resolve()
    terms = tail.get("final_bid_terms") or summary.get("final_bid_terms") or {}
    standings = tail.get("last_visible_final_ranking") or summary.get("last_visible_final_ranking") or []
    rival_final = verified_rival_final_bid(standings, settlement, terms)
    forecasts = []
    cap_blocks = []
    findings = []
    if summary.get("recording_enabled") is not False and not (summary.get("recording_verification") or {}).get("readable"):
        findings.append("原局录像需要核验")
    if screenshot is None or not screenshot.is_file():
        findings.append("结算截图缺失")
    if type(settlement.get("my_delta")) is not int:
        findings.append("净收益待核验")
    if recovery:
        findings.append("本局经过恢复，核对中断位置")
    actions = [note for source in (summary, tail) for note in source.get("model_bids", ())]
    receipts = [note for note in actions if note.get("status") == "出价回执已确认"]
    accepted = {(note.get("bid_number"), note.get("target")) for note in receipts}
    execution_audit = []
    numbered_events = []
    reference_shadows = {}
    for segment in segments:
        executions = bid_execution(segment)
        execution_audit.extend({"报价次序":number, "计划报价":target, **execution}
                               for (number, target), execution in executions.items())
        numbered_events.extend((row, executions) for row in segment)
    for row, executions in numbered_events:
        note = row.get("model_bid") or {}
        if note.get("status") == "达到场次阶段报价上限":
            cap_blocks.append({"时点":row.get("seconds"), "计时":row.get("timer"), "最低可报":note.get("target"),
                               "阶段上限":note.get("cap"), "画面":row.get("image")})
        forecast = note.get("box_price_distribution")
        if not forecast:
            continue
        band = row.get("estimate")
        all_in = note.get("if_won_total_cost")
        if_won = box - all_in if type(box) is int and type(all_in) is int else None
        target = note.get("target")
        key = note.get("bid_number"), target
        was_accepted = key in accepted
        samples = note.get("box_price_samples") or ()
        view = {
            "时点": row.get("seconds"), "计时": row.get("timer"), "动作": note["status"],
            "当时报价": target, "参考估值": band, "估值": forecast,
            "中标亏损概率": note.get("if_won_loss_probability"),
            "中标最差一成平均净额":note.get("if_won_worst_decile_mean_net"),
            "原始估值样本数":len(samples),
            "报价已核实": was_accepted, "若以该价中标净收益": if_won,
        }
        if rival_final is not None and type(target) is int:
            beyond_rival = rival_final + terms["step"] if rival_final else terms["opening"]
            view["实录对手终拍最高报价"] = rival_final
            view["当时报价高于对手实录末价"] = target > rival_final
            if if_won is not None and target <= rival_final:
                view["按超过对手实录末价一档中标的净收益"] = if_won - (beyond_rival - target)
        if samples:
            low, high = min(samples), max(samples)
            view["原始估值样本范围"] = [round(low), round(high)]
            if type(box) is int:
                view["结算盒值低于全部估值样本"] = box < low
                if was_accepted and box < low:
                    findings.append("已确认出价的实际盒值低于全部估值样本")
        if execution := executions.get(key):
            view["执行结果"] = execution["状态"]
        if shadow := note.get("reference_cap_shadow"):
            raw_wait = note["status"] in ("首笔中标亏损概率过高，等待", "跟价亏损概率过高，等待", "终拍尾部亏损超限，等待")
            reference_shadows.setdefault(key, {**view, "画面":row.get("image"), "候选":shadow,
                                               "候选风险放行但现场风险拦截":raw_wait and shadow["risk_would_allow"]})
        forecasts.append(view)
        if forecast["samples"] > 1 and forecast["p10"] == forecast["p90"]:
            findings.append("多样本估值分位数重合")
        if band and type(box) is int and box > band[1]:
            findings.append("结算总值超过当时游戏参考区间上界")
        if if_won is not None and if_won > 0 and "亏损概率过高" in note["status"]:
            if view.get("当时报价高于对手实录末价") is False:
                findings.append("风控拒绝的低价若中标有盈利，但同局对手末价已达到或超过该价")
            else:
                findings.append("风险模型放弃了事后有价差的报价，核对估值与对手跟价")
        if was_accepted and if_won is not None and if_won < 0:
            findings.append("有已提交报价若中标会亏，核对风险概率与对手是否可能跟拍")
    aborted = [note for note in actions if note.get("status") in (
        "离开出价界面时尚未核实回执", "出价被拒绝", "最低出价实际金额变化", "确认回执金额不符，停止出价",
        "领先预填时成交记录异常，停止出价", "停止提交出价")]
    if aborted:
        findings.append("报价中断或金额变化，核对最后确认帧")
    if any(execution["状态"] == "模型决定出价，未记录点击" for execution in execution_audit):
        findings.append("模型决定出价但未记录按键，核对对应倒计时和按钮画面")
    bid_blocks = [{**row["model_bid"], "seconds":row.get("seconds"), "timer":row.get("timer"),
                   "image":row.get("image"), "video_frame":row.get("video_frame")}
                  for row in events if (row.get("model_bid") or {}).get("status") == "点击前报价复核拦截"]
    lead_prefills = [{**row["model_bid"], "seconds":row.get("seconds"), "timer":row.get("timer"),
                      "image":row.get("image"), "video_frame":row.get("video_frame")}
                     for row in events if (row.get("model_bid") or {}).get("status") in ("领先预填已点击", "领先预填已核对")]
    choices = [note for source in (summary, tail) for note in source.get("clue_decisions", ())]
    purchases = [row for row in events if row.get("phase") == "线索购买"]
    rush_buy = [row for row in purchases if in_rush_purchase_window(row)]
    rush_receipts = [receipt for segment in segments for receipt in confirmed_rush_purchases(segment)]
    proceeds = [{"轮次":row.get("round"),"时点":row.get("seconds"),"计时":row.get("timer"),
                 "操作":row.get("action"),"可见席位":row.get("purchase_seats")}
                for row in purchases if "继续" in (row.get("action") or "")]
    ready_turns = set()
    after_continue = []
    for row in purchases:
        turn, action = row.get("round"), row.get("action") or ""
        if action == "点击 继续":
            ready_turns.add(turn)
        elif action == "暂未看到响应 继续":
            ready_turns.discard(turn)
        elif turn in ready_turns and (action in ("已提交免费线索", "已提交付费购买")
                                     or action.startswith(("免费选购 R", "免费选购重试 R"))):
            after_continue.append({"时点":row.get("seconds"), "轮次":turn, "操作":action, "画面":row.get("image")})
    if after_continue:
        findings.append("点继续之后仍提交选购，核对点击先后与实际回执")
    unparsed = {}
    for source in (summary, tail):
        for clue in source.get("unparsed_clues", ()):
            text = clue.get("text") if isinstance(clue, dict) else clue
            if isinstance(text, str) and text:
                unparsed.setdefault(text, clue)
    if unparsed:
        findings.append("出现待解释线索")
    metrics = [check for source in (summary, tail) for check in source.get("clue_metric_checks", ())]
    archived_awards = any((event.get("auction_award") or {}).get("source") == "录像补核" for event in events)
    if type(box) is int and (archived_awards or not any((source.get("clue_catalog_audit") or 0) >= 2 for source in (summary, tail))):
        layout = tail.get("settlement_layout") or summary.get("settlement_layout") or {}
        metrics = [check for segment in segments for check in numeric_checks(segment, box, layout, catalog)]
    if any(check["状态"] in ("同局读数不一致", "与独立结算不符", "超出结算上界") for check in metrics):
        findings.append("数值线索与结算不符，核对读数或单位")
    if any((check.get("图鉴核对") or {}).get("状态") in ("图鉴约束下不匹配", "部分品类可见时超出价格界限")
           for check in metrics):
        findings.append("分组读数和图鉴价格无法同时满足结算总价")
    budget_limit = unaffordable_final_offer(events, terms) if not forecasts else None
    if not forecasts and not cap_blocks and budget_limit is None:
        findings.append("未记录最终报价前的估值，核对无报价原因")
    price_receipt = tail.get("clue_cost_receipt") or summary.get("clue_cost_receipt")
    model_release = start.get("royal_rollout") or start.get("elite_rollout")
    clue_orders = [note for source in (summary, tail) for note in source.get("model_clues", ())]
    clue_price_changes = [change for segment in segments for change in clue_auction_price_changes(segment)]
    if clue_price_changes:
        findings.append("线索竞价提交金额发生变化，按榜上报价及实际扣款复核")
    shadow_clues = [row for source in (summary, tail) for row in source.get("clue_withdrawal_review", ())]
    withdrawal_review = (audit_withdrawal_costs(shadow_clues, clue_orders)
                         if shadow_clues or (model_release or {}).get("clue_withdrawal_review_model") else None)
    ledger = settlement_ledger(settlement, summary, price_receipt, start)
    if ledger["结算与复算差额"]:
        findings.append("结算与按已记录费用及补偿的复算不一致")
    # An actual loss below the forecast's lower decile is stronger evidence than a hypothetical bid.
    actual = next((quote for quote in reversed(forecasts) if quote["报价已核实"]), None)
    step = terms.get("step")
    large_loss = (settlement.get("own_won") is True and type(box) is int and type(step) is int and step > 0
                  and type(net := settlement.get("my_delta")) is int and net <= -step and actual is not None
                  and type(p10 := actual["估值"].get("p10")) is int and box < p10)
    if large_loss:
        findings.append("实际中标亏损至少一档，盒值低于报价前最低一成分位")
    return {
        "复盘版本": REVIEW_VERSION, "对局": name, "结算时间": result["time"],
        "场次":result.get("room"),
        "实盘累计": (result.get("goal_net") or {}).get("confirmed_rounds"),
        "角色": result.get("character"), "结算": settlement, "净收益来源": result.get("net_source"),
        "收支对账":ledger,
        "录像": summary.get("recording"), "恢复录像": tail.get("recording"),
        "结算截图": str(screenshot) if screenshot else None,
        "余额":(result.get("lobby_bankroll") or {}).get("wallet"), "终拍规则":terms,
        "模型发布": model_release, "最终报价": forecasts,
        "参考估值压平对照": list(reference_shadows.values()),
        "训练信号": "低估中标亏损尾部" if large_loss else None,
        "报价前已核实余额限制":budget_limit,
        "达到阶段报价上限":cap_blocks,
        "报价回执": receipts, "报价执行核对":execution_audit,
        "报价异常": aborted, "点击前报价复核拦截":bid_blocks, "领先预填":lead_prefills,
        "最终榜": standings, "实录对手终拍最高报价": rival_final,
        "线索费用": price_receipt,
        "免费选购确认": sum(trial.get("price") == 0 for source in (summary, tail) for trial in source.get("clue_trials", ())),
        "第四轮有免费线索时的等待": late_choices,
        "选购阶段继续": proceeds,
        "继续后仍提交选购": after_continue,
        "抢拍": [rush for source in (summary, tail) for rush in source.get("rushes", ())],
        "抢拍后购买画面数": len({(row.get("round"), row.get("seconds")) for row in rush_buy}),
        "抢拍后已确认选购": rush_receipts,
        "抢拍后线索决策": [note for note in choices if note.get("rusher") or note.get("rush_announced")],
        "线索操作": clue_orders, "线索竞价金额变化": clue_price_changes, "线索停止建议核对": withdrawal_review,
        "未解线索": list(unparsed.values()),
        "线索动画补读": [fragment for source in (summary, tail) for fragment in source.get("recovered_clue_fragments", ())],
        "线索数值复核":metrics, "待复核": list(dict.fromkeys(findings)),
    }


def run(directory: Path, *, watch: bool, followups: tuple[tuple[Path, Path], ...] = (),
        grade_forecast: tuple[Path, Path] | None = None, continuous: bool = False) -> None:
    from mumu_elite_forecast_review import followup_trial, grade_forecast_trial

    marker = json.loads((directory / "开始.json").read_text(encoding="utf-8-sig"))
    journal = Path(marker["journal"])
    catalog = read_catalog(CATALOG_PATH)
    pending = {snapshot:(report, json.loads(snapshot.read_text(encoding="utf-8")).get("场次", "富豪场"), followup_trial)
               for snapshot,report in followups}
    if grade_forecast:
        snapshot, report = grade_forecast
        pending[snapshot] = report, "新贵场", grade_forecast_trial
    last_checked, retry_at = {}, {}
    target = None if continuous else marker["target"]
    while True:
        rows = read_journal(journal)
        begins = {row["folder"]: row for row in rows if row["event"] == "开始一局"}
        completed = {row["folder"]: row for row in rows if row["event"] == "完成一局"}
        after = completed[marker["after_folder"]]
        room_matches = [row for row in completed.values() if row["count"] > after["count"] and row.get("room") == marker["room"]]
        matches = room_matches[:target]
        statuses = []
        for index, row in enumerate(matches, 1):
            match = row["folder"]
            path = directory / f"第{index:02d}局-{match}.json"
            data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            start = begins.get(match, {})
            release = start.get("royal_rollout") or start.get("elite_rollout") or {}
            needs_shadow = release.get("clue_withdrawal_review_model") and "线索停止建议核对" not in data
            if data.get("复盘版本") != REVIEW_VERSION or needs_shadow:
                data = {**data, f"{marker['room']}复盘局次": index,
                        **review(journal.parent, row, start, catalog)}
                save(path, data)
                count = str(index) if target is None else f"{index}/{target}"
                print(f"复盘 {count} {match} {data['待复核']}", flush=True)
            receipts = data["抢拍后已确认选购"]
            waits = data["第四轮有免费线索时的等待"]
            shadow = data.get("线索停止建议核对")
            reference_shadows = data.get("参考估值压平对照", ())
            newly_allowed = [item for item in reference_shadows if item["候选风险放行但现场风险拦截"]]
            statuses.append({"局次": index, "文件": path.name, "对局":match, "净收益": data["结算"].get("my_delta"),
                             "模型SHA256":(data.get("模型发布") or {}).get("trained_model"), "训练信号":data.get("训练信号"),
                             "抢拍后免费线索":sum(receipt["价格"] == 0 for receipt in receipts),
                             "抢拍后付费线索":sum(receipt["价格"] > 0 for receipt in receipts),
                             "末轮面对免费候选仍等待": bool(waits),
                             "末轮有可补充估值的免费候选": any(card["补充估值优先级"] > 0
                                  for wait in waits for card in wait["免费候选"]),
                             "参考估值压平候选已评分":len(reference_shadows),
                             "参考估值候选新增风险放行":len(newly_allowed),
                             "参考估值候选新增放行若中标会亏":sum(type(net := item.get("若以该价中标净收益")) is int and net < 0
                                                                     for item in newly_allowed),
                             "线索竞价金额变化笔数":len(data["线索竞价金额变化"]),
                             **({"线索停止候选已评分":shadow["已评分的继续报价"],
                                 "线索停止建议与实际提交分歧":shadow["建议停止但实盘已提交"],
                                 "线索停止建议后已核实同槽支出":shadow["建议停止后实际支出"]} if shadow is not None else {}),
                             "待复核": data["待复核"]})
        nets = [result["净收益"] for result in statuses if type(result["净收益"]) is int]
        status = {"起点": after["folder"], "场次":marker["room"], "目标": target, "已逐局复盘": len(statuses),
                  "累计已核实净收益":sum(nets), "已核实净收益局数":len(nets),
                  "抢拍后已确认免费线索":sum(result["抢拍后免费线索"] for result in statuses),
                  "抢拍后已确认付费线索":sum(result["抢拍后付费线索"] for result in statuses),
                  "末轮面对免费候选仍等待的局数": sum(result["末轮面对免费候选仍等待"] for result in statuses),
                  "等待时有可补充估值的免费候选的局数": sum(result["末轮有可补充估值的免费候选"] for result in statuses),
                  "已载入线索停止候选的对局":sum("线索停止候选已评分" in result for result in statuses),
                  "线索停止候选累计评分":sum(result.get("线索停止候选已评分",0) for result in statuses),
                  "线索停止建议与实际提交分歧":sum(result.get("线索停止建议与实际提交分歧",0) for result in statuses),
                  "线索停止建议后已核实同槽支出":sum(result.get("线索停止建议后已核实同槽支出",0) for result in statuses),
                  "参考估值压平候选累计评分":sum(result["参考估值压平候选已评分"] for result in statuses),
                  "参考估值候选新增风险放行":sum(result["参考估值候选新增风险放行"] for result in statuses),
                  "参考估值候选新增放行若中标会亏":sum(result["参考估值候选新增放行若中标会亏"] for result in statuses),
                  "线索竞价金额变化笔数":sum(result["线索竞价金额变化笔数"] for result in statuses),
                  "对局": statuses}
        progress = directory / "进度.json"
        if not progress.is_file() or status != json.loads(progress.read_text(encoding="utf-8")):
            save(progress, status)
        for snapshot, (report, room, evaluate) in tuple(pending.items()):
            finished = sum(row.get("room") == room for row in completed.values())
            if finished == last_checked.get(snapshot) or monotonic() < retry_at.get(snapshot, 0.):
                continue
            label = "分品质估值" if evaluate is grade_forecast_trial else "跟价"
            try:
                result = evaluate(journal.parent, snapshot)
                save(report, result)
            except (OSError, ValueError, KeyError) as error:
                print(f"{room}{label}前瞻复核暂未更新 {error}", flush=True)
                retry_at[snapshot] = monotonic()+30
            else:
                scores = result if evaluate is grade_forecast_trial else result["结果"]
                checked = scores["原始报价可核实"] if evaluate is grade_forecast_trial else scores["已核实盘面"]
                print(f"{room}{label}前瞻复核 {checked}/{scores['目标盘面']} 个独立盘面", flush=True)
                if checked >= scores["目标盘面"]:
                    del pending[snapshot]
                last_checked[snapshot] = finished
        goal_reached = continuous and any((row.get("goal_net") or {}).get("target_reached") is True for row in completed.values())
        if not watch or goal_reached or len(statuses) == target and not pending:
            return
        sleep(4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--continuous", action="store_true", help="继续逐局复盘，累计硬币达标后停止监看")
    parser.add_argument("--followup-snapshot", type=Path, action="append", default=[], help="冻结的跟价验证样本")
    parser.add_argument("--followup-report", type=Path, action="append", default=[], help="每次对应场次结算后更新的跟价验证报告")
    parser.add_argument("--grade-forecast", type=Path, nargs=2, metavar=("SNAPSHOT", "REPORT"),
                        help="新贵场冻结的分品质估值方案和逐局更新的验证报告")
    args = parser.parse_args()
    if len(args.followup_snapshot) != len(args.followup_report):
        parser.error("每个跟价快照都需要一个输出文件")
    paths = [path.resolve() for path in (*args.followup_snapshot, *args.followup_report, *(args.grade_forecast or ()))]
    if len(paths) != len(set(paths)):
        parser.error("验证快照与报告须使用独立文件")
    with process_lock(args.directory/"review.lock", "此批次已有逐局复盘进程"):
        run(args.directory, watch=args.watch, followups=tuple(zip(args.followup_snapshot, args.followup_report, strict=True)),
            grade_forecast=tuple(args.grade_forecast) if args.grade_forecast else None, continuous=args.continuous)
