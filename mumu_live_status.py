"""Summarize verified settlements and the latest follow-up bid trial."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date, datetime
import json
from pathlib import Path
from statistics import fmean, median

from mumu_auction import BID_STEP, ROUND_NEVER_STARTED_EVENTS
from mumu_daily_reward import PAUSE_TIME, REFRESH_GRACE, RESUME_TIME, REWARD_TIME
from mumu_live_batch import (
    AUTOPLAY_RECORDS, AUTOPLAY_STATS, COIN_TARGET,
    goal_totals, prior_net, read_journal, recovery_balances, saved_summary,
)
from mumu_room_trial import ELITE, ROOM_TRIAL_EVENT, ROOM_TRIAL_FIELD, ROYAL, RoomProfitTrial, preferred_profit_room


REVIEW_INTERVAL = 50
GEMINI_REVIEW_INTERVAL = 30


def bid_report(notes: list[dict], *, complete: bool) -> dict:
    first = next((i for i, note in enumerate(notes)
                  if note.get("status") == "出价回执已确认" and note.get("bid_number") == 1), None)
    later = notes[first+1:] if first is not None else []
    clicks = [note for note in later if note.get("status") == "已点出价按钮" and note.get("bid_number") == 2]
    confirmations = [note for note in clicks if note.get("button") == "确认出价"]
    receipts = [note for note in later if note.get("status") == "出价回执已确认" and note.get("bid_number") == 2]
    if receipts:
        state = "第二笔已核实"
    elif confirmations:
        state = "第二笔未核实回执" if complete else "第二笔等待回执"
    elif clicks:
        state = "已点击预填"
    elif any(note.get("first_button") for note in later if note.get("bid_number") == 2):
        state = "已计算第二笔"
    elif first is not None:
        state = "只核实首笔"
    else:
        state = "首笔未核实"
    return {"status": state, "first_receipt": notes[first] if first is not None else None,
            "follow_up_clicks": clicks, "follow_up_receipts": receipts,
            "follow_up_interruptions": [note for note in later
                                        if note.get("status") in ("停止提交出价", "按最新最高价重新预填",
                                                                  "离开出价界面时尚未核实回执", "出价被拒绝")]}


def verified_total(settlements: list[dict]) -> dict:
    amounts = [item["my_delta"] for item in settlements if type(item.get("my_delta")) is int]
    total = sum(amounts)
    return {"completed": len(settlements), "net_verified": len(amounts), "net_coins": total,
            "target_reached": len(amounts) == len(settlements) and total >= COIN_TARGET}


def follow_up_evidence(events: list[dict], trial: dict) -> list[dict]:
    """Check the saved quote, confirmation frame and seat's receipt independently."""
    checks = []
    plan = {}
    for event in events:
        note = event.get("model_bid") or {}
        if note.get("bid_number") != 2:
            continue
        panel = event.get("my_bid_panel") or {}
        target = note.get("target")
        if note.get("status") == "模型出价建议" and type(target) is int:
            plan[target] = note
        if note.get("status") == "已点出价按钮" and note.get("button") == "确认出价":
            highest, seconds = panel.get("highest"), event.get("timer")
            window = trial.get("confirm_seconds")
            reserve = trial.get("reserve")
            estimate, fees = (plan.get(target, {}).get(key) for key in ("estimate", "fees"))
            cap = estimate-fees-reserve if all(type(value) is int for value in (estimate, fees, reserve)) else None
            checks.append({"target": target, "highest": highest, "seconds": seconds, "value_cap": cap,
                           "attempts_before": panel.get("attempts_left"), "confirmation_frame": event.get("image"),
                           "minimum_price": (target == highest+BID_STEP if trial.get("minimum_only")
                                             and type(highest) is int and type(target) is int else None),
                           "clock_ok": (0 < seconds <= window if type(seconds) is int and type(window) is int else None),
                           "within_cap": target <= cap if type(target) is int and cap is not None else None,
                           "amount_ok": panel.get("amount") == target if type(target) is int else None,
                           "confirmation_enabled": panel.get("confirm_enabled"), "receipt_ok": None})
        if note.get("status") == "出价回执已确认":
            sent = next((row for row in reversed(checks) if row["target"] == target and "receipt_frame" not in row), None)
            if sent is None:
                continue
            own = next((row.get("amount") for row in event.get("leaderboard") or () if row.get("seat") == "1P"), None)
            before, after = sent["attempts_before"], panel.get("attempts_left")
            sent.update(receipt_frame=event.get("image"), own_price=own, attempts_after=after,
                        receipt_ok=(own == target and type(before) is int and type(after) is int and before-after == 1))
    return checks


def first_offer_trial_status(folder: Path, journal: list[dict], settlements: dict, trial_id: str | None) -> dict | None:
    start = next((row for row in reversed(journal) if row["event"] == "开始末秒首笔试测"
                  and (trial_id is None or row.get("run_id") == trial_id)), None)
    if start is None:
        return None
    run_id = start["run_id"]
    end = next((row for row in reversed(journal) if row["event"] == "结束末秒首笔试测" and row.get("run_id") == run_id),None)
    matches = []
    cohorts = {arm:[] for arm in start["arms"]}
    by_pair: dict[int, dict[str, int]] = {}
    for row in journal:
        group = row.get("first_offer_trial") or {}
        if row["event"] != "完成一局" or group.get("run_id") != run_id or row["folder"] not in settlements:
            continue
        name, arm = row["folder"], group["arm"]
        events = read_journal(folder/name/"events.jsonl")
        event_notes = [(event,event.get("model_bid") or {}) for event in events]
        taps = [(event,note) for event,note in event_notes if note.get("status") == "已点出价按钮"]
        confirmations = []
        for event,note in taps:
            if note.get("button") != "确认出价":
                continue
            target, seconds = note.get("target"), event.get("timer")
            panel = event.get("my_bid_panel") or {}
            highest = panel.get("highest")
            receipt = next((after for after,info in event_notes if info.get("status") == "出价回执已确认"
                            and info.get("target") == target and after["seconds"] > event["seconds"]),None)
            confirmations.append({"target":target,"highest":highest,"seconds":seconds,"frame":event.get("image"),
                                  "matches_amount":target is not None and panel.get("amount") == target,
                                  "lowest_when_known":target == highest+BID_STEP if type(highest) is int and highest > 0 else None,
                                  "clock_ok":0 < seconds <= start["confirm_seconds"]
                                  if arm == "末秒首笔" and type(seconds) is int else None,
                                  "receipt_frame":receipt.get("image") if receipt else None})
        prefill = [(event.get("timer"),note.get("target")) for event,note in taps if note.get("button") != "确认出价"]
        stops = [{"reason":note.get("reason"),"seconds":event.get("timer"),"frame":event.get("image"),
                  "target":note.get("target")} for event,note in event_notes if note.get("status") == "停止提交出价"]
        settlement = settlements[name]
        cohorts[arm].append(settlement)
        net = settlement.get("my_delta")
        if type(net) is int:
            by_pair.setdefault((group["slot"]+1)//2,{})[arm] = net
        matches.append({"count":row["count"],"folder":name,**group,"net":settlement.get("my_delta"),"prefill":prefill,
                        "confirmations":confirmations,"stops":stops,
                        "recording":saved_summary(folder/name).get("recording")})
    pairs = [{"pair":index,"late_minus_control":values["末秒首笔"]-values["现行首笔"]}
             for index,values in sorted(by_pair.items()) if set(values) == {"末秒首笔", "现行首笔"}]
    return {"start":start,"end":end,"groups":{arm:verified_total(rows) for arm,rows in cohorts.items()},"matches":matches,
            "verified_pairs":pairs,"paired_mean_net_delta":round(fmean(pair["late_minus_control"] for pair in pairs),2)
            if pairs else None}


def verify_first_offer_frames(folder: Path, trial: dict) -> None:
    """Re-read the stored stills with CPU OCR, without using the event amounts as input."""
    import cv2
    import numpy as np
    from mumu_auction import FinalClock, ScreenReader
    from mumu_clue_observer import FINAL_ROWS, visible_seat

    reader = ScreenReader(use_gpu=False)

    def read(path: Path) -> dict | None:
        if not path.is_file():
            return None
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            return None
        panel, ranks = reader.read_final(image, FINAL_ROWS)
        own = next((ranks[y] for y in FINAL_ROWS if visible_seat(image, 1170, y) == "1P"), None)
        return {"seconds":FinalClock().read(image, reader),"amount":panel.amount,"highest":panel.highest,
                "enabled":panel.confirm_enabled,"attempts":panel.attempts_left,"own":own}

    for match in trial["matches"]:
        for confirmation in match["confirmations"]:
            base = folder / match["folder"]
            before, after = (read(base / frame) if (frame := confirmation[field]) else None
                             for field in ("frame", "receipt_frame"))
            confirmation.update(click_still=before, receipt_still=after, still_receipt_verified=None)
            if before and after and None not in (before["amount"], before["attempts"], after["own"], after["attempts"]):
                confirmation["still_receipt_verified"] = (before["enabled"] and before["amount"] == confirmation["target"]
                                                           and after["own"] == before["amount"]
                                                           and after["attempts"] == before["attempts"]-1)


def room_profit_status(folder: Path, journal: list[dict], trial_id: str | None = None) -> dict | None:
    launch = next((row for row in reversed(journal) if row["event"] == ROOM_TRIAL_EVENT
                   and (trial_id is None or row["trial_id"] == trial_id)), None)
    if launch is None:
        return None
    trial_id = launch["trial_id"]
    trial = RoomProfitTrial.restore(trial_id, launch["wallet_band"][0], journal)
    starts = {row["folder"]: row for row in journal if row["event"] == "开始一局"}
    played = {}
    for row in journal:
        assignment = row.get(ROOM_TRIAL_FIELD) or {}
        if row["event"] != "完成一局" or assignment.get("id") != trial_id or assignment["slot"] not in trial.completed:
            continue
        name = row["folder"]
        start = starts[name]
        seconds = (datetime.fromisoformat(row.get("original_finished_at") or row["time"])
                   - datetime.fromisoformat(start["time"])).total_seconds()
        if seconds <= 0:
            continue
        rollout = start.get("royal_rollout") or start.get("elite_rollout") or {}
        summary = saved_summary(folder / name)
        recordings = [summary]
        if continuation := row.get("recovery_folder"):
            recordings.append(saved_summary(folder / continuation))
        receipt = row["settlement"]
        played.setdefault(assignment["slot"], {**assignment, "folder": name, "seconds": seconds,
                          "wallet": start.get("wallet"), "profit": row["observed_wallet_delta"],
                          "character": row.get("character"), "model": rollout.get("trained_model") or start.get("clue_model"),
                          "policy_version": start.get("room_trial_policy_version"),
                          "won": receipt.get("own_won"), "start_time": start["time"],
                          "end_time": row.get("original_finished_at") or row["time"],
                          "video_verified": all((video.get("recording_verification") or {}).get("readable") is True
                                                for video in recordings)})

    def rate(rows: list[dict]) -> dict:
        profit = sum(row["profit"] for row in rows)
        seconds = sum(row["seconds"] for row in rows)
        return {"rounds": len(rows), "profit": profit, "hours": round(seconds / 3600, 3),
                "profit_per_hour": round(3600 * profit / seconds) if seconds else None}

    def both_rooms(rows: list[dict]) -> dict:
        return {room: rate([row for row in rows if row["room"] == room]) for room in (ELITE, ROYAL)}

    groups = defaultdict(list)
    for match in played.values():
        groups[match["block"]].append(match)
    blocks = []
    for index, matches in sorted(groups.items()):
        if (len(matches) != 4 or not all(match["video_verified"] and match["character"] and match["model"]
                                        for match in matches)):
            continue
        roles = {match["character"] for match in matches}
        policy_versions = {match["policy_version"] for match in matches}
        models = {room: {match["model"] for match in matches if match["room"] == room} for room in (ELITE, ROYAL)}
        opened = [datetime.fromisoformat(match["start_time"]) for match in matches]
        closed = [datetime.fromisoformat(match["end_time"]) for match in matches]
        wall_seconds = (max(closed) - min(opened)).total_seconds()
        if (len(roles) != 1 or len(policy_versions) != 1 or wall_seconds > 1800
                or any(len(versions) != 1 for versions in models.values())):
            continue
        levels = both_rooms(matches)
        blocks.append({"block": index, "wall_seconds": wall_seconds, "rooms": levels, "character": next(iter(roles)),
                       "policy_version": next(iter(policy_versions)),
                       "models": {room: next(iter(versions)) for room, versions in models.items()},
                       "elite_minus_royal_per_hour":
                       levels[ELITE]["profit_per_hour"] - levels[ROYAL]["profit_per_hour"]})
    result = {"id": trial_id, "series": launch.get("room_profit_series"), "cycle": trial.cycle,
              "assigned_priority": launch.get("preferred_room"), "source_trial": launch.get("evidence_trial"),
              "wallet_band": launch["wallet_band"], "planned_rounds": launch["rounds"], "room_order": trial.order,
              "verified_settlements": len(trial.completed), "rooms": both_rooms(list(played.values())),
              "paired_blocks": blocks, "matches": [played[key] for key in sorted(played)]}
    return {**result, "preferred_for_next_cycle": preferred_profit_room(result)}


def batch_status(folder: Path, trial_id: str | None = None, *, goal_history: tuple[Path, ...] = ()) -> dict:
    journal = read_journal(folder / "batch.jsonl")
    supervisors = read_journal(folder / "batch-supervisor.jsonl")
    completed: dict[str, dict] = {}
    settlements: dict[str, dict] = {}
    unchecked: dict[str, dict] = {}
    recording_issues: dict[str, dict] = {}
    active = None
    for row in journal:
        event = row["event"]
        if event in ("开始一局", "恢复当前对局"):
            active = row
        elif event == "完成一局":
            name = row["folder"]
            completed.setdefault(name, row)
            settlements[name] = row.get("settlement") or {}
            unchecked.pop(name, None)
            if active and name == active.get("original_folder", active["folder"]):
                active = None
        elif event == "补核一局净收益" and row["folder"] in completed:
            settlements[row["folder"]] = row["settlement"]
        elif event == "本局未核实结算" and row["folder"] not in completed:
            unchecked[row["folder"]] = row
        elif event == "录像校验异常":
            recording_issues[row["folder"]] = row
        elif event == "已恢复到大厅":
            name = row.get("original_folder", row["folder"])
            if row.get("settlement_verified") is False and name not in completed:
                unchecked[name] = row
            active = None
        elif event in ROUND_NEVER_STARTED_EVENTS:
            unchecked.pop(row["folder"], None)
            if active and row["folder"] == active["folder"]:
                active = None

    last = journal[-1] if journal else None
    total = verified_total(list(settlements.values()))
    recovered = recovery_balances(folder, journal, settlements)
    past_profit, past_confirmed, past_count, past_recoveries = prior_net(goal_history)
    status = {"journal_path": str((folder / "batch.jsonl").resolve()), "last_event": last,
              "latest_supervisor_event": supervisors[-1] if supervisors else None, "goal_coins": COIN_TARGET,
              "total": total,
              "goal_net": goal_totals(past_profit+total["net_coins"], past_confirmed+total["net_verified"],
                                      past_count+total["completed"], past_recoveries+list(recovered.values()))}
    if recovered:
        status["interrupted_round_balances"] = recovered
    verified = max((row.get("goal_net", {}).get("confirmed_rounds", 0) for row in completed.values()), default=0)
    review_paths = {}
    for pattern, prefix, suffix in (("Gemini策略复盘-第*局.json", "Gemini策略复盘-第", "局"),
                                    ("第*局Gemini建议与录像验证.json", "第", "局Gemini建议与录像验证"),
                                    ("*/第*局Gemini策略复盘.json", "第", "局Gemini策略复盘")):
        for path in AUTOPLAY_STATS.glob(pattern):
            number = path.stem.removeprefix(prefix).removesuffix(suffix)
            if number.isdecimal() and int(number) <= verified:
                review_paths.setdefault(int(number), path)
    if review_paths:
        last_review = max(review_paths)
        next_review = last_review + GEMINI_REVIEW_INTERVAL
        status["gemini_review"] = {"latest_completed": last_review, "next_round": next_review, "due": verified >= next_review,
                                   "latest_report":str(review_paths[last_review])}
    by_character = {}
    for name, row in completed.items():
        if character := row.get("character"):
            by_character.setdefault(character, []).append(settlements[name])
    if by_character:
        totals_by_character = {}
        for character, rows in by_character.items():
            outcomes = [row["own_won"] for row in rows if type(row.get("own_won")) is bool]
            totals_by_character[character] = {**verified_total(rows), "win_verified":len(outcomes),
                                              "wins":sum(outcomes),
                                              "win_rate":round(sum(outcomes)/len(outcomes),4) if outcomes else None}
        status["totals_by_character"] = totals_by_character
    if unchecked:
        status["unverified_settlements"] = unchecked
    if recording_issues:
        status["recording_issues"] = recording_issues
    if last and last["event"] == "等待拍卖大厅":
        if reason := last.get("reason"):
            status["last_wait_reason"] = reason
        elif any("账号在其他地方登录" in label for label in last.get("visible_labels", [])):
            status["last_wait_reason"] = "游戏账号在其他地方登录"
    if active:
        name = active["folder"]
        events = read_journal(folder / name / "events.jsonl")
        latest = events[-1] if events else {}
        notes = [event["model_bid"] for event in events if "model_bid" in event]
        status["active_round"] = {
            "start": active, "phase": latest.get("phase"), "round": latest.get("round"),
            "seconds": latest.get("seconds"), "latest_action": next(
                (event["action"] for event in reversed(events) if event.get("action")), None),
            "recording": saved_summary(folder / name).get("recording"),
            "bids": bid_report(notes, complete=False),
        }

    if first_offer := first_offer_trial_status(folder,journal,settlements,trial_id):
        status["first_offer_trial"] = first_offer
    if room_profit := room_profit_status(folder, journal, trial_id):
        status["room_profit_trial"] = room_profit

    start_at = next((i for i in range(len(journal)-1, -1, -1)
                     if journal[i]["event"] == "开始后续报价试测"
                     and (trial_id is None or journal[i].get("run_id") == trial_id)), None)
    if start_at is None:
        return status
    start = journal[start_at]
    period = journal[start_at+1:]
    boundary = next((i for i, row in enumerate(period) if row["event"] == "开始后续报价试测"
                     or (row["event"] == "结束后续报价试测" and row.get("run_id") == start.get("run_id"))), None)
    selected = {}
    for row in period[:boundary]:
        if row["event"] == "完成一局" and row["folder"] not in selected:
            if start.get("until_completed_rounds") is None or row["count"] <= start["until_completed_rounds"]:
                selected[row["folder"]] = row

    trials = []
    all_notes = []
    for name, row in selected.items():
        summary = saved_summary(folder / name)
        notes = list(summary.get("model_bids", []))
        events = read_journal(folder / name / "events.jsonl")
        if continuation := row.get("recovery_folder"):
            notes += saved_summary(folder / continuation).get("model_bids", [])
            events += read_journal(folder / continuation / "events.jsonl")
        all_notes.extend(notes)
        trials.append({"match": row["count"], "folder": name, "net": settlements[name].get("my_delta"),
                       "settlement_source": row.get("net_source"), "settlement": settlements[name],
                       "recording": summary.get("recording"), **bid_report(notes, complete=True),
                       "follow_up_execution": follow_up_evidence(events, start)})

    timing = {}
    for field in ("quote_read_ms", "fresh_screen_ms", "guard_ms", "tap_ms", "receipt_ms"):
        values = [note[field] for note in all_notes if type(note.get(field)) in (int, float)]
        if values:
            timing[field] = {"samples": len(values), "median": round(median(values), 1)}
    closing = period[boundary] if boundary is not None else {}
    status["trial"] = {
        "start": start, "end": closing if closing.get("event") == "结束后续报价试测" else None,
        "superseded_by": closing.get("run_id") if closing.get("event") == "开始后续报价试测" else None,
        "total": verified_total([settlements[name] for name in selected]),
        "bid_status_counts": dict(Counter(row["status"] for row in trials)),
        "timing_ms": timing, "matches": trials,
    }
    return status


def milestone_status(folder: Path, through: int, *, window: int = REVIEW_INTERVAL) -> dict:
    from mumu_clue_sim import ClueRule, effect
    from mumu_elite_match_review import bid_execution

    journal = read_journal(folder/"batch.jsonl")
    first = through-window+1
    starts = {row["folder"]:row for row in journal if row["event"] == "开始一局"}
    settlements = {}
    for row in journal:
        if row["event"] == "完成一局" and type(row["settlement"].get("my_delta")) is int:
            number = (row.get("goal_net") or {}).get("confirmed_rounds")
            if type(number) is int and first <= number <= through:
                if number in settlements:
                    raise ValueError(f"实盘局次 {number} 有多条结算记录")
                settlements[number] = row
    if not 1 <= first <= through or len(settlements) != window:
        raise ValueError(f"当前账本只能核实第 {first} 至 {through} 局中的 {len(settlements)}/{window} 局")
    rooms = defaultdict(list)
    rounds = []
    cumulative = peak = drawdown = 0
    for number, row in sorted(settlements.items()):
        name, room = row["folder"], row["room"]
        root = folder/name
        summary = saved_summary(root)
        events = read_journal(root/"events.jsonl")
        if continuation := row.get("recovery_folder"):
            events += read_journal(folder/continuation/"events.jsonl")
        execution = bid_execution(events)
        second_prefills = [note["领先时第二档"] for note in execution.values() if "领先时第二档" in note]
        costs = summary.get("clue_cost_receipt") or {}
        start = starts.get(name, {})
        entry = start.get("profit_entry_fee", (summary.get("lobby_bankroll_start") or {}).get("shown_entry_fee"))
        delta = row["settlement"]["my_delta"]
        own_won, winner_net = (row["settlement"].get(key) for key in ("own_won", "winner_net"))
        spent = costs.get("displayed_total")
        from_rules = winner_net if own_won is True and type(winner_net) is int else None
        estimated_rebate = None
        if own_won is False and all(type(value) is int for value in (winner_net, spent, entry)):
            if (row["settlement"].get("winner_cost") or 0) > 0:
                estimated_rebate = max(0, -winner_net)//4
                from_rules = estimated_rebate-spent-entry
        usage = summary.get("ocr_usage") or {}
        unparsed = [clue["text"] for clue in summary.get("unparsed_clues", ()) if clue.get("text")]
        ledger = {"局次":number, "时间":row["time"], "场次":room, "目录":str(root), "角色":row.get("character"),
                  "线索模型SHA256":start.get("clue_model"),
                  "钱包净额":delta, "余额":(row.get("lobby_bankroll") or {}).get("wallet"),
                  "结算来源":row.get("net_source"), "结算":row["settlement"], "入场费":entry,
                  "线索和抢拍支出":spent, "付费购买":costs.get("buy_paid"), "线索竞价实付":costs.get("auction_paid"),
                  "抢拍支出":costs.get("own_rush_paid"), "未解释支出":costs.get("unexplained"),
                  "落败补偿估计":estimated_rebate, "按规则重算的净额差":delta-from_rules if from_rules is not None else None,
                  "报价执行":dict(Counter(note["状态"] for note in execution.values())),
                  "领先第二档预填":len(second_prefills),
                  "领先第二档已核对":sum("核对" in note for note in second_prefills),
                  "领先第二档直接报价已确认":sum(note.get("直接确认并收到回执") is True for note in second_prefills),
                  "风险拦截":sum((event.get("model_bid") or {}).get("status") in
                                 ("首笔中标亏损概率过高，等待", "跟价亏损概率过高，等待", "终拍尾部亏损超限，等待") for event in events),
                  "点击前复核":usage.get("final_bid_input_checks", {}),
                  "记录时未解线索":unparsed, "仍未解线索":[text for text in unparsed if ClueRule.read(effect(text)) is None],
                  "录像":summary.get("recording"), "录像抽帧通过":(summary.get("recording_verification") or {}).get("readable")}
        cumulative += delta
        peak = max(peak, cumulative)
        drawdown = max(drawdown, peak-cumulative)
        rooms[room].append(ledger)
        rounds.append(ledger)

    def totals(rows):
        balances = [row["钱包净额"] for row in rows]
        receipt_states = Counter()
        for row in rows:
            receipt_states.update(row["报价执行"])
        return {"局数":len(rows), "净收益":sum(balances), "每局净收益":round(fmean(balances), 2),
                "中标":sum(row["结算"].get("own_won") is True for row in rows),
                "胜负":dict(Counter("盈利" if net > 0 else "亏损" if net < 0 else "持平" for net in balances)),
                "可核对线索和抢拍支出的局数":sum(type(row["线索和抢拍支出"]) is int for row in rows),
                "线索和抢拍支出合计":sum(row["线索和抢拍支出"] for row in rows if type(row["线索和抢拍支出"]) is int),
                "报价执行":dict(receipt_states), "有风险拦截的局数":sum(row["风险拦截"] > 0 for row in rows),
                "领先第二档预填":sum(row["领先第二档预填"] for row in rows),
                "领先第二档已核对":sum(row["领先第二档已核对"] for row in rows),
                "领先第二档直接报价已确认":sum(row["领先第二档直接报价已确认"] for row in rows),
                "录像抽帧通过":sum(row["录像抽帧通过"] is True for row in rows)}

    return {"窗口":[first, through], "口径":"按已核实实盘局次读取钱包账本。回撤用窗口内逐局净收益计算。"
                  "落败补偿按赢家全部费用导致的亏损取四分之一，实际钱包差额保留作对照。",
            "截止时间": rounds[-1]["时间"], "累计":settlements[through]["goal_net"], "分场":{room:totals(rows) for room,rows in rooms.items()},
            "窗口合计":totals(rounds), "窗口最大回撤":drawdown, "截止余额":rounds[-1]["余额"], "逐局":rounds}


def schedule_status(folder: Path, day: date) -> dict:
    def wall(row: dict) -> datetime:
        return datetime.fromisoformat(row["time"]).replace(tzinfo=None)

    def difference(after, before):
        return after-before if type(after) is int and type(before) is int else None

    records = sorted(read_journal(folder/"batch.jsonl"), key=wall)
    starts = [row for row in records if row["event"] == "开始一局"]
    settlements = [row for row in records if row["event"] == "完成一局"]
    claim_time = datetime.combine(day, REWARD_TIME)
    resume_time = claim_time+REFRESH_GRACE
    claim_folder = folder.parent/f"每日奖励-{day.isoformat()}"
    waiting = next((row for row in records if row["event"] == "等待恢复"
                    and row.get("resume_at") == resume_time.isoformat(timespec="minutes")),{})
    handled = next((row for row in records if row["event"] == "奖励时段处理结果"
                    and row.get("evidence") == str(claim_folder.resolve())),{})
    evidence = read_journal(claim_folder/"reward.jsonl")
    cleared = [row for row in evidence if row["event"] == "每日奖励已处理"]
    clicks = [row for row in evidence if row["event"] in ("领取", "确认奖励提示")]
    amounts = {row["visible_reward_coins"] for row in clicks if type(row.get("visible_reward_coins")) is int}
    grant = next(iter(amounts)) if len(amounts) == len(cleared) == 1 else None
    before = next((row for row in reversed(settlements) if wall(row)<claim_time),{})
    resumed = next((row for row in starts if resume_time<=wall(row) and wall(row).date()==day),{})
    first = next((row for row in settlements if resumed and row.get("folder")==resumed.get("folder")
                  and wall(row)>=wall(resumed)),{})
    balance_change = difference(resumed.get("wallet"),(before.get("lobby_bankroll") or {}).get("wallet"))
    profit_change = difference((first.get("goal_net") or {}).get("profit"),(before.get("goal_net") or {}).get("profit"))
    rounds_change = difference((first.get("goal_net") or {}).get("confirmed_rounds"),
                               (before.get("goal_net") or {}).get("confirmed_rounds"))
    first_profit = (first.get("settlement") or {}).get("my_delta")
    pause = datetime.combine(day, PAUSE_TIME)
    reopen = datetime.combine(day, RESUME_TIME)
    exit_event = next((row for row in records if row["event"]=="计划时段已退出游戏" and pause<=wall(row)<reopen),{})
    after_morning = next((row for row in starts if reopen<=wall(row) and wall(row).date()==day),{})
    return {"日期":day.isoformat(),
            "自动领奖":{"计划时间":claim_time.isoformat(),"计划恢复":resume_time.isoformat(),
                         "脚本进入等待时间":waiting.get("time"),"调度记录已处理":handled.get("confirmed"),
                         "已核实关闭的奖励提示":len(cleared),"截图读取的奖励金额":grant,
                         "提示已清除时间":[row.get("time") for row in cleared],
                         "按钮截图":[str((claim_folder/row["screenshot"]).resolve()) for row in clicks if row.get("screenshot")],
                         "清除后截图":[str((claim_folder/row["screenshot"]).resolve()) for row in cleared if row.get("screenshot")],
                         "领取前最后一局结束":before.get("time"),"领奖等待期间开局数":sum(claim_time<=wall(row)<resume_time for row in starts),
                         "领奖后首局开始":resumed.get("time"),"领奖后首局":resumed.get("folder"),"领奖后首局结算":first.get("time"),
                         "领奖前后大厅余额变动":balance_change,"到账与截图一致":balance_change==grant if None not in (balance_change,grant) else None,
                         "恢复首局净收益":first_profit,"累计对局净收益变动":profit_change,
                         "恢复首局净收益与累计变动一致":profit_change==first_profit if rounds_change==1 and None not in (profit_change,first_profit) else None},
            "晨间暂停":{"计划暂停":pause.isoformat(),"计划恢复":reopen.isoformat(),"实际退出时间":exit_event.get("time"),
                         "暂停区间内开局数":sum(pause<=wall(row)<reopen for row in starts),
                         "恢复后的首局开始":after_morning.get("time"),"完整暂停时段已过":datetime.now()>=reopen}}


def main() -> int:
    parser = argparse.ArgumentParser(description="只读核对采集进度、对局净收益及定时运行")
    parser.add_argument("--data", type=Path, default=AUTOPLAY_RECORDS)
    parser.add_argument("--goal-history", type=Path, action="append", default=[], help="计入目标的历史对局目录，可多次指定")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trial-id", help="核对指定试测，默认核对最近一次")
    mode.add_argument("--milestone", type=int, help="复盘截至该已核实实盘局次的最近50局")
    mode.add_argument("--schedule-date", type=date.fromisoformat, help="核对某日领奖入账、退出游戏及恢复匹配")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-frames", action="store_true", help="用 CPU 从首笔确认和回执截图重新读取报价")
    args = parser.parse_args()
    goal_history = tuple(dict.fromkeys(path.resolve() for path in args.goal_history))
    if args.data.resolve() in goal_history or any(not (path / "batch.jsonl").is_file() for path in goal_history):
        parser.error("历史目录必须包含 batch.jsonl，并且与当前对局目录不同")
    try:
        if args.schedule_date:
            report = schedule_status(args.data, args.schedule_date)
        elif args.milestone is not None:
            report = milestone_status(args.data, args.milestone)
        else:
            report = batch_status(args.data, args.trial_id, goal_history=goal_history)
    except ValueError as error:
        parser.error(str(error))
    if args.trial_id and not any(key in report for key in ("trial", "first_offer_trial", "room_profit_trial")):
        parser.error("采集日志没有该试测")
    if args.verify_frames and (trial := report.get("first_offer_trial")):
        verify_first_offer_frames(args.data, trial)
    encoded = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    else:
        print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
