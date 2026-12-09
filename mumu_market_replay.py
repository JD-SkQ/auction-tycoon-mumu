"""Check recorded bid suggestions against visible controls and competing bids."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict
import json
from math import ceil
from pathlib import Path

import cv2

from mumu_auction import BID_STEP, BidPanel, FinalClock, ScreenReader, Stage, recognize, same_final_header
from mumu_bid_windows import ExecutionWindows, clue_auction_openings
from mumu_live_policy import LivePolicy, RoundPolicy


def read_events(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.endswith("\n")]


def recorded_final_controls(events: list[dict]) -> Iterator[dict]:
    """Restore bid increments omitted from legacy unchanged-frame samples."""
    complete = None
    context = ("round", "my_bid_panel", "leaderboard", "wallet", "this_round_spent", "estimate")
    for event in events:
        if event.get("recording_break"):
            complete = None
        if event.get("phase") != Stage.FINAL.value:
            complete = None
        elif not event.get("final_heartbeat"):
            complete = event
        elif ("bid_increments" not in event and complete is not None and complete.get("bid_increments")
                and all(event.get(key) == complete.get(key) for key in context)):
            event = {**event, "bid_increments":complete["bid_increments"]}
        yield event


def recover_video_clock(events: list[dict], path: Path, reader: ScreenReader) -> tuple[list[dict], int]:
    missing = [i for i, event in enumerate(events) if event["phase"] == Stage.FINAL.value
               and event.get("my_bid_panel") and type(event.get("timer")) is not int]
    if not missing:
        return events, 0
    capture = cv2.VideoCapture(str(path))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            return events, 0
        positions = sorted((events[i].get("video_frame", round(events[i]["seconds"]*fps)), i) for i in missing)
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, positions[0][0]):
            return events, 0
        read_at = positions[0][0]-1
        frame = reference = None
        clock = FinalClock()
        output = list(events)
        recovered = 0
        for position, i in positions:
            if position != read_at:
                if not all(capture.grab() for _ in range(position-read_at)):
                    break
                ok, frame = capture.retrieve()
                if not ok:
                    break
                read_at = position
            if reference is None:
                if recognize(frame, reader.read(frame), bidding=True).stage != Stage.FINAL:
                    continue
                reference = frame
            if same_final_header(reference, frame) and (seconds := clock.read(frame, reader)) is not None:
                output[i] = {**events[i], "timer": seconds, "timer_source": "录像"}
                recovered += 1
        return output, recovered
    finally:
        capture.release()


def ranked_amounts(rows: list[dict]) -> dict[str, int] | None:
    amounts = {row["seat"]: row["amount"] for row in rows}
    if len(rows) == 4 and set(amounts) == {"1P", "2P", "3P", "4P"} and all(
        type(amount) is int and amount >= 0 for amount in amounts.values()
    ):
        return amounts
    return None


def final_market(events: list[dict], summary: dict) -> dict:
    first_opening = None
    highest_by_seat = {}
    visible_offers = []
    for event in events:
        if event["phase"] != Stage.FINAL.value or not (panel := event.get("my_bid_panel")):
            continue
        amounts = ranked_amounts(event.get("leaderboard", []))
        if amounts is None or max(amounts.values()) != panel["highest"]:
            continue
        if first_opening is None and not any(amounts.values()) and panel["confirm_enabled"]:
            if type(panel["amount"]) is int and panel["amount"] > 0:
                first_opening = {"seconds": event["seconds"], "price": panel["amount"], "image": event.get("image")}
        changes = {seat: amount for seat, amount in amounts.items() if amount > highest_by_seat.get(seat, 0)}
        if changes:
            highest_by_seat.update(changes)
            visible_offers.append({"seconds": event["seconds"], "by_seat": changes, "image": event.get("image")})
    latest = ranked_amounts(summary.get("last_visible_final_ranking", []))
    settlement = summary["settlement"]
    cost = settlement.get("winner_cost")
    final_consistent = False
    if latest is not None and all(latest[seat] >= amount for seat, amount in highest_by_seat.items()):
        highest = max(latest.values())
        final_consistent = (highest == 0 if settlement.get("outcome") == "无人问津" else type(cost) is int and 0 < highest <= cost)
    return {"opening_quote_seen_without_bidders": first_opening, "first_visible_offer": visible_offers[0] if visible_offers else None,
            "visible_offer_changes": visible_offers, "last_visible_rank": summary.get("last_visible_final_ranking", []),
            "last_visible_rank_at_seconds": summary.get("last_visible_final_ranking_at_seconds"),
            "last_rank_consistent_with_visible_offers_and_cost": final_consistent}


def clue_market(events: list[dict], summary: dict) -> dict:
    cards = {}
    for event in events:
        stage = event["phase"]
        if stage not in (Stage.AUCTION_CLUES.value, Stage.BUY_CLUES.value):
            continue
        for card in event.get("clues", []):
            if card.get("first_seen") is None or card.get("slot") not in (1, 2, 3):
                continue
            key = stage, event.get("round"), card["slot"]
            item = cards.setdefault(key, {"stage": stage, "round": key[1], "slot": key[2],
                                          "first_visible_quote": card["first_seen"], "visible_quotes": [],
                                          "clue_text": card.get("clue", {}).get("text"), "visible_bids": []})
            price = card.get("displayed_price")
            if type(price) is not int:
                continue
            quotes = item["visible_quotes"]
            quote = {"price": price, "label": card.get("button")}
            if not quotes or quote != {key: quotes[-1][key] for key in quote}:
                quotes.append({**quote, "seconds": event["seconds"], "image": event.get("image")})
    for bid in summary.get("visible_clue_bids", []):
        key = Stage.AUCTION_CLUES.value, bid["round"], bid["slot"]
        card = cards.setdefault(key, {"stage": key[0], "round": key[1], "slot": key[2],
                                      "first_visible_quote": bid.get("first_seen"), "visible_quotes": [],
                                      "clue_text": None, "visible_bids": []})
        card["visible_bids"].append({name: bid.get(name) for name in ("seconds", "seat", "amount", "next_button_price")})
    for (round_no, slot), opening in clue_auction_openings(events).items():
        if card := cards.get((Stage.AUCTION_CLUES.value, round_no, slot)):
            card["opening_quote"] = opening
    return {"clue_cards": list(cards.values()), "rushes": summary.get("rushes", [])}


def observed_window(events: list[dict], index: int, needed: float, *, max_sample_gap: float | None = None) -> dict:
    event = events[index]
    start = event["seconds"]
    panel = event["my_bid_panel"]
    last_unchanged = start
    ended = None
    for frame in events[index+1:]:
        if frame["phase"] != Stage.FINAL.value or frame.get("timer") == 0 or frame.get("my_bid_panel") != panel:
            ended = frame["seconds"]
            break
        if max_sample_gap is not None and (not 0 <= frame["seconds"]-last_unchanged <= max_sample_gap
                                           or frame.get("timer") is None):
            break
        last_unchanged = frame["seconds"]
    deadline = round(start+needed, 2)
    sufficient = last_unchanged >= deadline
    ended_early = ended is not None and ended < deadline
    return {"minimum_seconds_needed": round(needed, 2), "unchanged_last_seen_at": last_unchanged,
            "first_change_seen_at": ended, "status": "可见时间充足" if sufficient
            else ("画面过早变化" if ended_early else "录像记录不足以确认")}


def verify_video_window(path: Path, reader: ScreenReader, event: dict, needed: float) -> dict:
    with_video = cv2.VideoCapture(str(path))
    try:
        fps = with_video.get(cv2.CAP_PROP_FPS)
        if not with_video.isOpened() or fps <= 0:
            return {"status": "无法读取录像"}
        saved_index = event.get("video_frame")
        start = saved_index if type(saved_index) is int else ceil(event["seconds"]*fps)
        end = start + ceil(needed*fps)
        if not with_video.set(cv2.CAP_PROP_POS_FRAMES, start):
            return {"status": "无法定位录像时间"}
        reference = None
        for index in range(start, end+1):
            ok, frame = with_video.read()
            if not ok or frame.shape[:2] != (720, 1280):
                return {"status": "录像画面不全"}
            if reference is None:
                if recognize(frame, reader.read(frame), bidding=True).stage is not Stage.FINAL:
                    return {"status": "录像时间未对齐最终拍卖"}
                reference = frame
            fields = asdict(reader.read_bid_panel(frame))
            if not same_final_header(reference, frame) or any(
                fields[key] != value for key, value in event["my_bid_panel"].items()
            ):
                return {"status": "录像未确认按钮或报价保持一致", "sample_at_seconds": round(index/fps, 3)}
        return {"status": "录像逐帧匹配", "fps": fps, "first_sample_at_seconds": round(start/fps, 3),
                "last_sample_at_seconds": round(end/fps, 3), "matching_frames": end-start+1}
    finally:
        with_video.release()


def replay_one(events: list[dict], summary: dict, market: dict, *, wait_for_offer: bool,
               video_reader: ScreenReader | None = None) -> dict:
    rank = ranked_amounts(market["last_visible_rank"])
    settlement = summary["settlement"]
    if (rank is None or rank["1P"] or summary.get("first_visible_own_bid")
            or any("1P" in row["by_seat"] for row in market["visible_offer_changes"])
            or not market["last_rank_consistent_with_visible_offers_and_cost"]
            or type(settlement.get("my_delta")) is not int):
        return {"status": "实际自己出过价或结算对照不齐"}
    timing = ExecutionWindows((), ())
    for index, event in enumerate(events):
        note = event.get("model_bid", {})
        if (not note.get("first_button") or note.get("submission_enabled") is not False
                or type(note.get("target")) is not int or type(note.get("amount_before")) is not int
                or not event.get("my_bid_panel") or (wait_for_offer and not note.get("highest_before"))):
            continue
        steps = note.get("planned_increments")
        if steps is None:
            # Older traces predate +100,000 and only record the first button and target.
            gap = note["target"] - note["amount_before"]
            if event["my_bid_panel"].get("jump_enabled") or gap < 0 or gap % BID_STEP:
                continue
            steps = gap // BID_STEP
        needed = timing.confirm_seconds + steps * timing.incremental_seconds
        window = observed_window(events, index, needed)
        rival = max(amount for seat, amount in rank.items() if seat != "1P")
        possible_win_net = settlement["box_value"] - note["target"] - note["fees"]
        result = {"status": window["status"], "seconds": event["seconds"], "image": event.get("image"),
                  "timer_seconds": event.get("timer"), "timer_source": event.get("timer_source"),
                  "video_frame": event.get("video_frame"),
                  "plan": {**note, "planned_increments": steps},
                  "window": window, "last_visible_rival_offer": rival, "box_value_for_scoring": settlement["box_value"],
                  "actual_pass_net": settlement["my_delta"], "net_if_won_excluding_unknown_fees": possible_win_net,
                  "strictly_exceeds_last_rival": {str(extra): note["target"] > rival + extra for extra in (0, 20_000, 100_000)}}
        if video_reader is not None and window["status"] == "录像记录不足以确认" and note["target"] > rival and summary.get("recording"):
            evidence = verify_video_window(Path(summary["recording"]), video_reader, event, needed)
            result["video_evidence"] = evidence
            if evidence["status"] == "录像逐帧匹配":
                result["status"] = "录像逐帧确认有足够时间"
        return result
    return {"status": "未观察到可按的报价建议"}


def replay_policy(events: list[dict], model: LivePolicy, delay: float = 0) -> list[dict]:
    actor = RoundPolicy(model, submit=False)
    final_context = {}
    final_start = None
    previous_sample = -float("inf")
    output = []
    for event in events:
        if "model_bid" in event or "model_clue" in event:
            continue
        if event["phase"] == Stage.FINAL.value:
            if final_start is None:
                final_start = event["seconds"]
            if not event.get("final_heartbeat"):
                final_context = event
            if event["seconds"] - final_start >= delay and event["seconds"] - previous_sample >= .04:
                _, note = actor.decision({**final_context, **event}, event["seconds"])
                previous_sample = event["seconds"]
                if note:
                    event = {**event, "model_bid": note}
        elif event["phase"] not in (Stage.SETTLEMENT.value, Stage.LOBBY.value):
            actor.previous_panel = None
            actor.observe_clues(event)
        output.append(event)
    return output


def replay_follow_up(events: list[dict], summary: dict, market: dict, model: LivePolicy,
                     reserve: int, seconds: int | None = None, video_reader: ScreenReader | None = None,
                     *, minimum_only: bool = False) -> dict | None:
    receipts = [bid for bid in summary.get("model_bids", []) if bid.get("status") == "出价回执已确认"]
    rank = ranked_amounts(market["last_visible_rank"])
    net = summary["settlement"].get("my_delta")
    if (len(receipts) != 1 or rank is None or type(net) is not int or rank["1P"] != receipts[0]["target"]
            or not market["last_rank_consistent_with_visible_offers_and_cost"]):
        return None
    own = rank["1P"]
    rival = max(amount for seat, amount in rank.items() if seat != "1P")
    actor = RoundPolicy(model, submit=False)
    context = {}
    previous = None
    timing = ExecutionWindows((), ())
    for index, event in enumerate(events):
        if "model_bid" in event or "model_clue" in event:
            continue
        if event["phase"] != Stage.FINAL.value:
            actor.observe_clues(event)
            previous = None
            continue
        if not event.get("final_heartbeat"):
            context = event
        panel = event.get("my_bid_panel")
        stable, previous = panel is not None and panel == previous, panel
        timer = event.get("timer")
        if (not stable or event["seconds"] <= receipts[0]["seconds"] or panel.get("attempts_left") != 4
                or type(timer) is not int or timer <= 0 or (seconds is not None and timer > seconds)
                or type(panel.get("highest")) is not int or panel["highest"] <= own
                or type(panel.get("amount")) is not int or panel["amount"] > panel["highest"]):
            continue
        prices = ranked_amounts(event.get("leaderboard", []))
        if prices is None or prices["1P"] != own:
            continue
        _, note = actor.suggest({**context, **event}, BidPanel(**panel), reserve=reserve, minimum_only=minimum_only)
        if not note or not note.get("first_button"):
            continue
        target = note["target"]
        needed = timing.confirm_seconds + note["planned_increments"]*timing.incremental_seconds
        payout = summary["settlement"]["box_value"] - target - note["fees"]
        result = {"seconds": event["seconds"], "video_frame": event.get("video_frame"), "timer": timer,
                  "first_confirmed": own, "last_rival_offer": rival, "plan": note,
                  "window": observed_window(events, index, needed), "target_above_last_rival": target > rival,
                  "net_if_won_before_unknown_fees": payout, "my_actual_net": net, "change_over_actual_if_won": payout-net}
        if video_reader is not None and target > rival and summary.get("recording"):
            result["video_evidence"] = verify_video_window(Path(summary["recording"]), video_reader, event, needed)
        return result
    return {"status": "已核对前一笔回执，未提出后续报价"}


def replay(folder: Path, training: dict, *, video_reader: ScreenReader | None = None,
           model: LivePolicy | None = None, delays: tuple[float, ...] = (),
           clock_reader: ScreenReader | None = None, follow_up_reserve: int | None = None,
           follow_up_seconds: int | None = None, follow_up_minimum_only: bool = False) -> dict:
    active_digest = None
    recorded_digests = {}
    completed = {}
    recovered_settlements = {}
    for event in read_events(folder / "batch.jsonl"):
        if event["event"] == "启动采集":
            active_digest = None
        if event["event"] == "载入出价策略" and event["submit_bids"] is False:
            active_digest = event["model"]
        if event["event"] == "开始一局":
            recorded_digests[event["folder"]] = active_digest
        if event["event"] == "完成一局":
            completed[event["folder"]] = event
        if event["event"] == "补核一局净收益":
            recovered_settlements[event["folder"]] = event["settlement"]
    comparison = {"首个可按建议": (False, 0), "等看到对手出价后的首个可按建议": (True, 0)}
    if delays:
        comparison = {f"最终拍卖开始后至少等待 {delay:g} 秒": (False, delay) for delay in delays}
    elif training.get("late_opening_seconds"):
        comparison = {"等待对手或临近结束再决定的模型": (False, 0)}
    elif training.get("wait_for_rival"):
        comparison = {"等待对手出价的模型": (True, 0)}
    training_ids = set(training["training_recording_ids"])
    matches = []
    for short, closed in completed.items():
        case = folder / short
        summary = json.loads((case / "summary.json").read_text(encoding="utf-8"))
        summary["settlement"] = recovered_settlements.get(short, closed.get("settlement") or summary["settlement"])
        events = read_events(case / "events.jsonl")
        recording_id = f"{folder.name}/{short}"
        market = final_market(events, summary)
        result = {"id": recording_id, "finished_at": closed.get("original_finished_at", closed["time"]), "recording": summary.get("recording"),
                  "settlement": summary["settlement"], "final_market": market, **clue_market(events, summary)}
        if recording_id not in training_ids and (model is not None or recorded_digests.get(short) == training["model_sha256"]):
            if clock_reader is not None and summary.get("recording"):
                events, recovered = recover_video_clock(events, Path(summary["recording"]), clock_reader)
                result["video_clock_readings_recovered"] = recovered
            decisions = {delay: replay_policy(events, model, delay) if model is not None else events
                         for delay in {delay for _, delay in comparison.values()}}
            result["comparison"] = {name: replay_one(decisions[delay], summary, market, wait_for_offer=wait, video_reader=video_reader)
                                    for name, (wait, delay) in comparison.items()}
            if follow_up_reserve is not None and model is not None:
                result["follow_up"] = replay_follow_up(events, summary, market, model, follow_up_reserve,
                                                      follow_up_seconds, video_reader, minimum_only=follow_up_minimum_only)
        matches.append(result)
    totals = {}
    for name in comparison:
        samples = [match["comparison"][name] for match in matches if "comparison" in match]
        evidenced = [sample for sample in samples if sample["status"] in ("可见时间充足", "录像逐帧确认有足够时间")]
        totals[name] = {"recordings": len(samples), "by_status": dict(Counter(sample["status"] for sample in samples)),
                        "targets_above_last_rival_before_checking_time": sum(
                            sample.get("strictly_exceeds_last_rival", {}).get("0", False) for sample in samples),
                        "targets_above_last_rival_with_sufficient_time": {
                            str(extra): sum(sample["strictly_exceeds_last_rival"][str(extra)] for sample in evidenced)
                            for extra in (0, 20_000, 100_000)}}
    follow_up = {}
    if follow_up_reserve is not None:
        checked = [item["follow_up"] for item in matches if item.get("follow_up")]
        usable = [item for item in checked if item.get("window", {}).get("status") == "可见时间充足"
                  and item.get("target_above_last_rival")]
        follow_up["follow_up_totals"] = {"reserve": follow_up_reserve, "maximum_seconds_remaining": follow_up_seconds,
                                        "minimum_only": follow_up_minimum_only,
                                        "first_confirmed_rounds": len(checked), "with_timing_and_above_last_rival": len(usable),
                                        "windows_confirmed_in_video": sum(item.get("video_evidence", {}).get("status") == "录像逐帧匹配" for item in checked),
                                        "net_above_actual": sum(item["change_over_actual_if_won"] > 0 for item in usable),
                                        "net_below_actual": sum(item["change_over_actual_if_won"] < 0 for item in usable)}
    return {"model_sha256": training["model_sha256"], "recordings": len(matches), "comparison_totals": totals, **follow_up,
            "suggestion_source": "从可见记录重算" if model is not None else "实战时同步记录的建议",
            "video_clock_readings_recovered": sum(match.get("video_clock_readings_recovered", 0) for match in matches),
            "notes": ["首次可见价格和出价可能晚于实际开价。座位号按本局显示，不能跨局追踪玩家。",
                      "报价窗口按录像识别记录估算，期间可能漏过短暂变化。报价回放没有模拟对手因 1P 出价而改变行为。",
                      "严格高于录像里对手的最后价格仅用于比较，且未计结算时未知的额外费用。"], "matches": matches}


def main() -> int:
    parser = argparse.ArgumentParser(description="从完整对局提取竞价记录并核对当时的模型报价")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--training-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-video", action="store_true", help="用 CPU 逐帧核对关键报价窗口")
    parser.add_argument("--replay-model", type=Path, help="从录像识别记录重算新模型的决策")
    parser.add_argument("--layout-audit", type=Path)
    parser.add_argument("--bid-delays", nargs="+", type=int, help="对比进入最终拍卖后不同的等待秒数")
    parser.add_argument("--read-video-clock", action="store_true", help="从录像补读旧日志中缺失的倒计时")
    parser.add_argument("--follow-up-reserve", type=int, help="回放第一笔已确认后的第二笔建议，设定估值预留额")
    parser.add_argument("--follow-up-minimum-only", action="store_true", help="回放只补到当时最低价的第二笔报价")
    parser.add_argument("--follow-up-seconds", type=int, help="只在剩余秒数达到此条件时回放后续报价")
    args = parser.parse_args()
    if args.replay_model is not None and args.layout_audit is None:
        parser.error("重算模型需要训练用的 --layout-audit")
    if args.bid_delays and (args.replay_model is None or min(args.bid_delays) < 0):
        parser.error("等待秒数须为非负数，并指定 --replay-model")
    if args.follow_up_reserve is not None and (args.replay_model is None or args.follow_up_reserve < 0):
        parser.error("后续报价需要 --replay-model 和非负预留额")
    if args.follow_up_minimum_only and args.follow_up_reserve is None:
        parser.error("最低后续报价需要 --follow-up-reserve")
    if args.follow_up_seconds is not None and (args.follow_up_reserve is None or not 2 <= args.follow_up_seconds <= 30):
        parser.error("后续报价秒数须在 2 到 30 之间，并指定 --follow-up-reserve")
    if args.verify_video or args.read_video_clock:
        cv2.setNumThreads(1)
    reader = ScreenReader(use_gpu=False) if args.verify_video or args.read_video_clock else None
    model = (LivePolicy.load(args.replay_model, args.training_report, args.data, args.layout_audit)
             if args.replay_model is not None else None)
    results = replay(args.data, json.loads(args.training_report.read_text(encoding="utf-8")),
                     video_reader=reader if args.verify_video else None, model=model, delays=tuple(args.bid_delays or ()),
                     clock_reader=reader if args.read_video_clock else None, follow_up_reserve=args.follow_up_reserve,
                     follow_up_seconds=args.follow_up_seconds, follow_up_minimum_only=args.follow_up_minimum_only)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({key: results[key] for key in ("recordings", "comparison_totals", "follow_up_totals") if key in results},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
