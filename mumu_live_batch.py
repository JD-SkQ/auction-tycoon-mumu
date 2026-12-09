"""Collect complete, separately recorded public-room matches."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import datetime, time as clock_time, timedelta
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

from mumu_artwork import ARTWORK_RECHECK_SECONDS, ARTWORK_SUPPLEMENT, ARTWORK_TEMPLATES, ArtworkFallback, current_artwork_index
from mumu_auction import (DEFAULT_ROOT, DEFAULT_SERIAL, ROUND_NEVER_STARTED_EVENTS, MuMu, NativeTouchError,
                          ScreenReader, Stage, recognize, same_button)
from mumu_auction_entry import LobbyEntry, concurrent_login_notice, launcher_state, restart_idle_launcher, start_if_stopped
from mumu_box_value import complete_settlement, match_order
from mumu_clue_metric_learning import MetricLearner
from mumu_panel_device import install_root, resolve_connection
from mumu_panel_settings import MuMuSettings, load_settings
from mumu_clue_observer import (
    COIN_TARGET, LIVE_AUCTION_MULTIPLIER, PLAYED_PHASE_VALUES, ROLE_BY_SKILL, SETTLEMENT_PHASES, live_clue_buy_multiplier,
    VIDEO_ROOT,
    Trace, clue_close_button, clue_tabs,
    free_research, lobby_bankroll, lobby_role,
)
from mumu_daily_reward import PAUSE_TIME, REFRESH_GRACE, RESUME_TIME, REWARD_TIME, reward_present, watch, watch_period
from mumu_live_policy import (
    BargainRoundPolicy, LIVE_PROFIT_AGGRESSION, OpeningOnlyPolicy, PREFERRED_BID_BUFFER_SECONDS,
    FirstOffer, FollowUp, LivePolicy, RoundPolicy,
)
from mumu_auction_sim import Aggression
from mumu_public_live_trial import PublicPolicyTrial, TRIAL_FIELD, ZERO
from mumu_room_trial import ROOM_TRIAL_EVENT, ROOM_TRIAL_FIELD, UPPER_WALLET, RoomProfitTrial, next_profit_trial

ACTIVE_STAGES = {Stage.MATCHING, Stage.READY, Stage.BUY_CLUES, Stage.PUBLIC_CLUES, Stage.AUCTION_CLUES,
                 Stage.RUSH_NOTICE, Stage.RUSH, Stage.FINAL, Stage.BID_REJECTED, Stage.ACTION_UNAVAILABLE,
                 Stage.TRANSITION} | SETTLEMENT_PHASES
MIN_COLLECTION_ROUNDS = 50
OUTPUT_ROOT = Path(__file__).resolve().parent / "outputs"
AUTOPLAY_RECORDS = OUTPUT_ROOT / "大众场-50场-2026-12-03"
AUTOPLAY_STATS = OUTPUT_ROOT / "对局统计"
GAME_PACKAGE = "com.miHoYo.Nap"


class CollectorBusy(RuntimeError):
    pass


@contextmanager
def process_lock(path: Path, busy_message: str):
    import msvcrt

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise CollectorBusy(busy_message) from error
        try:
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


@contextmanager
def exclusive_control(folder: Path, instance: int = 0):
    with process_lock(OUTPUT_ROOT / f"MuMu-{instance}.lock", f"已有脚本在控制 MuMu 实例 {instance}"):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "batch.pid").write_text(f"{os.getpid()}\n", encoding="ascii")
        yield


def pause_until(now: datetime, round_timeout: float) -> datetime | None:
    def today(hour: clock_time) -> datetime:
        return datetime.combine(now.date(), hour)

    reserve = timedelta(seconds=round_timeout + 20)
    if today(REWARD_TIME) - reserve <= now < today(REWARD_TIME) + REFRESH_GRACE:
        return today(REWARD_TIME) + REFRESH_GRACE
    if today(PAUSE_TIME) <= now < today(RESUME_TIME):
        return today(RESUME_TIME)
    return None


def can_close_game(stage: Stage, entry_step, clue_overlay: bool) -> bool:
    return stage is Stage.LOBBY or (stage is Stage.UNKNOWN and not clue_overlay and entry_step is not None)


def close_game(device: MuMu) -> None:
    device.adb_run("shell", "am", "force-stop", GAME_PACKAGE)
    if device.adb_run("shell", "pidof", GAME_PACKAGE, check=False):
        raise RuntimeError("绝区零进程尚未退出")


def append(folder: Path, event: str, /, *, journal: str = "batch.jsonl", **fields) -> None:
    at = datetime.now().astimezone().isoformat(timespec="seconds")
    with (folder / journal).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"time": at, "event": event, **fields}, ensure_ascii=False) + "\n")
    print(at, event, fields, flush=True)


def supervise(folder: Path, command: list[str], instance: int = 0) -> int:
    """Restart only a worker whose process has actually exited unexpectedly."""
    journal = "batch-supervisor.jsonl"
    stop = folder / "stop"
    with process_lock(OUTPUT_ROOT / f"MuMu-{instance}-autoplay.lock", f"已有自动运行脚本在管理 MuMu 实例 {instance}"):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "batch-supervisor.pid").write_text(f"{os.getpid()}\n", encoding="ascii")
        read_journal(folder / journal, repair_tail=True)
        delay = 2
        while not stop.exists():
            started = time.monotonic()
            with subprocess.Popen(command) as worker:
                append(folder, "启动实盘进程", journal=journal, pid=worker.pid)
                try:
                    code = worker.wait()
                except KeyboardInterrupt:
                    stop.touch()
                    append(folder, "收到停止请求", journal=journal, pid=worker.pid)
                    worker.terminate()
                    worker.wait()
                    return 130
            append(folder, "实盘进程退出", journal=journal, pid=worker.pid, exit_code=code)
            if stop.exists():
                return 0
            if code in (0, 2, 130):
                return code
            if (code & 0xFFFFFFFF) == 0xC000013A:
                return 130
            if time.monotonic()-started >= 300:
                delay = 2
            append(folder, "等待重启实盘", journal=journal, seconds=delay)
            wake = time.monotonic()+delay
            while not stop.exists() and (remaining := wake-time.monotonic()) > 0:
                time.sleep(min(1, remaining))
            delay = min(60, delay*2)
    return 0


def entry_evidence(folder: Path, frame, label: str) -> str:
    evidence = folder / "进场"
    evidence.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path = evidence / f"{timestamp}-{label}.png"
    cv2.imencode(".png", frame)[1].tofile(path)
    return path.relative_to(folder).as_posix()


def matched_lobby_delta(before: dict | None, after: dict | None) -> int | None:
    if not before or not after:
        return None
    wallet_before, wallet_after = before.get("wallet"), after.get("wallet")
    net_before, net_after = before.get("displayed_net_earnings"), after.get("displayed_net_earnings")
    if not all(type(amount) is int for amount in (wallet_before, wallet_after, net_before, net_after)):
        return None
    delta = wallet_after-wallet_before
    return delta if delta == net_after-net_before else None


def read_journal(path: Path, *, repair_tail: bool = False) -> list[dict]:
    if not path.is_file():
        return []
    raw = path.read_bytes()
    end = raw.rfind(b"\n") + 1
    rows = [json.loads(line) for line in raw[:end].splitlines() if line.strip()]
    tail = raw[end:]
    if not tail:
        return rows
    try:
        rows.append(json.loads(tail))
    except ValueError:
        if repair_tail:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            backup = path.with_name(f"{path.stem}-未写完-{stamp}.jsonl")
            with backup.open("xb") as stream:
                stream.write(tail)
            with path.open("r+b") as stream:
                stream.truncate(end)
        return rows
    if repair_tail:
        with path.open("ab") as stream:
            stream.write(b"\n")
    return rows


def choose_room(wallet: int | None, elite_floor: int, *, previous_room: str | None = None,
                royal_entry: int | None = None, royal_stay: int | None = None) -> str | None:
    if type(wallet) is not int or wallet < 0:
        return None
    if royal_entry is not None and (wallet >= royal_entry or (
        previous_room == "富豪场" and royal_stay is not None and wallet >= royal_stay
    )):
        return "富豪场"
    return "新贵场" if wallet >= elite_floor else "大众场"


def prior_net(folders: tuple[Path, ...]) -> tuple[int, int, int, list[int | None]]:
    profit = confirmed = count = 0
    recovered_amounts = []
    for folder in folders:
        settled = {}
        records = read_journal(folder / "batch.jsonl")
        for row in records:
            if row["event"] == "完成一局" or (row["event"] == "补核一局净收益" and row["folder"] in settled):
                settled[row["folder"]] = (row.get("settlement") or {}).get("my_delta")
        amounts = [amount for amount in settled.values() if type(amount) is int]
        profit += sum(amounts)
        confirmed += len(amounts)
        count += len(settled)
        recovered_amounts.extend(recovery_balances(folder, records, settled).values())
    return profit, confirmed, count, recovered_amounts


def goal_totals(profit: int, confirmed: int, count: int, recoveries: list[int | None]) -> dict:
    amounts = [amount for amount in recoveries if amount is not None]
    recovered_profit = sum(amounts)
    missing = len(recoveries) - len(amounts)
    total = profit + recovered_profit
    return {"confirmed_rounds": confirmed, "profit": total, "settlement_profit": profit,
            "recovered_balance_count": len(amounts), "recovered_balance_profit": recovered_profit,
            "unreconciled_interruptions": missing,
            "target_reached": confirmed == count and missing == 0 and total >= COIN_TARGET}


@dataclass(frozen=True)
class MatchReceipt:
    settlement: dict | None
    picture: str | None
    before: dict | None
    after: dict | None


def saved_summary(folder: Path) -> dict:
    try:
        return json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}


def read_receipt(folder: Path) -> MatchReceipt:
    summary = saved_summary(folder)
    result, picture = summary.get("settlement"), summary.get("settlement_frame")
    before, after = summary.get("lobby_bankroll_start"), summary.get("lobby_bankroll_return")
    skip_pressed = bool(summary.get("settlement_skip_sent"))
    if not skip_pressed and result and complete_settlement(result) and picture and (folder / picture).is_file() and before and after:
        return MatchReceipt(result, picture, before, after)
    latest_good = None
    latest_ready = False
    next_pressed = False
    round_started = False
    for row in read_journal(folder / "events.jsonl"):
        round_started |= row.get("phase") in PLAYED_PHASE_VALUES
        if row.get("phase") == Stage.SETTLEMENT.value:
            if row.get("action") == "点击 下一步加速结算":
                skip_pressed = True
                if not latest_ready:
                    latest_good = None
            settlement, image = row.get("settlement"), row.get("image")
            ready = row.get("settlement_ready")
            if (settlement and complete_settlement(settlement) and image and (folder / image).is_file()
                    and (ready is True or (ready is None and not skip_pressed))):
                latest_good = settlement, image
                latest_ready = ready is True
            next_pressed |= row.get("action") in ("点击 下一步", "重试 下一步")
        if row.get("phase") == Stage.LOBBY.value and (lobby := row.get("lobby_bankroll")) and lobby.get("wallet") is not None:
            if round_started:
                after = lobby
            else:
                before = lobby
    if skip_pressed:
        result, picture = None, None
    if latest_good and (next_pressed or latest_good[0].get("my_delta") is not None):
        result, picture = latest_good
    valid = result and complete_settlement(result) and picture and (folder / picture).is_file()
    return MatchReceipt(result if valid else None, picture if valid else None, before, after)


def join_receipts(original: MatchReceipt, continuation: MatchReceipt, recovery_folder: str) -> MatchReceipt:
    after = original.after or continuation.after or continuation.before
    if continuation.settlement and continuation.picture:
        picture = (Path("..") / recovery_folder / continuation.picture).as_posix()
        return MatchReceipt(continuation.settlement, picture, original.before, after)
    return replace(original, after=after)


def recorded_lobby_snapshot(folder: Path, lobby: dict | None) -> bool:
    if not lobby:
        return False
    return any(row.get("phase") == Stage.LOBBY.value and row.get("image")
               and (folder / row["image"]).is_file()
               and matched_lobby_delta(lobby, row.get("lobby_bankroll")) == 0
               for row in read_journal(folder / "events.jsonl"))


def recovery_balances(folder: Path, records: list[dict], settled) -> dict[str, int | None]:
    """Find screen-backed balance changes for abandoned settlement captures."""
    recoveries = {}
    never_started = {row["folder"] for row in records if row["event"] in ROUND_NEVER_STARTED_EVENTS}
    for i, row in enumerate(records):
        if row["event"] != "已恢复到大厅" or row.get("settlement_verified") is not False:
            continue
        name = row.get("original_folder", row["folder"])
        if name in settled or name in never_started:
            continue
        original = folder / name
        receipt = read_receipt(original)
        delta = None
        if recorded_lobby_snapshot(original, receipt.before):
            after = row.get("lobby_bankroll")
            if not (after and row.get("screenshot") and (folder / row["screenshot"]).is_file()):
                after = receipt.after if recorded_lobby_snapshot(original, receipt.after) else None
            if after is None and row.get("original_folder"):
                continuation = folder / row["folder"]
                returned = read_receipt(continuation).after
                if recorded_lobby_snapshot(continuation, returned):
                    after = returned
            if after is None and i+1 < len(records):
                following = records[i+1]
                # An adjacent same-second start preserves the earlier journal's return balance.
                if following["event"] == "开始一局" and following["time"] == row["time"]:
                    next_folder = folder / following["folder"]
                    next_lobby = read_receipt(next_folder).before
                    if recorded_lobby_snapshot(next_folder, next_lobby):
                        after = next_lobby
            delta = matched_lobby_delta(receipt.before, after)
        if name not in recoveries or delta is not None:
            recoveries[name] = delta
    return recoveries


def first_trial_setup(folder: Path, records: list[dict], start: int, rounds: int, run_id: str) -> dict | None:
    previous = next((row for row in reversed(records) if row.get("run_id") == run_id
                     and row["event"] in ("开始末秒首笔试测", "结束末秒首笔试测")), None)
    if previous:
        return previous if previous["event"] == "开始末秒首笔试测" else None
    arms = [arm for pair in range(rounds//2)
            for arm in (("末秒首笔", "现行首笔") if pair%2 == 0 else ("现行首笔", "末秒首笔"))]
    trial = {"run_id":run_id,"after_completed":start,"until_completed_rounds":start+rounds,
             "arms":arms,**asdict(FirstOffer())}
    append(folder,"开始末秒首笔试测",**trial)
    return trial


def first_trial_assignment(trial: dict | None, completed: int) -> dict | None:
    if trial is None:
        return None
    slot = completed-trial["after_completed"]
    if not 0 <= slot < len(trial["arms"]):
        return None
    return {"run_id":trial["run_id"],"slot":slot+1,"arm":trial["arms"][slot]}


def collect(folder: Path, video_folder: Path, target: int, duration: float, sample: float,
            keep_collecting: bool, *, policy: LivePolicy | None = None, submit_bids: bool = False,
            auto_daily_reward: bool = False, follow_up_rounds: int | None = None,
            native_touch: bool = False, run_id: str | None = None, first_offer_rounds: int | None = None,
            room: str = "大众场", elite_floor: int | None = None, history_folders: tuple[Path, ...] = (),
            elite_bargain_cap: int | None = None, elite_release_config: Path | None = None,
            auto_exit_game: bool = False, royal_entry: int | None = None, royal_stay: int | None = None,
            royal_release_config: Path | None = None, profit_aggression: Aggression = LIVE_PROFIT_AGGRESSION,
            one_elite_trial: bool = False, one_royal_trial: bool = False, royal_trial_role: str | None = None,
            one_public_candidate: Path | None = None, public_zero_trial_pairs: int = 0,
            preferred_roles: dict[str, str] | None = None, room_profit_trial: str | None = None,
            repeat_room_profit_trial: bool = False, device_settings: MuMuSettings | None = None) -> None:
    mumu_root = install_root(device_settings) if device_settings is not None else DEFAULT_ROOT
    mumu_index = device_settings.instance if device_settings is not None else 0
    cv2.setNumThreads(1)
    reader = ScreenReader()
    entry = LobbyEntry()
    preferred_roles = preferred_roles or {}
    history = folder / "batch.jsonl"
    records = read_journal(history, repair_tail=True)
    profit_trial = (RoomProfitTrial.restore(room_profit_trial, royal_entry, records, continued=repeat_room_profit_trial)
                    if room_profit_trial is not None and royal_entry is not None else None)
    trial_policy_version = None
    if profit_trial is not None:
        root = Path(__file__).resolve().parent
        sources = ("mumu_auction.py", "mumu_clue_observer.py", "mumu_clue_sim.py", "mumu_elite_rollout.py",
                   "mumu_final_shadow.py", "mumu_generic_selfplay.py", "mumu_live_policy.py", "mumu_royal_rollout.py")
        trial_policy_version = sha256(b"\0".join((root / name).read_bytes() for name in sources)).hexdigest()
    metric_learner = MetricLearner(folder / "线索数值规则.json")
    public_trial = PublicPolicyTrial(folder, records, run_id, public_zero_trial_pairs) if public_zero_trial_pairs else None
    if public_trial is not None:
        public_trial.save()
    deferred_public = {row["folder"] for row in records if row["event"] in ROUND_NEVER_STARTED_EVENTS}
    public_model_pending = one_public_candidate is not None and not any(
        row.get("public_candidate_trial_id") == run_id and row["folder"] not in deferred_public for row in records)
    trial_room = "新贵场" if one_elite_trial else "富豪场" if one_royal_trial else None
    trial_key = "elite_trial_id" if one_elite_trial else "royal_trial_id"
    trial_pending = trial_room is not None and not any(row.get(trial_key) == run_id for row in records)
    trial_restore_role = next((row.get("restore_role") for row in reversed(records)
                               if row.get("royal_role_change_id")), None) if one_royal_trial else None
    previous_room = next((row.get("room", room) for row in reversed(records) if row["event"] == "完成一局"), None)
    past_profit, past_verified, past_count, past_recoveries = prior_net(history_folders)
    elite_rollout = None
    if elite_release_config is not None:
        from mumu_packaged_policy import EliteRollout

        elite_rollout = EliteRollout(elite_release_config, folder)
    royal_rollout = public_clue_rollout = None
    room_by_match = {row["folder"]: row.get("room", room) for row in records if row["event"] == "开始一局"}
    settlements = {row["folder"]: row.get("settlement") or {} for row in records if row["event"] == "完成一局"}
    assignments = {row["folder"]:row["first_offer_trial"] for row in records
                   if row["event"] == "开始一局" and row.get("first_offer_trial")}
    complete = set(settlements)
    for row in records:
        if row["event"] == "补核一局净收益" and row["folder"] in complete:
            settlements[row["folder"]] = row["settlement"]
    for name, result in settlements.items():
        if result.get("my_delta") is None:
            receipt = read_receipt(folder / name)
            delta = matched_lobby_delta(receipt.before, receipt.after)
            if delta is not None:
                corrected = {**result, "my_delta": delta}
                append(folder, "补核一局净收益", folder=name, settlement=corrected, screenshot=receipt.picture,
                       net_source="大厅余额与累计净收益交叉核对")
                settlements[name] = corrected
    known_net = [result["my_delta"] for result in settlements.values() if type(result.get("my_delta")) is int]
    collected_net, net_count = sum(known_net), len(known_net)
    recovered_balances = recovery_balances(folder, records, complete)

    def record_match(name: str, receipt: MatchReceipt, *, require_lobby: bool = False,
                     recovery_folder: str | None = None, original_finished_at: str | None = None) -> bool:
        nonlocal collected_net, net_count, previous_room
        if name in complete or not receipt.settlement or not complete_settlement(receipt.settlement) or not receipt.picture:
            return False
        lobby_delta = matched_lobby_delta(receipt.before, receipt.after)
        if require_lobby and lobby_delta is None:
            return False
        result = receipt.settlement
        raw_delta = result.get("my_delta")
        source = "结算页识别" if raw_delta is not None else None
        if lobby_delta is not None:
            source = "结算页与大厅一致" if lobby_delta == raw_delta else "大厅余额与累计净收益交叉核对"
            result = {**result, "my_delta": lobby_delta}
        delta = result.get("my_delta")
        count = len(complete)+1
        confirmed = net_count + (type(delta) is int)
        profit = collected_net + (delta if type(delta) is int else 0)
        previous_wallet = (receipt.before or {}).get("wallet")
        current_wallet = (receipt.after or {}).get("wallet")
        wallet_delta = current_wallet-previous_wallet if type(previous_wallet) is int and type(current_wallet) is int else None
        extra = {"room": room_by_match.get(name, room)}
        if recovery_folder:
            extra["recovery_folder"] = recovery_folder
        if original_finished_at:
            extra["original_finished_at"] = original_finished_at
        if assignment := assignments.get(name):
            extra["first_offer_trial"] = assignment
        profit_assignment = profit_trial.check_receipt(name, extra["room"], lobby_delta, delta) if profit_trial else None
        if profit_assignment is not None:
            extra[ROOM_TRIAL_FIELD] = profit_assignment
        summary = saved_summary(folder / name)
        if character := summary.get("lobby_role"):
            extra["character"] = character
        benchmark = public_trial.finish(name, lobby_delta, summary) if public_trial is not None else None
        if benchmark is not None:
            extra[TRIAL_FIELD] = benchmark
        goal = goal_totals(past_profit+profit, past_verified+confirmed, past_count+count,
                           past_recoveries+[amount for match, amount in recovered_balances.items() if match != name])
        append(folder, "完成一局", folder=name, count=count, settlement=result, settlement_screenshot=receipt.picture,
               lobby_bankroll=receipt.after, observed_wallet_delta=wallet_delta, net_source=source,
               raw_settlement_delta=raw_delta, collection_net={"confirmed_rounds": confirmed, "profit": profit,
               "target_reached": confirmed == count and profit >= COIN_TARGET},
               goal_net=goal, **extra)
        if profit_assignment is not None:
            profit_trial.confirm(profit_assignment)
        recovered_balances.pop(name, None)
        if benchmark is not None:
            public_trial.save()
        complete.add(name)
        previous_room = extra["room"]
        net_count, collected_net = confirmed, profit
        if count == target and keep_collecting:
            append(folder, "已达采集目标，继续留在大众场测试", completed=count)
        return True

    tested = set()
    for report in folder.glob("第*局-第*次/summary.json"):
        tested.update(saved_summary(report.parent).get("tested_clues", []))
    attempt_names = [path.name for path in folder.glob("第*局-第*次")]
    attempt_names.extend(row["folder"] for row in records if row["event"] in ("开始一局", "恢复当前对局"))
    attempts = max((match_order(name)[1] for name in attempt_names), default=0)
    pending_round = None
    failed_preflight = None
    unchecked = {}
    recovered_lobbies = {}
    continuations = {}
    for row in records:
        event = row["event"]
        if event == "开始一局":
            pending_round = row["folder"]
        elif event == "已恢复到大厅":
            name = row.get("original_folder", row["folder"])
            if row.get("settlement_verified") is False:
                unchecked.setdefault(name, row["time"])
                if lobby := row.get("lobby_bankroll"):
                    recovered_lobbies[name] = lobby
            pending_round = None
        elif event == "本次采集异常" and row.get("message") == "自动对局须从拍卖大厅开始":
            failed_preflight = pending_round
        elif event in ROUND_NEVER_STARTED_EVENTS:
            unchecked.pop(row["folder"], None)
            if pending_round == row["folder"]:
                pending_round = None
        elif event == "完成一局" and pending_round == row["folder"]:
            pending_round = None
        elif event == "本局未核实结算":
            unchecked[row["folder"]] = row["time"]
        elif event == "恢复当前对局" and row.get("original_folder"):
            continuations.setdefault(row["original_folder"], []).append(row["folder"])
    if pending_round is not None and pending_round == failed_preflight:
        append(folder, "开局前未开始对局", folder=pending_round, reason="匹配前初始画面已离开拍卖大厅")
        pending_round = None
    if pending_round:
        unchecked.setdefault(pending_round, None)
    for name, original_finished_at in unchecked.items():
        if name in complete:
            continue
        receipt = read_receipt(folder / name)
        if receipt.after is None and name in recovered_lobbies:
            receipt = replace(receipt, after=recovered_lobbies[name])
        reconciled = record_match(name, receipt, require_lobby=True, original_finished_at=original_finished_at)
        for continuation in reversed(continuations.get(name, ())):
            if reconciled:
                break
            combined = join_receipts(receipt, read_receipt(folder / continuation), continuation)
            reconciled = record_match(name, combined, require_lobby=True, recovery_folder=continuation,
                                      original_finished_at=original_finished_at)
        if reconciled and pending_round == name:
            pending_round = None
    append(folder, "启动采集", completed=len(complete), target=target, room=room, native_touch_requested=native_touch)
    if elite_floor is not None:
        append(folder, "按余额选场", elite_floor=elite_floor, prior_verified_rounds=past_verified,
               prior_verified_net=past_profit, submit_bids=submit_bids, elite_bargain_cap=elite_bargain_cap,
               royal_entry=royal_entry, royal_stay=royal_stay)
    if profit_trial is not None and not any(row["event"] == ROOM_TRIAL_EVENT and row.get("trial_id") == profit_trial.trial_id
                                            for row in records):
        append(folder, ROOM_TRIAL_EVENT, trial_id=profit_trial.trial_id, room_profit_series=room_profit_trial,
               completed=len(profit_trial.completed), rounds=len(profit_trial.order), room_order=profit_trial.order,
               wallet_band=[profit_trial.entry, profit_trial.upper_wallet], cycle=profit_trial.cycle)
    if policy:
        append(folder, "载入出价策略", model=policy.digest, submit_bids=submit_bids,
               minimum_recorded_rounds=max(MIN_COLLECTION_ROUNDS, target), aggression=policy.aggression.level,
               bid_timing="就绪即提交", preferred_bid_buffer_seconds=PREFERRED_BID_BUFFER_SECONDS)
    if artwork := current_artwork_index():
        append(folder, "载入藏品图案模板", template=str(ARTWORK_TEMPLATES),
               supplement=str(ARTWORK_SUPPLEMENT) if isinstance(artwork, ArtworkFallback) else None,
               recheck_seconds=ARTWORK_RECHECK_SECONDS)
    follow_up_until = None
    if policy and policy.follow_up:
        previous_trial = next((row for row in reversed(records) if run_id and row.get("run_id") == run_id
                               and row["event"] in ("开始后续报价试测", "结束后续报价试测")), None)
        if previous_trial and previous_trial["event"] == "结束后续报价试测":
            policy = replace(policy, follow_up=None)
        elif previous_trial:
            follow_up_until = previous_trial["until_completed_rounds"]
        else:
            if follow_up_rounds is not None:
                follow_up_until = max(len(complete), MIN_COLLECTION_ROUNDS, target) + follow_up_rounds
            append(folder, "开始后续报价试测", **asdict(policy.follow_up), until_completed_rounds=follow_up_until,
                   run_id=run_id)
    first_trial = (first_trial_setup(folder,records,max(len(complete),MIN_COLLECTION_ROUNDS,target),first_offer_rounds,run_id)
                   if first_offer_rounds is not None and policy is not None and run_id else None)
    previous_pause = None
    reward_checked_on = None
    requested_exit = None
    morning_exited = {row.get("day") for row in records if row["event"] == "计划时段已退出游戏"}
    waiting_for_lobby = False
    lobby_wait_reason = None
    next_launch_check = 0.
    launch_timeouts = 0
    next_reward_check = 0.
    role_attempts = set()
    preferred_role_failures: dict[tuple[str, str, str], int] = {}
    stop = folder / "stop"
    while (len(complete) < target or keep_collecting) and not stop.exists():
        if policy and policy.follow_up and follow_up_until is not None and len(complete) >= follow_up_until:
            policy = replace(policy, follow_up=None)
            append(folder, "结束后续报价试测", completed=len(complete), run_id=run_id)
        if first_trial is not None and len(complete) >= first_trial["until_completed_rounds"]:
            append(folder,"结束末秒首笔试测",completed=len(complete),run_id=run_id)
            first_trial = None
        if ((submit_bids or elite_floor is not None) and pending_round is None
                and past_count+len(complete) >= target):
            goal = goal_totals(past_profit+collected_net, past_verified+net_count, past_count+len(complete),
                               past_recoveries+list(recovered_balances.values()))
            if goal["target_reached"]:
                append(folder, "已达到对局净收益目标", count=past_verified+net_count, profit=goal["profit"], goal_net=goal)
                break
        now = datetime.now()
        waiting = pause_until(now, duration)
        if auto_exit_game and PAUSE_TIME <= now.time() < RESUME_TIME:
            requested_exit = now.date().isoformat()
        morning_exit = requested_exit == now.date().isoformat() and requested_exit not in morning_exited
        if waiting and not morning_exit:
            if waiting != previous_pause:
                append(folder, "等待恢复", resume_at=waiting.isoformat(timespec="minutes"))
                previous_pause = waiting
            wake = waiting
            reward_start = datetime.combine(now.date(), REWARD_TIME)
            if auto_daily_reward and waiting == reward_start+REFRESH_GRACE and reward_checked_on != now.date():
                if now >= reward_start:
                    reward_checked_on = now.date()
                    evidence = folder.parent / f"每日奖励-{reward_checked_on}"
                    confirmed = watch_period(reader, entry, evidence, reward_start, waiting, stop=stop)
                    append(folder, "奖励时段处理结果", confirmed=confirmed, evidence=str(evidence.resolve()))
                    continue
                wake = reward_start
            time.sleep(min(20, max(0, (wake-datetime.now()).total_seconds())))
            continue
        previous_pause = None
        connected = False
        try:
            serial, version = DEFAULT_SERIAL, "15.0"
            if device_settings is not None:
                connection = resolve_connection(device_settings, mumu_root)
                serial, version = connection.serial, connection.version
            with MuMu(mumu_root, serial, mumu_index, native_touch=native_touch, android_version=version) as device:
                connected = True
                launch_timeouts = 0
                frame = device.screenshot()
                texts = reader.read(frame)
                screen = recognize(frame, texts)
                stage = screen.stage
                clue_overlay = stage is Stage.UNKNOWN and clue_close_button(frame) and bool(clue_tabs(frame, texts)[1])
                in_round = stage in ACTIVE_STAGES or clue_overlay
                recovery = pending_round is not None and in_round
                current = datetime.now()
                scheduled_pause = pause_until(current, duration)
                if auto_exit_game and PAUSE_TIME <= current.time() < RESUME_TIME:
                    requested_exit = current.date().isoformat()
                    morning_exit = requested_exit not in morning_exited
                orphaned_round = morning_exit and pending_round is None and in_round
                if morning_exit and pending_round is None and not orphaned_round:
                    running = device.adb_run("shell", "pidof", GAME_PACKAGE, check=False)
                    if not running or can_close_game(stage, entry.inspect(frame, texts), clue_overlay):
                        if running:
                            fresh = device.screenshot()
                            fresh_text = reader.read(fresh)
                            fresh_stage = recognize(fresh, fresh_text).stage
                            fresh_overlay = fresh_stage is Stage.UNKNOWN and clue_close_button(fresh) and bool(clue_tabs(fresh, fresh_text)[1])
                            if not can_close_game(fresh_stage, entry.inspect(fresh, fresh_text), fresh_overlay):
                                continue
                            close_game(device)
                        append(folder, "计划时段已退出游戏", day=requested_exit,
                               screenshot=entry_evidence(folder, frame, "晨间退出游戏"),
                               resume_at=datetime.combine(current.date(), RESUME_TIME).isoformat(timespec="minutes"))
                        morning_exited.add(requested_exit)
                        continue
                reward_visible = reward_present(texts) and stage is not Stage.SETTLEMENT_COINS
                if (auto_daily_reward and reward_visible and (not scheduled_pause or morning_exit)
                        and time.monotonic() >= next_reward_check):
                    reward_day = (current-timedelta(hours=REWARD_TIME.hour)).date()
                    evidence = folder.parent / f"每日奖励-{reward_day}" / "恢复后提示"
                    evidence.mkdir(parents=True, exist_ok=True)
                    deadline = current + timedelta(seconds=75)
                    clock_pause = datetime.combine(current.date(), PAUSE_TIME)
                    if current < clock_pause:
                        deadline = min(deadline, clock_pause)
                    confirmed = watch(device, reader, evidence, deadline, stop=stop)
                    next_reward_check = time.monotonic() + 45
                    append(folder, "恢复后奖励提示处理结果", confirmed=confirmed, evidence=str(evidence.resolve()))
                    continue
                login_conflict = concurrent_login_notice(texts)
                drain = morning_exit and (recovery or orphaned_round or stage is Stage.LOBBY)
                blocked = reward_visible or login_conflict or (morning_exit and not drain) or (scheduled_pause and not drain)
                if not blocked and stage is Stage.ACTION_UNAVAILABLE and not (recovery or orphaned_round):
                    if screen.button and same_button(frame, device.screenshot(), screen.button):
                        device.tap(screen.button)
                        append(folder, "关闭操作状态提示", screenshot=entry_evidence(folder, frame, "操作状态提示"))
                    time.sleep(1.2)
                    continue
                if not blocked and pending_round is None and stage in SETTLEMENT_PHASES:
                    if screen.button and same_button(frame, device.screenshot(), screen.button):
                        device.tap(screen.button)
                        append(folder, "继续已在进行的结算", button=screen.button,
                               screenshot=entry_evidence(folder, frame, "继续结算"))
                    time.sleep(1.2)
                    continue
                if not blocked and stage is Stage.UNKNOWN and not clue_overlay:
                    previous_step = entry.last_step
                    if step := entry.advance(device, reader, frame, texts):
                        if step != previous_step:
                            waiting_for_lobby = False
                        append(folder, "进场", step=step.name, xy=[step.x, step.y] if step.x is not None else None,
                               screenshot=entry_evidence(folder, frame, step.name))
                        time.sleep(1.2)
                        continue
                if blocked or (stage is not Stage.LOBBY and not recovery and not orphaned_round):
                    reason = "游戏账号在其他地方登录" if login_conflict else None
                    if not waiting_for_lobby or reason != lobby_wait_reason:
                        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                        name = f"等待大厅-{stamp}.png"
                        cv2.imencode(".png", frame)[1].tofile(folder / name)
                        append(folder, "等待拍卖大厅", stage=stage.value, screenshot=name,
                               reason=reason,
                               visible_labels=[t.label for t in texts if t.confidence >= .85])
                    waiting_for_lobby = True
                    lobby_wait_reason = reason
                    time.sleep(2 if time.monotonic()-entry.last_tap < 45 else 12)
                    continue
                if stage is Stage.LOBBY and entry.last_step:
                    append(folder, "已进入拍卖大厅", screenshot=entry_evidence(folder, frame, "拍卖大厅"))
                    entry.last_step = None
                if pending_round and stage is Stage.LOBBY:
                    receipt = read_receipt(folder / pending_round)
                    lobby = lobby_bankroll(texts)
                    receipt = replace(receipt, after=receipt.after or lobby)
                    reconciled = record_match(pending_round, receipt, require_lobby=True)
                    evidence = {} if reconciled else {"lobby_bankroll": lobby,
                        "screenshot": entry_evidence(folder, frame, "恢复大厅对账")}
                    append(folder, "已恢复到大厅", folder=pending_round, settlement_verified=reconciled, **evidence)
                    if not reconciled:
                        recovered_balances = recovery_balances(folder, read_journal(folder / "batch.jsonl"), complete)
                    pending_round = None
                    continue
                balance = lobby_bankroll(texts).get("wallet") if not (recovery or orphaned_round) and elite_floor is not None else None
                room_trial = (trial_pending and not (recovery or orphaned_round) and stage is Stage.LOBBY
                              and type(balance) is int)
                elite_trial = room_trial and trial_room == "新贵场"
                royal_trial = room_trial and trial_room == "富豪场"
                if one_royal_trial and royal_trial_role is not None and stage is Stage.LOBBY and not recovery:
                    selected = lobby_role(texts)
                    if royal_trial and selected != royal_trial_role:
                        if selected is None:
                            time.sleep(1)
                            continue
                        from mumu_character import change_role

                        trial_restore_role = trial_restore_role or selected
                        append(folder, "准备富豪场试用角色", royal_role_change_id=run_id, restore_role=trial_restore_role,
                               trial_role=royal_trial_role)
                        if not change_role(device, reader, royal_trial_role, expected_current=selected):
                            append(folder, "富豪场单局试用未开始", royal_trial_id=run_id, reason="试用角色未核实")
                            trial_pending = False
                        continue
                    if not trial_pending and trial_restore_role is not None and selected is not None:
                        from mumu_character import change_role

                        restored = selected == trial_restore_role or change_role(device, reader, trial_restore_role,
                                                                                   expected_current=selected)
                        append(folder, "富豪试用后恢复角色", royal_role_change_id=run_id,
                               restore_role=None, expected_role=trial_restore_role, confirmed=restored)
                        trial_restore_role = None
                        continue
                profit_assignment = None
                if (profit_trial is not None and not room_trial and type(balance) is int
                        and royal_entry is not None and balance >= royal_entry):
                    if profit_trial.finished and repeat_room_profit_trial:
                        from mumu_live_status import room_profit_status

                        previous = room_profit_status(folder, read_journal(history), profit_trial.trial_id)
                        profit_trial = next_profit_trial(room_profit_trial, profit_trial, royal_entry, previous or {})
                        append(folder, ROOM_TRIAL_EVENT, trial_id=profit_trial.trial_id,
                               room_profit_series=room_profit_trial, completed=0, rounds=len(profit_trial.order),
                               room_order=profit_trial.order, wallet_band=[profit_trial.entry, profit_trial.upper_wallet],
                               cycle=profit_trial.cycle, evidence_trial=(previous or {}).get("id"),
                               preferred_room=(previous or {}).get("preferred_for_next_cycle"))
                    profit_assignment = profit_trial.next_round(balance)
                match_room = (room_by_match.get(pending_round, room) if recovery else
                              trial_room if room_trial else
                              profit_assignment["room"] if profit_assignment is not None else
                              room if elite_floor is None or orphaned_round else choose_room(
                                  balance, elite_floor, previous_room=previous_room, royal_entry=royal_entry, royal_stay=royal_stay))
                if match_room is None:
                    if lobby_wait_reason != "选场余额待核对":
                        append(folder, "等大厅余额清晰后选场", screenshot=entry_evidence(folder, frame, "等待选场余额"))
                        lobby_wait_reason = "选场余额待核对"
                    time.sleep(2)
                    continue
                preferred_role = preferred_roles.get(match_room)
                if preferred_role and match_room == "大众场" and public_trial is not None and not public_trial.finished:
                    trial_assignment = next(iter(public_trial.starts.values()), {})
                    preferred_role = trial_assignment.get("role")
                if preferred_role and stage is Stage.LOBBY and not (recovery or orphaned_round or room_trial):
                    selected = lobby_role(texts)
                    if selected != preferred_role:
                        request = match_room, selected or "", preferred_role
                        failures = preferred_role_failures.get(request, 0)
                        if failures < 3:
                            from mumu_character import change_role

                            changed = selected is not None and change_role(
                                device, reader, preferred_role, expected_current=selected)
                            append(folder, "按场次切换角色已核实" if changed else "按场次切换角色未核实",
                                   room=match_room, previous_role=selected, role=preferred_role)
                            if changed:
                                preferred_role_failures.pop(request, None)
                            else:
                                preferred_role_failures[request] = failures+1
                                time.sleep(2)
                            continue
                preferred_role_failures.clear()
                waiting_for_lobby = False
                lobby_wait_reason = None
                try:
                    record_video = load_settings().record_video
                except (OSError, ValueError, TypeError) as error:
                    append(folder, "控制面板配置无法读取，按默认录制", reason=str(error))
                    record_video = True
                attempts += 1
                report = folder / f"第{len(complete)+1:02d}局-第{attempts:02d}次"
                chosen_policy = policy
                bargain_policy, elite_status, royal_status, clue_guide = None, None, None, None
                public_candidate_match = public_model_pending and not (recovery or orphaned_round) and match_room == "大众场"
                public_assignment = None
                if not (recovery or orphaned_round) and match_room == "新贵场" and elite_bargain_cap is not None:
                    if elite_rollout is not None:
                        try:
                            bargain_policy, elite_status = elite_rollout.policy(elite_bargain_cap, read_journal(history),
                                                                               role=lobby_role(texts) or "通用角色")
                        except (OSError, ValueError, KeyError, IndexError, RuntimeError, ImportError) as error:
                            append(folder, "续训模型暂不能加载", reason=str(error))
                            if elite_rollout.maximize_profit:
                                from mumu_live_policy import ProfitRoundPolicy

                                bargain_policy = ProfitRoundPolicy(None, opening=BargainRoundPolicy.OPENING,
                                                                    step=BargainRoundPolicy.STEP, jump=BargainRoundPolicy.JUMP,
                                                                    entry_fee=elite_rollout.entry_fee)
                            elif elite_rollout.require_floor:
                                bargain_policy = BargainRoundPolicy(0)
                    if bargain_policy is None:
                        bargain_policy = BargainRoundPolicy(elite_bargain_cap)
                if elite_trial:
                    trial_guide = getattr(bargain_policy, "guide", None)
                    comparison = getattr(trial_guide, "clue_review", None)
                    if comparison is None:
                        append(folder, "新贵场单局试用未开始", elite_trial_id=run_id, reason="候选线索模型不可用")
                        trial_pending = False
                        attempts -= 1
                        continue
                    digest, candidate_agent = comparison
                    trial_guide.clue_review = trial_guide.model_digest, trial_guide.agent
                    trial_guide.agent, trial_guide.model_digest = candidate_agent, digest
                if not (recovery or orphaned_round) and match_room == "富豪场" and royal_entry is not None:
                    bargain_policy = OpeningOnlyPolicy()
                    if royal_trial:
                        royal_status = {"stage":"单局采集，仅无人报价时允许起拍价"}
                    elif royal_release_config is not None:
                        try:
                            if royal_rollout is None:
                                from mumu_royal_rollout import RoyalRollout

                                royal_rollout = RoyalRollout(royal_release_config, folder)
                            bargain_policy, royal_status = royal_rollout.policy(
                                role=lobby_role(texts) or "通用角色", wallet=balance)
                        except (OSError, ValueError, KeyError, IndexError, RuntimeError, ImportError) as error:
                            append(folder, "富豪场模型暂不能加载", reason=str(error))
                public_config = folder/"大众场模型发布配置.json"
                if not (recovery or orphaned_round) and match_room == "大众场" and public_config.is_file():
                    try:
                        if public_clue_rollout is None:
                            from mumu_packaged_policy import PublicClueRollout

                            public_clue_rollout = PublicClueRollout(public_config, folder)
                        clue_guide = public_clue_rollout.guide(AUTOPLAY_RECORDS, lobby_role(texts) or "通用角色",
                                                             trial_model=one_public_candidate if public_candidate_match else None)
                        if public_clue_rollout.maximize_profit:
                            from mumu_auction import BID_JUMP, BID_STEP
                            from mumu_auction_sim import DEFAULT_OPENING
                            from mumu_live_policy import ProfitRoundPolicy

                            reply_profiles = None
                            if public_candidate_match:
                                from mumu_reply_windows import calibrated_pair, room_replies

                                replies = room_replies((folder,), "大众场", DEFAULT_OPENING, BID_STEP)
                                reply_profiles = calibrated_pair(replies[-60:])
                            bargain_policy = ProfitRoundPolicy(clue_guide, opening=DEFAULT_OPENING, step=BID_STEP, jump=BID_JUMP,
                                                               reply_profiles=reply_profiles, restrict_final_bid=
                                                               public_clue_rollout.data.get("restrict_final_bid", True))
                    except (OSError, ValueError, KeyError, IndexError, RuntimeError, ImportError, StopIteration) as error:
                        append(folder, "大众场线索模型暂不能加载", reason=str(error))
                        if public_candidate_match:
                            raise RuntimeError("下一局的大众场候选模型无法加载") from error
                if public_candidate_match and bargain_policy is None:
                    raise RuntimeError("下一局缺少大众场收益模型配置")
                if getattr(bargain_policy, "maximize_profit", False):
                    bargain_policy.aggression = profit_aggression
                    if bargain_policy.guide is not None:
                        bargain_policy.guide.set_bid_style(profit_aggression)
                role_status = royal_status if match_room == "富豪场" else elite_status
                if role_status and role_status.get("awaiting_training"):
                    raise ValueError(f"{match_room}缺少已发布的模型，请检查模型文件")
                if (not preferred_role and role_status and (suggested := role_status.get("suggested_role"))
                        and suggested != "佩洛伊斯"
                        and lobby_role(texts) == "佩洛伊斯"):
                    request = (match_room, role_status.get("trained_model"), suggested)
                    if request not in role_attempts:
                        from mumu_character import change_role

                        role_attempts.add(request)
                        changed = change_role(device, reader, suggested)
                        append(folder, "角色切换已核实" if changed else "角色切换未核实", room=match_room, role=suggested)
                        continue
                if recovery:
                    append(folder, "恢复当前对局", folder=report.name, original_folder=pending_round,
                           record_video=record_video)
                elif orphaned_round:
                    append(folder, "晨间收尾已在进行的对局", folder=report.name)
                else:
                    assigned = first_trial_assignment(first_trial,len(complete)) if match_room == "大众场" else None
                    if assigned is not None:
                        assignments[report.name] = assigned
                        if assigned["arm"] == "末秒首笔":
                            chosen_policy = replace(policy,first_offer=FirstOffer(first_trial["seconds"],first_trial["confirm_seconds"]))
                    room_by_match[report.name] = match_room
                    active_guide = getattr(bargain_policy, "guide", None) or clue_guide
                    clue_model = getattr(active_guide, "model_digest", None)
                    comparison = getattr(active_guide, "clue_review", None)
                    if profit_assignment is not None and lobby_role(texts) != preferred_role:
                        profit_assignment = None
                    if public_trial is not None and match_room == "大众场" and not public_candidate_match:
                        public_assignment = public_trial.assign(report.name, lobby_role(texts), clue_model,
                                                                 clue_recheck="独立帧确认数值，点击复核时间与卡片文字")
                    zero_spend = public_assignment is not None and public_assignment["arm"] == ZERO
                    append(folder, "开始一局", folder=report.name, character=lobby_role(texts), room=match_room,
                           record_video=record_video,
                           **({trial_key:run_id} if room_trial else {}),
                           **({ROOM_TRIAL_FIELD:profit_assignment, "room_trial_policy_version":trial_policy_version}
                              if profit_assignment is not None else {}),
                           **({"public_candidate_trial_id":run_id, "public_candidate_model":str(one_public_candidate),
                               "public_candidate_reply_calibration":bargain_policy.reply_profiles is not None} if public_candidate_match else {}),
                           **({TRIAL_FIELD:public_assignment} if public_assignment is not None else {}),
                           **({"wallet": balance, "elite_floor": elite_floor} if elite_floor is not None else {}),
                           **({"clue_model":clue_model} if clue_model is not None and not zero_spend else {}),
                           **({"clue_comparison_model":comparison[0]} if comparison is not None else {}),
                           **({"clue_price_limits":{"buy_below":live_clue_buy_multiplier(match_room),
                                                     "auction_below":LIVE_AUCTION_MULTIPLIER}}
                              if clue_guide is not None or getattr(bargain_policy, "guide", None) is not None else {}),
                           **({"public_value_estimator":"图鉴与往局价值，参考价只用下界"}
                              if getattr(clue_guide,"reference_lower_only",False) else {}),
                           **({"profit_aggression":bargain_policy.aggression.level,
                               "profit_entry_fee":bargain_policy.entry_fee,
                               "profit_value_error_samples":len(getattr(bargain_policy.guide,"value_errors",())),
                               "profit_first_bid_risk_guard":bargain_policy.guard_first_bid,
                               "profit_rebid_loss_risk_limit":bargain_policy.rebid_loss_risk_limit,
                               "profit_final_bid_window":bargain_policy.window_seconds if bargain_policy.restrict_final_bid else None}
                              if getattr(bargain_policy,"maximize_profit",False) else {}),
                           **({"elite_rollout":elite_status} if elite_status is not None else {}),
                           **({"royal_rollout":royal_status} if royal_status is not None else {}),
                           **({"first_offer_trial":assigned} if assigned else {}))
                    if profit_assignment is not None:
                        profit_trial.start(report.name, profit_assignment)
                    if room_trial:
                        trial_pending = False
                    if public_candidate_match:
                        public_model_pending = False
                    pending_round = report.name
                round_policy = None if recovery or orphaned_round or chosen_policy is None or match_room != "大众场" else RoundPolicy(
                    chosen_policy, submit=submit_bids and past_count+len(complete) >= max(MIN_COLLECTION_ROUNDS, target)
                )
                if bargain_policy is not None:
                    round_policy = bargain_policy
                zero_spend = public_assignment is not None and public_assignment["arm"] == ZERO
                if zero_spend:
                    round_policy = clue_guide = None
                with Trace(report, match_room != "大众场", video_path=video_folder / report.name / "round.avi",
                           room=match_room, learned_metrics=metric_learner.rules(match_room), record_video=record_video) as trace:
                    trace.clue_review = getattr(getattr(round_policy, "guide", None), "clue_review_results", None)
                    trace.clue_withdrawal_review = getattr(getattr(round_policy, "guide", None), "withdrawal_review_results", None)
                    try:
                        finished = free_research(device, reader, trace, duration, sample, 0 if recovery or orphaned_round else 3,
                                                 True, tested=tested, resume=recovery or orphaned_round, policy=round_policy, any_role=True,
                                                 can_match=lambda: not stop.exists() and pause_until(datetime.now(), duration) is None,
                                                 allow_clue_spending=not zero_spend, clue_guide=clue_guide)
                    finally:
                        trace.touch_transport = device.touch_transport
                        trace.touch_send_ms = device.tap_latencies_ms
                if trace.recording_verification and not trace.recording_verification["readable"]:
                    append(folder, "录像校验异常", folder=report.name, verification=trace.recording_verification)
                receipt = MatchReceipt(trace.settlement, trace.settlement_frame, trace.lobby_start, trace.lobby_return)
                if trace.match_opening_deferred:
                    append(folder, trace.match_opening_deferred, folder=report.name)
                    if public_assignment is not None:
                        public_trial.starts.pop(report.name, None)
                        public_trial.save()
                    if public_candidate_match:
                        public_model_pending = True
                    pending_round = None
                    continue
                if orphaned_round:
                    append(folder, "晨间收尾结果", folder=report.name, reached_lobby=finished, settlement=receipt.settlement)
                    continue
                if recovery:
                    original = read_receipt(folder / pending_round)
                    evidence = join_receipts(original, receipt, report.name)
                    reconciled = record_match(pending_round, evidence, require_lobby=True, recovery_folder=report.name)
                    if finished or reconciled:
                        append(folder, "已恢复到大厅", folder=report.name, original_folder=pending_round,
                               settlement_verified=reconciled)
                        if not reconciled:
                            recovered_balances = recovery_balances(folder, read_journal(folder / "batch.jsonl"), complete)
                        pending_round = None
                    else:
                        append(folder, "本次恢复未完成", folder=report.name, original_folder=pending_round)
                    continue
                if finished and receipt.settlement and receipt.settlement.get("my_delta") is None and receipt.after is None:
                    returned = device.screenshot()
                    returned_text = reader.read(returned)
                    if recognize(returned, returned_text).stage is Stage.LOBBY:
                        receipt = replace(receipt, after=lobby_bankroll(returned_text))
                if record_match(report.name, receipt, require_lobby=not finished):
                    pending_round = None
                else:
                    append(folder, "本局未核实结算", folder=report.name)
                    if not keep_collecting and match_room != "大众场" and (finished or trace.settlement is not None):
                        break
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            append(folder, "本次采集异常", message=str(error))
            if isinstance(error, NativeTouchError):
                native_touch = False
                append(folder, "后续触控改为 ADB")
            if not connected and time.monotonic() >= next_launch_check:
                next_launch_check = time.monotonic()+30
                try:
                    if morning_exit:
                        if launcher_state(mumu_root, mumu_index).get("is_process_started") is False:
                            append(folder, "计划时段已退出游戏", day=requested_exit, reason="模拟器已停止")
                            morning_exited.add(requested_exit)
                        continue
                    if start_if_stopped(mumu_root, mumu_index):
                        append(folder, "启动 MuMu 实例", instance=mumu_index)
                    launch_timeouts = 0
                except subprocess.TimeoutExpired as launch_error:
                    append(folder, "检查 MuMu 启动状态异常", message=str(launch_error))
                    launch_timeouts = launch_timeouts + 1 if launch_error.cmd[-1] == "launch" else 0
                    if launch_timeouts == 2:
                        launch_timeouts = 0
                        try:
                            if restart_idle_launcher(mumu_root):
                                append(folder, "已重启无运行实例的 MuMu 管理器")
                                next_launch_check = 0.
                        except (OSError, ValueError, subprocess.SubprocessError) as recovery_error:
                            append(folder, "重启 MuMu 管理器失败", message=str(recovery_error))
                except (OSError, ValueError, subprocess.SubprocessError) as launch_error:
                    launch_timeouts = 0
                    append(folder, "检查 MuMu 启动状态异常", message=str(launch_error))
            time.sleep(12)
    append(folder, "采集结束", completed=len(complete), target=target)


def main() -> int:
    parser = argparse.ArgumentParser(description="自动录制并收集指定场次的结算")
    parser.add_argument("--autoplay", action="store_true", help="持续运行并在异常退出后重启，逐局录像、领取奖励和按计划暂停")
    parser.add_argument("--panel-device", action="store_true", help="使用控制台保存的 MuMu 安装目录、实例和 ADB 设置")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-id", help=argparse.SUPPRESS)
    parser.add_argument("--count", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--video-dir", type=Path)
    parser.add_argument("--room", choices=("大众场", "新贵场", "富豪场"), default="大众场", help="录像采集场次")
    parser.add_argument("--elite-floor", type=int, help="余额达到该值开新贵场，低于该值开大众场")
    parser.add_argument("--royal-entry", type=int, help="本金达到该值时进入富豪场")
    parser.add_argument("--royal-stay", type=int, help="进入富豪场以后，余额不低于该值就留场")
    parser.add_argument("--royal-release-config", type=Path, help="富豪场采集后续训并分阶段放宽报价的配置")
    bid_mode = parser.add_mutually_exclusive_group()
    bid_mode.add_argument("--no-bids", action="store_true", help="所有场次只走对局流程和录制，不提交报价")
    bid_mode.add_argument("--elite-bargain-cap", type=int, help="新贵场最低价不高于此金额时最多确认一次")
    parser.add_argument("--elite-release-config", type=Path, help="按实盘局数和已验证回执启用续训模型")
    room_trial = parser.add_mutually_exclusive_group()
    room_trial.add_argument("--one-elite-trial", action="store_true", help="仅下一局选择新贵场并使用候选线索模型")
    room_trial.add_argument("--one-royal-trial", action="store_true", help="仅下一局尝试富豪场，结算后恢复按余额选场")
    room_trial.add_argument("--room-profit-trial", metavar="ID", help="新贵和富豪按同本金窗口交错对照16局")
    parser.add_argument("--repeat-room-profit-trial", action="store_true", help="对照后优先选择收益更高的场次并持续复验")
    parser.add_argument("--royal-trial-role", help="富豪单局试用角色，结束后恢复原角色")
    parser.add_argument("--one-public-candidate", type=Path, help="只在下一个大众场新对局试用此候选和真实跟价校准")
    parser.add_argument("--public-zero-trial-pairs", type=int, default=0, help="大众场同角色和同权重的实盘零投入对照组数")
    available_roles = sorted(set(ROLE_BY_SKILL.values()))
    parser.add_argument("--public-role", choices=available_roles, help="完成固定角色对照后用于大众场的角色")
    parser.add_argument("--elite-role", choices=available_roles, help="新贵场正式对局优先使用的角色")
    parser.add_argument("--royal-role", choices=available_roles, help="富豪场正式对局优先使用的角色")
    parser.add_argument("--goal-history", type=Path, action="append", default=[], help="计入自动运行目标的既有结算账本所在目录")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--sample", type=float, default=.55)
    parser.add_argument("--keep-collecting", action="store_true", help="达到指定局数后继续大众场测试")
    parser.add_argument("--policy-model", type=Path, help="训练好的盘面线索策略，默认只记录建议")
    parser.add_argument("--policy-report", type=Path, help="与策略对应的训练和留出验证报告")
    parser.add_argument("--policy-layout-audit", type=Path, help="策略训练用的结算盘面报告")
    parser.add_argument("--policy-records", type=Path, help="大众场策略的原始录像目录")
    parser.add_argument("--submit-model-bids", action="store_true", help="达到采集目标后按策略用免费线索并提交出价")
    parser.add_argument("--auto-daily-reward", action="store_true", help="在 04:00 暂停匹配并处理每日奖励")
    parser.add_argument("--native-touch", action="store_true", help="使用 MuMu 原生触控，启动时校验显示坐标")
    parser.add_argument("--follow-up-reserve", type=int, help="启用最后 5 秒内的第二笔报价，并从估值扣除该余量")
    parser.add_argument("--follow-up-minimum-only", action="store_true", help="余量足够时第二笔只提交当时的最低价")
    parser.add_argument("--follow-up-confirm-seconds", type=int, choices=range(1, 6),
                        help="先预填第二笔最低价，最后指定秒数内才确认")
    parser.add_argument("--follow-up-rounds", type=int, help="完成这些试测局数后自动恢复单次确认")
    parser.add_argument("--first-offer-rounds", type=int, help="交替试测末秒首笔和现行首笔，共计偶数局")
    parser.add_argument("--aggression", type=int, default=50, help="最终报价激进度 0 到 100，50 沿用现行策略")
    parser.add_argument("--profit-aggression", type=int, choices=range(40, 61), metavar="40–60",
                        default=LIVE_PROFIT_AGGRESSION.level, help="平均净收益策略的实盘激进度，默认45")
    args = parser.parse_args()
    try:
        aggression = Aggression(args.aggression)
    except ValueError as error:
        parser.error(str(error))
    if args.autoplay:
        args.count = MIN_COLLECTION_ROUNDS if args.count is None else args.count
        args.output = args.output or AUTOPLAY_RECORDS
        args.keep_collecting = True
        args.submit_model_bids = not args.no_bids and args.elite_bargain_cap is None
        if args.submit_model_bids and not any((args.policy_model, args.policy_report, args.policy_layout_audit)):
            args.policy_model = AUTOPLAY_STATS / "四机器人-真实结算策略.json"
            args.policy_report = AUTOPLAY_STATS / "四机器人-真实结算训练与验证.json"
            args.policy_layout_audit = AUTOPLAY_STATS / "结算盘面-藏品统计.json"
    elif args.count is None or args.output is None:
        parser.error("请指定 --count 和 --output，或使用 --autoplay")
    if args.no_bids:
        args.submit_model_bids = False
    if min(args.count, args.timeout, args.sample) <= 0:
        parser.error("局数和时间须大于零")
    if args.elite_floor is not None and (not args.autoplay or args.elite_floor < 0):
        parser.error("余额选场需要 --autoplay 和非负门槛")
    if args.royal_entry is not None and (args.elite_floor is None or args.royal_stay is None
                                        or not 0 <= args.royal_stay <= args.royal_entry):
        parser.error("富豪场需要同时指定自动选场门槛、入场本金和留场本金")
    if args.room_profit_trial is not None and (
        args.royal_entry is None or not args.elite_floor <= args.royal_entry <= UPPER_WALLET
        or not args.elite_release_config or not args.royal_release_config
        or not args.elite_role or args.elite_role != args.royal_role
    ):
        parser.error("选场净收益对照需要两场本金门槛、模型配置和同一角色")
    if args.repeat_room_profit_trial and args.room_profit_trial is None:
        parser.error("持续复验需要选场对照的标识")
    if args.elite_bargain_cap is not None and (args.elite_floor is None or args.elite_bargain_cap < BargainRoundPolicy.OPENING):
        parser.error("新贵场捡漏需要余额选场和不低于起拍价的报价上限")
    if args.elite_release_config is not None and args.elite_bargain_cap is None:
        parser.error("启用新贵场模型发布需要指定起始捡漏上限")
    if args.one_elite_trial and (not args.autoplay or args.elite_release_config is None):
        parser.error("新贵场单局试用需要自动运行和新贵场模型配置")
    if args.one_royal_trial and (not args.autoplay or args.royal_release_config is None):
        parser.error("富豪场单局试用需要自动运行和富豪场模型配置")
    if args.royal_trial_role and not args.one_royal_trial:
        parser.error("富豪场试用角色需要 --one-royal-trial")
    if ((args.one_public_candidate or args.public_zero_trial_pairs) and not args.autoplay
            or args.public_zero_trial_pairs < 0):
        parser.error("大众场候选和零投入对照需要自动运行，且组数须为非负整数")
    if args.one_public_candidate and not args.one_public_candidate.is_file():
        parser.error("大众场候选模型文件不存在")
    preferred_roles = {room:role for room,role in (("大众场",args.public_role),("新贵场",args.elite_role),
                                                   ("富豪场",args.royal_role)) if role}
    history_folders = tuple(dict.fromkeys(folder.resolve() for folder in args.goal_history))
    if args.output.resolve() in history_folders:
        parser.error("当前账本无需加入历史账本")
    if any(not (folder / "batch.jsonl").is_file() for folder in history_folders):
        parser.error("历史账本目录缺少 batch.jsonl")
    model_inputs = (args.policy_model, args.policy_report, args.policy_layout_audit)
    if args.room != "大众场" and (args.autoplay or any(model_inputs)):
        parser.error("指定高级场时请使用独立录像采集")
    if any(model_inputs) and not all(model_inputs):
        parser.error("策略需要 --policy-model、--policy-report 和 --policy-layout-audit")
    if aggression.level != 50 and not all(model_inputs):
        parser.error("激进度需要指定策略模型")
    if args.submit_model_bids and (not all(model_inputs) or not args.keep_collecting):
        parser.error("提交策略出价需要对应的验证文件和 --keep-collecting")
    if args.follow_up_reserve is not None and (not args.submit_model_bids or args.follow_up_reserve < 0):
        parser.error("后续报价需要启用实盘出价，且预留额须非负")
    if args.follow_up_minimum_only and args.follow_up_reserve is None:
        parser.error("最低后续报价需要 --follow-up-reserve")
    if args.follow_up_confirm_seconds is not None and not args.follow_up_minimum_only:
        parser.error("预填第二笔报价需要 --follow-up-minimum-only")
    if args.follow_up_rounds is not None and (args.follow_up_reserve is None or args.follow_up_rounds < 1):
        parser.error("试测局数须为正数，并指定 --follow-up-reserve")
    if args.first_offer_rounds is not None and (not args.autoplay or args.first_offer_rounds < 2
                                               or args.first_offer_rounds%2 or args.follow_up_reserve is not None):
        parser.error("末秒首笔试测需要 --autoplay、偶数局数及单次确认")
    try:
        device_settings = load_settings().mumu if args.panel_device else None
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
    mumu_index = device_settings.instance if device_settings is not None else 0
    if args.autoplay and not args.worker:
        run_id = args.run_id or f"{os.getpid()}-{time.time_ns()}"
        command = [sys.executable, "-B", "-u", "-X", "utf8", str(Path(__file__).resolve()),
                   *sys.argv[1:], "--worker", "--run-id", run_id]
        try:
            return supervise(args.output, command, mumu_index)
        except (CollectorBusy, OSError) as error:
            parser.error(str(error))
        except KeyboardInterrupt:
            return 130
    try:
        policy = LivePolicy.load(args.policy_model, args.policy_report, args.policy_records or args.output, args.policy_layout_audit
                                ) if all(model_inputs) else None
        if policy and aggression.level != 50:
            policy = replace(policy, aggression=aggression)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    if args.follow_up_reserve is not None:
        if not policy or not policy.strategy.clocked:
            parser.error("后续报价需要已验证的倒计时模型")
        policy = replace(policy, follow_up=FollowUp(args.follow_up_reserve, minimum_only=args.follow_up_minimum_only,
                                                   confirm_seconds=args.follow_up_confirm_seconds))
    if args.first_offer_rounds is not None and (not policy or not policy.strategy.clocked):
        parser.error("末秒首笔试测需要已验证的倒计时模型")
    try:
        with exclusive_control(args.output, mumu_index):
            collect(args.output, args.video_dir or VIDEO_ROOT / args.output.resolve().name,
                    args.count, args.timeout, args.sample, args.keep_collecting,
                    policy=policy, submit_bids=args.submit_model_bids, auto_daily_reward=args.auto_daily_reward,
                    follow_up_rounds=args.follow_up_rounds, native_touch=args.native_touch, run_id=args.run_id,
                    first_offer_rounds=args.first_offer_rounds, room=args.room, elite_floor=args.elite_floor,
                    history_folders=history_folders, elite_bargain_cap=args.elite_bargain_cap,
                    elite_release_config=args.elite_release_config, auto_exit_game=args.autoplay,
                    royal_entry=args.royal_entry, royal_stay=args.royal_stay, royal_release_config=args.royal_release_config,
                    profit_aggression=Aggression(args.profit_aggression), one_elite_trial=args.one_elite_trial,
                    one_royal_trial=args.one_royal_trial, royal_trial_role=args.royal_trial_role,
                    one_public_candidate=args.one_public_candidate, public_zero_trial_pairs=args.public_zero_trial_pairs,
                    preferred_roles=preferred_roles, room_profit_trial=args.room_profit_trial,
                    repeat_room_profit_trial=args.repeat_room_profit_trial, device_settings=device_settings)
    except CollectorBusy as error:
        parser.error(str(error))
    except ValueError as error:
        parser.error(str(error))
    except (OSError, RuntimeError) as error:
        print(str(error), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
