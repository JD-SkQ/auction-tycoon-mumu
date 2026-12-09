"""Watch for the daily reward dialog using only the visible MuMu screen."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, datetime, time as clock_time, timedelta
import json
from pathlib import Path
import subprocess
import time

import cv2

from mumu_auction import DEFAULT_ROOT, DEFAULT_SERIAL, MuMu, ScreenReader, Stage, Text, bid_number, find_text, recognize
from mumu_auction_entry import LobbyEntry, start_if_stopped


REWARD_TIME = clock_time(4)
REFRESH_GRACE = timedelta(minutes=5)
PAUSE_TIME = clock_time(9, 20)
RESUME_TIME = clock_time(10, 30)
HEADINGS = ("每日奖励领取", "每日奖励", "每日登录奖励", "每日签到", "登录奖励", "签到奖励")
CLAIM = ("领取", "领取奖励", "点击领取", "一键领取")
SUCCESS = ("领取成功", "奖励已领取", "获得奖励", "获得以下奖励")
DISMISS = ("确定", "确认", "继续", "点击关闭", "点击任意处关闭", "点击空白处关闭")


def awarded_coins(texts: list[Text]) -> int | None:
    if not (find_text(texts, "获得", (.46, .32, .54, .42))
            and find_text(texts, "竞拍硬币", (.44, .57, .56, .64))):
        return None
    amounts = {number for t in texts if t.confidence >= .85 and .44 <= t.x <= .56 and .53 <= t.y < .60
               and (number := bid_number(t.label)) is not None and number > 0}
    return next(iter(amounts)) if len(amounts) == 1 else None


def reward_present(texts: list[Text]) -> bool:
    return awarded_coins(texts) is not None or any(
        t.label in (*HEADINGS, *SUCCESS) and t.confidence >= .85
        and .22 <= t.x <= .78 and .09 <= t.y <= .72 for t in texts)


def reward_button(texts: list[Text], awaiting_confirmation: bool) -> tuple[str, Text] | None:
    visible = [text for text in texts if text.confidence >= .85 and .22 <= text.x <= .78]
    if awarded_coins(texts) is not None:
        close = [t for t in visible if t.label == "确认" and .44 <= t.x <= .58 and .67 <= t.y <= .78]
        return ("关闭" if awaiting_confirmation else "确认奖励提示", close[0]) if len(close) == 1 else None
    heading = next((t for t in visible if t.label in HEADINGS and .09 <= t.y <= .72), None)
    success = next((t for t in visible if t.label in SUCCESS and .09 <= t.y <= .72), None)
    if awaiting_confirmation and (success or heading):
        modal = success or heading
        close = [t for t in visible if t.label in DISMISS and modal.y + .06 < t.y < .97]
        if len(close) == 1:
            return "关闭", close[0]
        if success:
            return None
    if heading:
        claims = [t for t in visible if t.label in CLAIM and heading.y + .06 < t.y < .96]
        if len(claims) == 1:
            return "领取", claims[0]
        acknowledgement = [t for t in visible if t.label in DISMISS and heading.y + .10 < t.y < .97]
        if not awaiting_confirmation and not claims and len(acknowledgement) == 1:
            return "确认奖励提示", acknowledgement[0]
    return None


def write_event(folder: Path, event: str, **fields) -> None:
    stamped = {"time": datetime.now().astimezone().isoformat(timespec="seconds"), "event": event, **fields}
    with (folder / "reward.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(stamped, ensure_ascii=False) + "\n")
    print(stamped["time"], event, flush=True)


def watch(device: MuMu, reader: ScreenReader, folder: Path, deadline: datetime, *,
          entry: LobbyEntry | None = None, entry_deadline: datetime | None = None, stop: Path | None = None) -> bool:
    """Return true only after a confirmed click and a return to an unobscured screen."""
    records = folder / "reward.jsonl"
    history = [json.loads(line) for line in records.read_text(encoding="utf-8").splitlines()] if records.exists() else []
    completed = max((index for index, row in enumerate(history) if row["event"] == "每日奖励已处理"), default=-1)
    tapped = Counter(row["event"] for row in history[completed+1:])
    recorded_counts = Counter(row["event"] for row in history)
    last_labels = None
    clear_frames = 0
    unrecognized_saved = 0
    while datetime.now() < deadline and (stop is None or not stop.exists()):
        frame = device.screenshot()
        texts = reader.read(frame)
        if not (folder / "reward-first-visible.png").exists():
            cv2.imencode(".png", frame)[1].tofile(folder / "reward-first-visible.png")
            write_event(folder, "开始观察奖励画面", screenshot="reward-first-visible.png")
        labels = sorted({t.label for t in texts if .15 < t.x < .85 and .1 < t.y < .93})
        modal_visible = reward_present(texts)
        handled_prompt = tapped["领取"] + tapped["确认奖励提示"] > 0
        candidate = reward_button(texts, handled_prompt)
        if candidate:
            action, button = candidate
            if tapped[action] < 2:
                fresh = device.screenshot()
                fresh_texts = reader.read(fresh)
                check = reward_button(fresh_texts, handled_prompt)
                if (check and check[0] == action and check[1].label == button.label
                        and abs(check[1].x - button.x) < .012 and abs(check[1].y - button.y) < .016
                        and awarded_coins(texts) == awarded_coins(fresh_texts)
                        and datetime.now() < deadline and (stop is None or not stop.exists())):
                    x, y = round(check[1].x * 1280), round(check[1].y * 720)
                    name = f"reward-{action}-{recorded_counts[action]+1}.png"
                    cv2.imencode(".png", fresh)[1].tofile(folder / name)
                    device.adb_run("shell", "input", "tap", str(x), str(y))
                    tapped[action] += 1
                    recorded_counts[action] += 1
                    write_event(folder, action, label=button.label, xy=[x,y], screenshot=name,
                                visible_reward_coins=awarded_coins(fresh_texts))
                    time.sleep(2)
                    continue
        stage = recognize(frame, texts).stage
        if ((handled_prompt or completed >= 0) and not modal_visible
                and stage in (Stage.LOBBY, Stage.BUY_CLUES, Stage.PUBLIC_CLUES, Stage.AUCTION_CLUES,
                              Stage.FINAL, Stage.SETTLEMENT, Stage.SETTLEMENT_CONVERSION, Stage.SETTLEMENT_COINS)):
            clear_frames += 1
            if clear_frames >= 2:
                if handled_prompt:
                    count = recorded_counts["每日奖励已处理"]
                    name = f"reward-cleared-{count+1}.png" if count else "reward-cleared.png"
                    cv2.imencode(".png", frame)[1].tofile(folder / name)
                    write_event(folder, "每日奖励已处理", screen=stage.value, screenshot=name,
                                clicked_claim=bool(tapped["领取"]), dismissed_prompt=bool(tapped["确认奖励提示"]))
                return True
        else:
            clear_frames = 0
        if (not modal_visible and entry and entry_deadline and stage is Stage.UNKNOWN
                and datetime.now() + timedelta(seconds=2) < entry_deadline):
            if step := entry.advance(device, reader, frame, texts):
                write_event(folder, "奖励时段恢复进场", step=step.name,
                            xy=[step.x, step.y] if step.x is not None else None)
                time.sleep(2)
                continue
        if labels != last_labels and (stage is Stage.UNKNOWN or modal_visible):
            name = None
            if unrecognized_saved < 3:
                unrecognized_saved += 1
                name = f"reward-unrecognized-{datetime.now():%H%M%S}.png"
                cv2.imencode(".png", frame)[1].tofile(folder / name)
            write_event(folder, "等待奖励按钮" if modal_visible else "待识别的界面", labels=labels, screenshot=name)
            last_labels = labels
        time.sleep(min(6, max(0, (deadline-datetime.now()).total_seconds())))
    return False


def watch_period(reader: ScreenReader, entry: LobbyEntry, folder: Path, start: datetime, deadline: datetime,
                 *, stop: Path | None = None) -> bool:
    folder.mkdir(parents=True, exist_ok=True)
    refresh_end = start + REFRESH_GRACE
    next_launch_check = 0.
    while datetime.now() < deadline and (stop is None or not stop.exists()):
        try:
            with MuMu(DEFAULT_ROOT, DEFAULT_SERIAL, 0) as device:
                return watch(device, reader, folder, deadline, entry=entry, entry_deadline=refresh_end, stop=stop)
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            write_event(folder, "等待模拟器恢复", error=str(error))
            if datetime.now() < refresh_end and time.monotonic() >= next_launch_check:
                next_launch_check = time.monotonic() + 30
                try:
                    if start_if_stopped(DEFAULT_ROOT, 0):
                        write_event(folder, "奖励时段启动 MuMu 实例")
                except (OSError, ValueError, subprocess.SubprocessError) as launch_error:
                    write_event(folder, "检查奖励时段启动状态异常", error=str(launch_error))
            time.sleep(min(15, max(0, (deadline-datetime.now()).total_seconds())))
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="按本机时间从凌晨四点观察并领取可识别的每日奖励")
    parser.add_argument("--date", type=date.fromisoformat, default=date.today())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    start = datetime.combine(args.date, REWARD_TIME)
    deadline = datetime.combine(args.date, PAUSE_TIME)
    folder = args.output or Path(__file__).resolve().parent / "outputs" / f"每日奖励-{args.date}"
    folder.mkdir(parents=True, exist_ok=True)
    write_event(folder, "等待每日奖励时间", start=start.isoformat(), deadline=deadline.isoformat())
    while (remaining := (start - datetime.now()).total_seconds()) > 0:
        time.sleep(min(30, remaining))
    cv2.setNumThreads(1)
    if watch_period(ScreenReader(), LobbyEntry(), folder, start, deadline):
        return 0
    write_event(folder, "到达暂停时间，未确认每日奖励已处理")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
