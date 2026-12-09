"""Open the auction lobby from the MuMu launcher or the game menu."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import time

import cv2
import numpy as np

from mumu_auction import DEFAULT_ROOT, DEFAULT_SERIAL, MuMu, ScreenReader, Stage, Text, find_text, recognize


ICON = Path(__file__).resolve().parent / "assets" / "auction-event-icon.png"
STORE_HOME = "从 MuMu 游戏中心返回桌面"


@dataclass(frozen=True)
class EntryStep:
    name: str
    x: int | None = None
    y: int | None = None


def text_step(name: str, text: Text) -> EntryStep:
    return EntryStep(name, round(1280*text.x), round(720*text.y))


def concurrent_login_notice(texts: list[Text]) -> bool:
    warning = "".join(item.label for item in sorted(texts, key=lambda item: item.x)
                      if item.confidence >= .78 and .14 < item.x < .86 and .44 < item.y < .53)
    return "账号在其他地方登录" in warning and "重新登录游戏" in warning


def concurrent_login_confirmation(texts: list[Text]) -> EntryStep | None:
    if concurrent_login_notice(texts):
        if confirm := find_text(texts, "确认", (.38, .55, .63, .65)):
            return text_step("确认重新登录", confirm)
    return None


def role_selector_open(texts: list[Text]) -> bool:
    return find_text(texts, "角色选择", (.086, .105, .218, .181)) is not None


def launcher_state(root: Path, index: int | str) -> dict:
    tool = root / "nx_main" / "mumu-cli.exe"
    command = [str(tool), "info", "--vmindex", str(index)]
    output = subprocess.run(command, text=True, encoding="utf-8", capture_output=True, timeout=6, check=True)
    return json.loads(output.stdout)


def start_if_stopped(root: Path, index: int) -> bool:
    info = launcher_state(root, index)
    if not (str(info.get("index")) == str(index) and info.get("is_process_started") is False
            and info.get("is_android_started") is False):
        return False
    tool = root / "nx_main" / "mumu-cli.exe"
    subprocess.run([str(tool), "control", "--vmindex", str(index), "--version", "auto", "launch"],
                   capture_output=True, timeout=12, check=True)
    return True


def restart_idle_launcher(root: Path) -> bool:
    states = launcher_state(root, "all")
    if (not isinstance(states, dict) or not states
            or not all(isinstance(state, dict) and state.get("is_process_started") is False
                       and state.get("is_android_started") is False for state in states.values())):
        return False
    tool = root / "nx_main" / "mumu-cli.exe"
    subprocess.run([str(tool), "main", "close"], capture_output=True, timeout=12, check=True)
    time.sleep(2)
    subprocess.run([str(tool), "main", "launch"], capture_output=True, timeout=12, check=True)
    return True


class LobbyEntry:
    def __init__(self):
        self.icon = cv2.imdecode(np.fromfile(ICON, dtype=np.uint8), cv2.IMREAD_GRAYSCALE) if ICON.is_file() else None
        self.last_step: EntryStep | None = None
        self.last_tap = -float("inf")

    def inspect(self, frame: np.ndarray, texts: list[Text]) -> EntryStep | None:
        if concurrent_login_notice(texts):
            return None
        if role_selector_open(texts) and find_text(texts, "确定", (.65, .775, .86, .855)):
            return EntryStep("关闭角色选择", 1110, 110)
        if game := find_text(texts, "点击进入游戏", (.40, .76, .60, .87)):
            return text_step("点击进入游戏", game)

        sign_in = (find_text(texts, "全新放送", (.76, .12, .99, .24))
                   and any("累计登录" in item.label and item.confidence >= .78
                           and .57 < item.x < .99 and .21 < item.y < .30 for item in texts))
        announcement = (find_text(texts, "前往活动", (.42, .79, .58, .87))
                        and any("活动开启" in item.label and item.confidence >= .78
                                and .55 < item.x < .98 and .12 < item.y < .23 for item in texts)
                        and any("参与活动" in item.label and item.confidence >= .78
                                and .55 < item.x < .98 and .20 < item.y < .29 for item in texts))
        if sign_in or announcement:
            back = cv2.cvtColor(frame[17:70, 54:132], cv2.COLOR_BGR2HSV)
            hue, saturation, light = cv2.split(back)
            if (((hue <= 14) | (hue >= 172)) & (saturation >= 135) & (light >= 115)).mean() >= .15:
                return EntryStep("关闭全新放送签到页" if sign_in else "关闭活动宣传页", 93, 43)

        received = any("今日到账" in item.label and item.confidence >= .78
                       and .36 < item.x < .49 and .37 < item.y < .45 for item in texts)
        remaining = any(re.fullmatch(r"月卡剩余\d+天", item.label) and item.confidence >= .78
                        and .36 < item.x < .50 and .52 < item.y < .61 for item in texts)
        if received and remaining:
            return EntryStep("关闭月卡到账提示", 640, 525)

        app = find_text(texts, "绝区零", (.68, .225, .82, .315))
        if app and find_text(texts, "游戏中心", (.56, .224, .71, .32)):
            return EntryStep("点击绝区零图标", round(1280*app.x), round(720*app.y)-54)
        if all(find_text(texts, tab, bounds) for tab, bounds in (
            ("首页", (.06, .01, .13, .07)), ("应用", (.31, .01, .37, .07)),
            ("福利", (.37, .01, .43, .07)), ("搜索", (.87, .01, .94, .07)),
        )):
            return EntryStep(STORE_HOME)

        if (find_text(texts, "EVENTS", (.07, .12, .24, .25))
                and find_text(texts, "庆典邀约", (.14, .015, .26, .10))):
            auction = [t for t in texts if t.confidence >= .84 and re.search(r"拍卖大[亨享]", t.label)]
            row = next((t for t in auction if .075 < t.x < .27 and .25 < t.y < .80), None)
            right_title = any(.57 < t.x < .97 and .13 < t.y < .25 for t in auction)
            if row and right_title:
                entry = find_text(texts, "前往", (.81, .905, .92, .974))
                return text_step("前往拍卖大亨", entry) if entry else None
            if row:
                y = round(row.y*720)
                band = cv2.cvtColor(frame[y-13:y+13, 73:86], cv2.COLOR_BGR2HSV)
                highlighted = cv2.inRange(band, (13, 135, 145), (55, 255, 255)).mean() > 105
                return None if highlighted else text_step("选择拍卖大亨活动", row)
            return None

        game_hud = any(t.y > .97 and t.x >= .79 and t.confidence >= .56
                       and re.fullmatch(r"(?:UID[:：]?\d{4,}|\d{6,})", t.label) for t in texts)
        if game_hud and self.icon is not None:
            x, y = 789, 24
            crop = cv2.cvtColor(frame[y:100, x:880], cv2.COLOR_BGR2GRAY)
            _, score, _, position = cv2.minMaxLoc(cv2.matchTemplate(crop, self.icon, cv2.TM_CCOEFF_NORMED))
            if score >= .73:
                return EntryStep("打开活动", x + position[0] + self.icon.shape[1]//2,
                                 y + position[1] + self.icon.shape[0]//2)
        return None

    def advance(self, device: MuMu, reader: ScreenReader, frame: np.ndarray,
                texts: list[Text]) -> EntryStep | None:
        step = self.inspect(frame, texts)
        if not step or (self.last_step and self.last_step.name == step.name
                        and time.monotonic() - self.last_tap < 3):
            return None
        fresh = device.screenshot()
        confirmed = self.inspect(fresh, reader.read(fresh))
        if not confirmed or confirmed.name != step.name:
            return None
        if step.name == STORE_HOME:
            focus = device.adb_run("shell", "dumpsys", "window")
            if not re.search(r"(?m)^\s*mCurrentFocus=Window\{[^}\r\n]*\bu\d+\s+com\.mumu\.store/", focus):
                return None
            device.adb_run("shell", "input", "keyevent", "KEYCODE_HOME")
        elif (None not in (confirmed.x, confirmed.y, step.x, step.y)
              and abs(confirmed.x-step.x) < 16 and abs(confirmed.y-step.y) < 12):
            device.tap_at(confirmed.x, confirmed.y)
        else:
            return None
        self.last_step, self.last_tap = confirmed, time.monotonic()
        return confirmed


def main() -> int:
    parser = argparse.ArgumentParser(description="打开绝区零并进入拍卖大亨大厅")
    parser.add_argument("--inspect", action="store_true", help="只识别当前画面")
    parser.add_argument("--timeout", type=float, default=350)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout 必须大于 0")
    entry = LobbyEntry()
    reader = ScreenReader()
    deadline = time.monotonic() + args.timeout
    next_launch_check = 0.
    while time.monotonic() < deadline:
        try:
            with MuMu(DEFAULT_ROOT, DEFAULT_SERIAL, 0) as device:
                frame = device.screenshot()
                texts = reader.read(frame)
                stage = recognize(frame, texts).stage
                login_conflict = concurrent_login_notice(texts)
                if stage is Stage.LOBBY and not login_conflict:
                    print(stage.value)
                    return 0
                if args.inspect:
                    if login_conflict:
                        print(concurrent_login_confirmation(texts) or "游戏账号在其他地方登录")
                    else:
                        print(entry.inspect(frame, texts) or stage.value)
                    return 0
                if stage is Stage.UNKNOWN and not login_conflict:
                    if step := entry.advance(device, reader, frame, texts):
                        print(step.name, flush=True)
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            if args.inspect:
                print(error)
                return 1
            if time.monotonic() >= next_launch_check:
                next_launch_check = time.monotonic() + 30
                try:
                    if start_if_stopped(DEFAULT_ROOT, 0):
                        print("已启动 MuMu 实例", flush=True)
                except (OSError, ValueError, subprocess.SubprocessError) as launch_error:
                    print(f"暂时无法检查 MuMu 启动状态：{launch_error}", flush=True)
        time.sleep(1.2)
    print("进场超时")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
