"""Resolve a local MuMu installation and take input-free diagnostic snapshots."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import os
from pathlib import Path
import re
import time

from mumu_panel_settings import MuMuSettings


def installed_roots() -> list[Path]:
    import winreg

    from mumu_auction import DEFAULT_ROOT

    paths = [DEFAULT_ROOT]
    uninstall = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"
    for hive, view in ((winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_64KEY),
                       (winreg.HKEY_LOCAL_MACHINE, winreg.KEY_WOW64_32KEY), (winreg.HKEY_CURRENT_USER, 0)):
        try:
            with winreg.OpenKey(hive, uninstall, 0, winreg.KEY_READ | view) as parent:
                for i in range(winreg.QueryInfoKey(parent)[0]):
                    try:
                        with winreg.OpenKey(parent, winreg.EnumKey(parent, i)) as entry:
                            if "mumu" in str(winreg.QueryValueEx(entry, "DisplayName")[0]).casefold():
                                location = str(winreg.QueryValueEx(entry, "InstallLocation")[0]).strip().strip('"')
                                if location:
                                    paths.append(Path(os.path.expandvars(location)))
                    except OSError:
                        continue
        except OSError:
            continue
    for variable in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        if base := os.environ.get(variable):
            paths.extend(Path(base) / name for name in ("MuMu Player 12", "MuMuPlayerGlobal", "MuMuPlayer"))
    return list(dict.fromkeys(path.resolve() for path in paths if (path / "nx_main" / "mumu-cli.exe").is_file()))


def install_root(settings: MuMuSettings) -> Path:
    if settings.root:
        root = Path(settings.root).resolve()
        if not (root / "nx_main" / "mumu-cli.exe").is_file():
            raise ValueError("这个目录里找不到 MuMu 管理器，请选择包含 nx_main 的安装目录")
        return root
    if roots := installed_roots():
        return roots[0]
    raise ValueError("未找到 MuMu，请填写安装目录后重试")


def instances(settings: MuMuSettings) -> dict:
    from mumu_auction_entry import launcher_state

    root = install_root(settings)
    listed = launcher_state(root, "all")
    if not isinstance(listed, dict):
        raise RuntimeError("MuMu 未返回实例列表，请检查模拟器版本")
    return {"root": str(root), "instances": [
        {"index": int(info["index"]), "name": info.get("name"), "running": info.get("is_android_started") is True}
        for info in listed.values() if isinstance(info, dict) and str(info.get("index", "")).isdecimal()
    ]}


@dataclass(frozen=True)
class Connection:
    root: Path
    index: int
    serial: str
    version: str


def resolve_connection(settings: MuMuSettings, root: Path) -> Connection:
    from mumu_auction_entry import launcher_state

    info = launcher_state(root, settings.instance)
    if not isinstance(info, dict) or str(info.get("index")) != str(settings.instance):
        raise RuntimeError(f"找不到 MuMu 实例 {settings.instance}，请重新查找实例")
    if info.get("is_android_started") is not True:
        raise RuntimeError(f"MuMu 实例 {settings.instance} 尚未启动，请先打开该实例")
    version = str(info.get("android_version", ""))
    if not re.fullmatch(r"\d+(?:\.\d+)?", version):
        raise RuntimeError("MuMu 未报告可识别的安卓引擎版本")
    if "." not in version:
        version += ".0"
    sdk = root / "nx_device" / version / "shell"
    if not all((sdk / name).is_file() for name in ("adb.exe", "sdk/external_renderer_ipc.dll")):
        raise RuntimeError(f"找不到安卓 {version} 的 MuMu 截图组件，请检查安装目录")
    port = info.get("adb_port")
    host = info.get("adb_host_ip", info.get("adb_host", "127.0.0.1"))
    detected = (f"127.0.0.1:{port}" if type(port) is int and 1 <= port <= 65535
                and host in ("127.0.0.1", "localhost") else "")
    manual = f"127.0.0.1:{int(settings.adb.rsplit(':', 1)[1])}" if settings.adb else ""
    if manual and detected and manual != detected:
        raise ValueError(f"实例 {settings.instance} 报告的 ADB 地址是 {detected}，请改用该地址或留空")
    if not (serial := manual or detected):
        raise RuntimeError("未读到本机 ADB 地址，请在 MuMu 开启 ADB 调试，再检测或手动填写地址")
    return Connection(root, settings.instance, serial, version)


class ScreenProbe:
    def __init__(self):
        self.reader = None
        self.entry = None

    def capture(self, settings: MuMuSettings, *, recognize_screen: bool) -> dict:
        import cv2

        from mumu_auction import MuMu, ScreenReader, Stage, recognize
        from mumu_auction_entry import LobbyEntry

        connection = resolve_connection(settings, install_root(settings))
        started = time.perf_counter()
        with MuMu(connection.root, connection.serial, connection.index, android_version=connection.version,
                  preview_only=True) as device:
            frame = device.screenshot()
            width, height = device.size
        compatible = (width, height) == (1280, 720)
        result = {"connected": True, "root": str(connection.root), "instance": connection.index,
                  "adb": connection.serial, "version": connection.version, "width": width, "height": height,
                  "compatible": compatible, "capture_ms": round((time.perf_counter()-started)*1000)}
        if recognize_screen and width*9 == height*16:
            normalized = frame if compatible else cv2.resize(frame, (1280, 720))
            if self.reader is None:
                self.reader = ScreenReader()
            texts = self.reader.read(normalized)
            screen = recognize(normalized, texts)
            result.update(stage=screen.description, button=screen.button, text=[word.label for word in texts[:12]])
            if screen.stage is Stage.UNKNOWN:
                if self.entry is None:
                    self.entry = LobbyEntry()
                if step := self.entry.inspect(normalized, texts):
                    result["stage"] = step.name
        elif recognize_screen:
            result["stage"] = "当前画面非 16:9，请调整后识别"
        scale = min(768/width, 432/height, 1.)
        view = cv2.resize(frame, (max(1, round(width*scale)), max(1, round(height*scale))))
        ok, jpeg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 81])
        if not ok:
            raise RuntimeError("无法生成 MuMu 截图预览")
        return {**result, "image": base64.b64encode(jpeg).decode("ascii")}
