"""Settings shared by the local dashboard and the match collector."""

from dataclasses import asdict, dataclass, field
from datetime import datetime, time, timedelta
import json
from pathlib import Path
import re


SETTINGS_PATH = Path(__file__).resolve().with_name("拍卖大亨配置.json")
LOCAL_TIME = datetime.now().astimezone().tzinfo
CLOCK = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]")


@dataclass(frozen=True)
class DailySchedule:
    enabled: bool = False
    start: str = "09:00"
    stop: str = "18:00"
    handled_through: str | None = None

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("定时开关须为开或关")
        if any(not isinstance(value, str) or not CLOCK.fullmatch(value) for value in (self.start, self.stop)):
            raise ValueError("请输入 24 小时制开始时间和停止时间")
        if self.start == self.stop:
            raise ValueError("开始和停止时间须不同")
        if self.handled_through is not None:
            if not isinstance(self.handled_through, str):
                raise ValueError("定时记录无效")
            if datetime.fromisoformat(self.handled_through).utcoffset() is None:
                raise ValueError("定时记录缺少时区")

    def boundaries(self, now: datetime) -> list[tuple[datetime, bool]]:
        now = now.astimezone(LOCAL_TIME)
        return sorted((datetime.combine(now.date() + timedelta(days=day), time.fromisoformat(clock), LOCAL_TIME), running)
                      for day in (-1, 0, 1) for clock, running in ((self.start, True), (self.stop, False)))


@dataclass(frozen=True)
class MuMuSettings:
    root: str = ""
    instance: int = 0
    adb: str = ""

    def __post_init__(self):
        if not isinstance(self.root, str) or (self.root and not Path(self.root).is_absolute()):
            raise ValueError("请输入 MuMu 安装目录的完整路径")
        if type(self.instance) is not int or not 0 <= self.instance <= 999:
            raise ValueError("MuMu 实例编号须为 0 到 999 的整数")
        if not isinstance(self.adb, str):
            raise ValueError("ADB 地址无效")
        if self.adb:
            match = re.fullmatch(r"(?:127\.0\.0\.1|localhost):([0-9]{1,5})", self.adb)
            if match is None or not 1 <= int(match[1]) <= 65535:
                raise ValueError("请输入本机 ADB 地址，例如 127.0.0.1:5555，或留空自动检测")


@dataclass(frozen=True)
class PanelSettings:
    record_video: bool = False
    schedule: DailySchedule = field(default_factory=DailySchedule)
    mumu: MuMuSettings = field(default_factory=MuMuSettings)

    def __post_init__(self):
        if type(self.record_video) is not bool:
            raise ValueError("录像开关须为开或关")


def load_settings(path: Path = SETTINGS_PATH) -> PanelSettings:
    if not path.is_file():
        return PanelSettings()
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not isinstance(schedule := data.get("schedule", {}), dict):
        raise ValueError("拍卖大亨配置格式无效")
    device = data.get("mumu", {})
    if not isinstance(device, dict):
        raise ValueError("MuMu 设置格式无效")
    return PanelSettings(data.get("record_video", False), DailySchedule(**schedule), MuMuSettings(**device))


def save_settings(settings: PanelSettings, path: Path = SETTINGS_PATH) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(asdict(settings), ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    pending.replace(path)
