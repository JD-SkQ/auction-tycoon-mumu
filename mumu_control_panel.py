"""Serve the local auction controller and apply its daily start/stop schedule."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event, Lock, RLock, Thread

import psutil

from mumu_panel_device import ScreenProbe, instances
from mumu_panel_settings import DailySchedule, LOCAL_TIME, MuMuSettings, SETTINGS_PATH, load_settings, save_settings


ROOT = Path(__file__).resolve().parent
ACTIVE = ROOT / "outputs" / "自动对局"
ASSETS = ROOT / "mumu_panel"
PORT = 17824
STATIC = {"/": ("index.html", "text/html"), "/panel.css": ("panel.css", "text/css"),
          "/panel.js": ("panel.js", "text/javascript")}
MATCH_END_EVENTS = {"完成一局", "已恢复到大厅", "本局未核实结算", "计划暂停前未开始对局", "开局前未开始对局"}
FEED_EVENTS = {"开始一局", "完成一局", "恢复当前对局", "已恢复到大厅", "等待拍卖大厅", "采集结束", "启动采集"}


def device_input(body: dict) -> MuMuSettings:
    if set(body) != {"root", "instance", "adb"} or not isinstance(body["root"], str) or not isinstance(body["adb"], str):
        raise ValueError("MuMu 设置格式无效")
    return MuMuSettings(body["root"].strip(), body["instance"], body["adb"].strip())


def journal_tail(path: Path, limit: int = 32, max_bytes: int = 192_000) -> list[dict]:
    try:
        with path.open("rb") as stream:
            offset = max(0, stream.seek(0, 2)-max_bytes)
            stream.seek(offset)
            if offset:
                stream.readline()
            lines = stream.read().splitlines(keepends=True)
    except FileNotFoundError:
        return []
    rows = []
    for line in lines[-limit:]:
        if line.endswith(b"\n"):
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


class ScriptControl:
    def __init__(self, folder: Path = ACTIVE, root: Path = ROOT):
        self.folder, self.root = folder.resolve(), root.resolve()
        self.stop_file = self.folder / "stop"
        self.launcher = None
        self.error = None

    def is_live_process(self, process: psutil.Process, *, worker: bool) -> bool:
        try:
            args = process.cmdline()
        except psutil.Error:
            return False
        entry = self.root / "mumu_live_batch.py"
        return (any(Path(arg).name.casefold() == entry.name and Path(arg).resolve() == entry for arg in args)
                and "--autoplay" in args
                and ("--worker" in args) == worker
                and any(arg == "--output" and Path(args[i+1]).resolve() == self.folder
                        for i, arg in enumerate(args[:-1])))

    def process(self, filename: str, *, worker: bool) -> psutil.Process | None:
        try:
            pid = int((self.folder / filename).read_text(encoding="ascii").strip())
            process = psutil.Process(pid)
        except (OSError, ValueError, psutil.Error):
            return None
        return process if self.is_live_process(process, worker=worker) else None

    def state(self) -> str:
        if self.launcher and (exit_code := self.launcher.poll()) is not None:
            self.launcher = None
            if exit_code and not self.stop_file.exists():
                self.error = f"启动脚本退出，代码为 {exit_code}。详见控制面板启动日志。"
        supervisor = self.process("batch-supervisor.pid", worker=False)
        worker = self.process("batch.pid", worker=True)
        starting = supervisor or self.launcher or self.process("batch-console.pid", worker=False)
        if self.stop_file.exists():
            return "stopping" if starting or worker else "stopped"
        if worker:
            return "running"
        return "starting" if starting else "stopped"

    def stop_now(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self.stop_file.touch(exist_ok=True)
        processes = []
        denied = []

        def terminate(process):
            if process is not None and process.pid not in {item.pid for item in processes}:
                try:
                    process.terminate()
                except psutil.NoSuchProcess:
                    return
                except psutil.AccessDenied:
                    denied.append(process.pid)
                    return
                processes.append(process)

        # Stop the launcher and supervisor before the worker so neither can restart it.
        if self.launcher and self.launcher.poll() is None:
            try:
                launch = psutil.Process(self.launcher.pid)
                startup = self.root / "启动拍卖大亨.ps1"
                for child in launch.children():
                    try:
                        if any(Path(arg).name == startup.name and Path(arg).resolve() == startup for arg in child.cmdline()):
                            terminate(child)
                    except psutil.NoSuchProcess:
                        continue
                terminate(launch)
            except psutil.NoSuchProcess:
                pass
        console = self.process("batch-console.pid", worker=False)
        supervisor = self.process("batch-supervisor.pid", worker=False)
        if supervisor is None and console is not None:
            try:
                supervisor = next((child for child in console.children()
                                   if self.is_live_process(child, worker=False)), None)
            except psutil.NoSuchProcess:
                pass
        worker = self.process("batch.pid", worker=True)
        if supervisor:
            try:
                children = supervisor.children()
            except psutil.NoSuchProcess:
                children = ()
            terminate(supervisor)
        else:
            children = ()
        terminate(worker)
        for child in children:
            if self.is_live_process(child, worker=True):
                terminate(child)
        terminate(self.process("batch.pid", worker=True))
        terminate(console)
        _, alive = psutil.wait_procs(processes, timeout=2)
        if denied:
            raise RuntimeError(f"系统拒绝结束进程 {', '.join(map(str, denied))}。")
        if alive:
            raise RuntimeError("部分脚本进程正在退出，请查看控制台状态。")

    def request(self, running: bool) -> None:
        if not running:
            self.stop_now()
            return
        state = self.state()
        if state == "stopping":
            raise RuntimeError("正在停止脚本，请稍后再开始。")
        if state != "stopped":
            return
        self.stop_file.unlink(missing_ok=True)
        self.error = None
        self.launcher = subprocess.Popen(
            [sys.executable, "-B", "-u", "-X", "utf8", str(self.root / "mumu_console.py"),
             "--title", "拍卖大亨启动", "--log", str(self.root / "控制面板启动.log"), "--",
             "powershell.exe", "-NoProfile", "-NonInteractive", "-File",
             str(self.root / "启动拍卖大亨.ps1"), "-Python", sys.executable],
            cwd=self.root, stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NEW_CONSOLE,
        )

    def recent(self, state: str) -> dict:
        rows = journal_tail(self.folder / "batch.jsonl", limit=96)
        last_outcome = next((row for row in reversed(rows) if row.get("event") == "完成一局"), {})
        wallet = (last_outcome.get("lobby_bankroll") or {}).get("wallet")
        active = None
        if state in ("running", "stopping"):
            for row in reversed(rows):
                if row.get("event") in MATCH_END_EVENTS or row.get("event") == "启动采集":
                    break
                if row.get("event") in ("开始一局", "恢复当前对局"):
                    name = row.get("folder", "")
                    if name and name == Path(name).name:
                        tape = journal_tail(self.folder / name / "events.jsonl", limit=1)
                        latest = tape[-1] if tape else {}
                        active = {"folder": name, "room": row.get("room"), "phase": latest.get("phase"),
                                  "round": latest.get("round"), "timer": latest.get("timer"),
                                  "record_video": row.get("record_video", True)}
                        wallet = row.get("wallet") if row.get("wallet") is not None else wallet
                    break
        recent = [{"at": row.get("time"), "event": row.get("event"), "room": row.get("room"),
                   "delta": (row.get("settlement") or {}).get("my_delta")}
                  for row in reversed(rows) if row.get("event") in FEED_EVENTS][:6]
        latest = rows[-1] if rows else {}
        started = next((row for row in reversed(rows) if row.get("event") == "开始一局"), None)
        if active and started and started.get("folder") == active["folder"]:
            observed_model = self.observed_model(started, current=True)
        else:
            observed_model = self.observed_model(started, current=False) if started else None
        return {"match": active, "wallet": wallet, "profit": (last_outcome.get("settlement") or {}).get("my_delta"),
                "last_room": last_outcome.get("room"), "recent": recent, "observed_model": observed_model,
                "waiting": latest.get("reason") if latest.get("event") == "等待拍卖大厅" else None}

    @staticmethod
    def observed_model(row: dict, *, current: bool) -> dict:
        rollout = row.get("elite_rollout") or row.get("royal_rollout") or {}
        ranker = rollout.get("purchase_ranker") or {}
        digest = row.get("clue_model") or rollout.get("trained_model")
        return {"current": current, "room": row.get("room"), "character": row.get("character"),
                "digest": digest, "ranker": ranker.get("variant"), "ranker_digest": ranker.get("sha256"),
                "folder": row.get("folder")}

    def configured_models(self) -> list[dict]:
        models = []
        for room in ("新贵场", "大众场"):
            model = {"room": room, "available": False}
            try:
                config = json.loads((self.folder / f"{room}模型发布配置.json").read_text(encoding="utf-8-sig"))
                release = self.root / (config.get("live_release") or config["release"])
                if release.is_file():
                    meta = json.loads(release.read_text(encoding="utf-8-sig"))
                    path = self.root / meta["model"]
                    model.update(name=path.stem, digest=meta.get("model_sha256"), available=path.is_file())
                elif room == "大众场":
                    from mumu_elite_rollout import public_initial_model

                    path = self.root / public_initial_model(config)
                    model.update(name=path.stem, available=path.is_file())
                if ranker := config.get("purchase_ranker"):
                    model["ranker"] = ranker.get("model")
                    model["ranker_available"] = (self.root / ranker["path"]).is_file()
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                model["error"] = "无法读取模型发布配置"
            models.append(model)
        return models

    def logs(self) -> dict:
        rows = journal_tail(self.folder / "batch.jsonl", limit=40)
        events = [{name: row.get(name) for name in ("time", "event", "folder", "reason", "message")}
                  for row in reversed(rows)]
        try:
            with (self.root / "控制面板启动.log").open("rb") as log:
                log.seek(max(0, log.seek(0, 2)-6_000))
                startup = log.read().decode("utf-8", errors="replace")
        except FileNotFoundError:
            startup = ""
        return {"directory": str(self.root), "events": events, "startup": startup}


class Panel:
    def __init__(self, script: ScriptControl, path: Path = SETTINGS_PATH):
        self.script, self.path = script, path
        self.settings = load_settings(path)
        self.lock = RLock()
        self.probe_lock = Lock()
        self.probe = ScreenProbe()
        self.schedule_error = None
        now = datetime.now(LOCAL_TIME)
        if self.settings.schedule.enabled and self.settings.schedule.handled_through is None:
            self.settings = replace(self.settings, schedule=replace(self.settings.schedule, handled_through=now.isoformat()))
            save_settings(self.settings, self.path)
        elif not self.path.exists():
            save_settings(self.settings, self.path)

    def store(self, settings) -> None:
        save_settings(settings, self.path)
        self.settings = settings

    def request(self, route: str, body: dict) -> dict | None:
        if route == "/api/mumu/discover":
            return instances(device_input(body))
        if route in ("/api/mumu/check", "/api/mumu/preview"):
            settings = device_input(body)
            with self.probe_lock:
                if self.script.state() != "stopped":
                    raise RuntimeError("请先结束自动对局，再检测或试运行")
                return self.probe.capture(settings, recognize_screen=route == "/api/mumu/preview")
        with self.lock:
            if route == "/api/run" and type(body.get("running")) is bool:
                self.script.request(body["running"])
            elif route == "/api/recording" and type(body.get("enabled")) is bool:
                self.store(replace(self.settings, record_video=body["enabled"]))
            elif route == "/api/mumu/settings":
                if self.script.state() != "stopped":
                    raise RuntimeError("请先结束自动对局，再修改 MuMu 设置")
                self.store(replace(self.settings, mumu=device_input(body)))
            elif route == "/api/log-folder" and not body:
                os.startfile(self.script.root)
            elif route == "/api/schedule" and set(body) == {"enabled", "start", "stop"}:
                schedule = DailySchedule(**body, handled_through=datetime.now(LOCAL_TIME).isoformat())
                self.store(replace(self.settings, schedule=schedule))
                self.schedule_error = None
            else:
                raise ValueError("设置参数无效")

    def tick(self, now: datetime) -> None:
        with self.lock:
            schedule = self.settings.schedule
            if not schedule.enabled:
                return
            due, running = max(event for event in schedule.boundaries(now) if event[0] <= now)
            if due <= datetime.fromisoformat(schedule.handled_through):
                return
            try:
                self.script.request(running)
                self.store(replace(self.settings, schedule=replace(schedule, handled_through=due.isoformat())))
            except (OSError, RuntimeError) as error:
                self.schedule_error = str(error)
            else:
                self.schedule_error = None

    def status(self) -> dict:
        with self.lock:
            now = datetime.now(LOCAL_TIME)
            state = self.script.state()
            schedule = self.settings.schedule
            upcoming = None
            if schedule.enabled:
                when, running = min(event for event in schedule.boundaries(now) if event[0] > now)
                upcoming = {"at": when.isoformat(), "running": running}
            return {"app": "mumu-control", "state": state, "settings": asdict(self.settings),
                    "next": upcoming, "error": self.schedule_error or self.script.error, **self.script.recent(state)}


def handler_for(panel: Panel, port: int):
    host = f"127.0.0.1:{port}"

    class Handler(BaseHTTPRequestHandler):
        def send(self, status, payload, content_type):
            self.send_response(status)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; object-src 'none'")
            self.end_headers()
            self.wfile.write(payload)

        def send_json(self, status, data):
            self.send(status, json.dumps(data, ensure_ascii=False).encode(), "application/json")

        def do_GET(self):
            if self.headers.get("Host") != host:
                self.send_error(403)
                return
            if self.path == "/api/status":
                self.send_json(200, panel.status())
            elif self.path == "/api/models":
                self.send_json(200, {"models": panel.script.configured_models()})
            elif self.path == "/api/logs":
                self.send_json(200, panel.script.logs())
            elif self.path in STATIC:
                path, content_type = STATIC[self.path]
                self.send(200, (ASSETS / path).read_bytes(), content_type)
            else:
                self.send_error(404)

        def do_POST(self):
            if self.headers.get("Host") != host or self.headers.get("Origin") != f"http://{host}":
                self.send_error(403)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 2048 or self.headers.get_content_type() != "application/json":
                    raise ValueError("请求格式无效")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("设置参数无效")
                result = panel.request(self.path, body)
            except ValueError as error:
                self.send_json(400, {"error": str(error)})
                return
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                self.send_json(409, {"error": str(error)})
                return
            self.send_json(200, panel.status() if result is None else result)

        def log_message(self, *_):
            pass

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    finished = Event()
    panel = Panel(ScriptControl())

    def run_schedule():
        while not finished.wait(1):
            panel.tick(datetime.now(LOCAL_TIME))

    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(panel, args.port)) as server:
        Thread(target=run_schedule, daemon=True, name="每日定时").start()
        print(f"http://127.0.0.1:{args.port}/", flush=True)
        try:
            server.serve_forever()
        finally:
            finished.set()


if __name__ == "__main__":
    main()
