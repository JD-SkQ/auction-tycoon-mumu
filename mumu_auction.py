"""Run one 大众场 auction round using MuMu screen recognition and ADB taps."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import ctypes as ct
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Lock
import time

import cv2
import numpy as np

from mumu_adb_touch import AdbTouchUnavailable, tap as adb_touch


DEFAULT_ROOT = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "MuMuPlayer"
DEFAULT_SERIAL = "127.0.0.1:5555"
SETTLEMENT_LABEL_BOX = (0.46, 0.835, 0.54, 0.895)
CONVERSION_NOTICE = "非研究站所需物品已转化为竞拍硬币"
CONVERSION_NEXT = "研究站下一步"
COINS_ACK = "确认领取竞拍硬币"
BID_REJECT_ACK = "关闭出价过低提示"
ACTION_UNAVAILABLE_NOTICE = "当前状态下无法进行此操作"
RUSH_INITIATOR_ONLY_NOTICE = "仅提前竞拍发起者可进行此操作"
ACTION_UNAVAILABLE_ACK = "关闭操作状态提示"
ROUND_NEVER_STARTED_EVENTS = ("计划暂停前未开始对局", "开局前未开始对局")


@dataclass(frozen=True)
class Text:
    label: str
    x: float
    y: float
    confidence: float


def find_text(
    texts: list[Text],
    labels: str | tuple[str, ...],
    box: tuple[float, float, float, float],
) -> Text | None:
    if isinstance(labels, str):
        labels = (labels,)
    x0, y0, x1, y1 = box
    return max(
        (item for item in texts if item.label in labels and item.confidence >= 0.78
         and x0 <= item.x <= x1 and y0 <= item.y <= y1),
        key=lambda item: item.confidence,
        default=None,
    )


class ScreenReader:
    def __init__(self, *, use_gpu: bool = True):
        # Prefer the app-local DirectML runtime without changing the Python environment.
        if use_gpu and "onnxruntime" not in sys.modules and (local := os.getenv("LOCALAPPDATA")):
            runtime = Path(local) / "MuMuAuctionVision" / "onnxruntime-directml-1.20.1"
            if (runtime / "onnxruntime" / "__init__.py").is_file():
                sys.path.insert(0, str(runtime))
                try:
                    __import__("onnxruntime")
                except (ImportError, OSError):
                    pass
                finally:
                    sys.path.remove(str(runtime))

        import onnxruntime
        from rapidocr_onnxruntime import RapidOCR

        self.ocr = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
        self.ocr.text_rec.rec_batch_num = 8
        self.static_lines: dict[tuple[tuple[int, ...], float, bytes], tuple[str, float]] = {}
        self.static_line_reads = 0
        self.static_line_reused = 0
        self.gpu_ocr = None
        if use_gpu and "DmlExecutionProvider" in onnxruntime.get_available_providers():
            try:
                gpu = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1,
                               det_use_dml=True, rec_use_dml=True)
                gpu.text_rec.rec_batch_num = 8
                if all(session.get_providers()[0] == "DmlExecutionProvider" for session in (
                    gpu.text_det.infer.session, gpu.text_rec.session.session,
                )):
                    self.gpu_ocr = gpu
            except Exception as error:
                print(f"DirectML 初始化失败，已使用 CPU 识图：{error}", flush=True)

    def infer(self, recognize, *, use_gpu: bool = True):
        if use_gpu and self.gpu_ocr is not None:
            try:
                return recognize(self.gpu_ocr)
            except Exception as error:
                print(f"DirectML 识图失败，已切换到 CPU：{error}", flush=True)
                self.gpu_ocr = None
        return recognize(self.ocr)

    def read(self, frame: np.ndarray) -> list[Text]:
        # Keep the small phase title and the action buttons legible.
        image = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
        return self.read_region(image)

    def read_region(self, image: np.ndarray) -> list[Text]:
        results, _ = self.infer(lambda engine: engine(image, use_cls=False))
        return [
            Text(
                re.sub(r"[\s·]", "", label).upper(),
                sum(point[0] for point in box) / (4 * image.shape[1]),
                sum(point[1] for point in box) / (4 * image.shape[0]),
                score,
            )
            for box, label, score in results or ()
        ]

    def read_line(self, image: np.ndarray, scale: float = 2) -> tuple[str, float]:
        return self.read_blocks([(image, scale)], use_gpu=False)[0]

    def read_static_line(self, image: np.ndarray, scale: float = 2) -> tuple[str, float]:
        """Reuse exact CPU OCR results for small, frequently repeated text crops."""
        key = image.shape, scale, image.tobytes()
        if key in self.static_lines:
            self.static_line_reused += 1
            return self.static_lines[key]
        result = self.read_line(image, scale)
        self.static_line_reads += 1
        if len(self.static_lines) >= 256:
            self.static_lines.pop(next(iter(self.static_lines)))
        self.static_lines[key] = result
        return result

    def read_blocks(self, blocks: list[tuple[np.ndarray, float]], *, use_gpu: bool = True
                    ) -> list[tuple[str, float]]:
        images = [cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                  for image, scale in blocks]
        if not images:
            return []
        results, _ = self.infer(lambda engine: engine.text_rec(images), use_gpu=use_gpu)
        return [(re.sub(r"\s+", "", line), float(score)) for line, score in results]

    def read_bid_panel(self, frame: np.ndarray) -> BidPanel:
        return self.read_final(frame)[0]

    def read_final(self, frame: np.ndarray, ranking_rows: tuple[int, ...] = (194,), *, cache: CachedFinalBids | None = None
                   ) -> tuple[BidPanel, dict[int, int | None]]:
        amount_area = cache.amount_area if cache is not None else BID_AMOUNT_IMAGE
        minimum_amount_confidence = cache.amount_confidence if cache is not None else .83
        blocks: dict[str | int, tuple[np.ndarray, float]] = {
            "amount": (frame[amount_area], 2), "attempts": (frame[BID_ATTEMPTS_IMAGE], 2),
            "confirm": (frame[BID_CONFIRM_IMAGE], 2), "plus": (frame[BID_RAISE_IMAGE], 2),
        }
        if cache is not None:
            if not cache.read_amount:
                blocks.pop("amount")
            if not cache.read_raise:
                blocks.pop("plus")
        ranks = dict.fromkeys(ranking_rows)
        visible = {}
        for y in ranking_rows:
            crop = frame[y - 19:y + 18, 1037:1144]
            mask = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 166, 255)
            x, top, width, height = cv2.boundingRect(mask)
            if 12 <= height <= 26:
                tight = crop[max(0, top - 4):top + height + 4, max(0, x - 4):x + width + 4]
                blocks[y] = tight, 3
                visible[y] = (mask, x, width)

        results = (dict(zip(blocks, self.read_blocks(list(blocks.values())), strict=True)) if cache is None
                   else cache.recognize_blocks(blocks))
        amount, amount_conf = results.get("amount", ("", 0.))
        attempts, attempts_conf = results["attempts"]
        confirm, confirm_conf = results["confirm"]
        plus, plus_conf = results.get("plus", ("", 0.))
        for y, details in visible.items():
            ranks[y] = self.parse_rank_bid(*results[y], *details)
        return BidPanel(
            amount=bid_number(amount.lstrip(":：")) if amount_conf >= minimum_amount_confidence else None,
            attempts_left=bid_number(attempts) if attempts_conf >= 0.88 else None,
            confirm_label=confirm if confirm_conf >= 0.86 and confirm in BID_LABELS else None,
            raise_enabled=plus_conf >= 0.86 and plus == "+20,000"
            and button_text_is_bright(frame, "+20,000"),
            confirm_enabled=confirm_conf >= 0.86 and confirm == "确认出价"
            and button_text_is_bright(frame, "确认出价"),
            highest=ranks.get(194),
            jump_enabled=button_text_is_bright(frame, "+100,000"),
        ), ranks

    @staticmethod
    def parse_rank_bid(line: str, score: float, mask: np.ndarray, x: int, width: int) -> int | None:
        if score >= 0.86 and (value := bid_number(line)) is not None:
            return value
        # OCR sometimes assigns low confidence to the isolated zero at the
        # right edge. The full field must contain only its closed glyph.
        if line.lower() in ("0", "o") and score >= 0.40 and 9 <= width <= 16 and x >= 75:
            _, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if hierarchy is not None and len(hierarchy[0]) == 2 and (hierarchy[0, :, 3] >= 0).any():
                return 0
        return None


@lru_cache(maxsize=1)
def clock_glyph_templates() -> tuple[tuple[int, tuple[int, ...]], ...]:
    path = Path(__file__).resolve().parent / "assets" / "auction-clock-glyphs.json"
    try:
        glyphs = json.loads(path.read_text(encoding="utf-8"))
        if not set("123456789") <= set(glyphs) <= {str(seconds) for seconds in range(1, 31)} or not all(glyphs.values()):
            return ()
        return tuple((int(digit), tuple(int(mask, 16) for mask in copies)) for digit, copies in glyphs.items())
    except (OSError, ValueError, TypeError, AttributeError):
        return ()


class FinalClock:
    """Read only timer digits, including the red final seconds, on the CPU."""

    def __init__(self):
        self.reference: np.ndarray | None = None
        self.seconds: int | None = None
        self.reads = 0
        self.cached_reads = 0
        self.template_reads = 0
        self.zero_reads = 0

    @staticmethod
    def glyphs(frame: np.ndarray) -> np.ndarray:
        blue, green, red = cv2.split(frame[31:57, 621:659])
        white_digits = (red >= 170) & (green >= 160) & (blue >= 150)
        red_digits = (red >= 125) & (green <= 112) & (red.astype(np.int16) - green >= 45)
        return cv2.convertScaleAbs(white_digits.astype(np.uint8) | red_digits.astype(np.uint8), alpha=255)

    def same_glyphs(self, glyphs: np.ndarray) -> bool:
        return self.reference is not None and cv2.countNonZero(cv2.bitwise_xor(self.reference, glyphs)) <= 10

    def still_current(self, frame: np.ndarray, *, allow_countdown_tick: bool = False) -> bool:
        if self.seconds is None or self.seconds <= 0:
            return False
        glyphs = self.glyphs(frame)
        if self.same_glyphs(glyphs):
            return True
        x, y, width, height = cv2.boundingRect(glyphs)
        if not (8 <= width <= 34 and 18 <= height <= 24 and y <= 4):
            return False
        if 12 <= width <= 17 and 6 <= x <= 12 and self.zero_glyph(glyphs):
            return False
        observed = self.match_clock(glyphs)
        return observed == self.seconds or (allow_countdown_tick and self.seconds > 1 and observed == self.seconds - 1)

    @staticmethod
    def zero_glyph(mask: np.ndarray) -> bool:
        contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            return False
        outer = [i for i, contour in enumerate(contours)
                 if hierarchy[0, i, 3] < 0 and cv2.contourArea(contour) >= 15]
        if len(outer) != 1:
            return False
        x, y, width, height = cv2.boundingRect(contours[outer[0]])
        holes = [contour for i, contour in enumerate(contours)
                 if hierarchy[0, i, 3] == outer[0] and cv2.contourArea(contour) >= 20]
        if len(holes) != 1 or not (12 <= width <= 17 and 18 <= height <= 24):
            return False
        hx, hy, hw, hh = cv2.boundingRect(holes[0])
        return hh >= .54*height and abs(hy+hh/2-y-height/2) <= 2.5 and abs(hx+hw/2-x-width/2) <= 2.5

    @staticmethod
    def match_clock(glyphs: np.ndarray) -> int | None:
        templates = clock_glyph_templates()
        if not templates:
            return None
        x, _, width, _ = cv2.boundingRect(glyphs)
        two_digits = 21 <= width <= 34 and 1 <= x <= 6
        if not two_digits and not (width <= 20 and 4 <= x <= 18):
            return None
        packed = int.from_bytes(np.packbits(glyphs, axis=None).tobytes(), "big")
        distances = sorted((min((packed ^ mask).bit_count() for mask in copies), digit)
                           for digit, copies in templates if (digit >= 10) == two_digits)
        if len(distances) < 2:
            return None
        best, number = distances[0]
        return number if best <= 14 and distances[1][0]-best >= 14 else None

    def read(self, frame: np.ndarray, reader: ScreenReader) -> int | None:
        glyphs = self.glyphs(frame)
        if self.same_glyphs(glyphs):
            return self.seconds
        self.reference = glyphs
        self.seconds = None
        x, y, width, height = cv2.boundingRect(glyphs)
        if not (8 <= width <= 34 and 18 <= height <= 24 and y <= 4):
            return None
        if 12 <= width <= 17 and 6 <= x <= 12 and self.zero_glyph(glyphs):
            self.seconds = 0
            self.zero_reads += 1
            return self.seconds
        if (digit := self.match_clock(glyphs)) is not None:
            self.seconds = digit
            self.template_reads += 1
            return self.seconds
        word = cv2.copyMakeBorder(glyphs, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0)
        reads_before = reader.static_line_reads
        line, score = reader.read_static_line(cv2.cvtColor(word, cv2.COLOR_GRAY2BGR), scale=3)
        if reader.static_line_reads == reads_before:
            self.cached_reads += 1
        else:
            self.reads += 1
        number = bid_number(line)
        if score >= .80 and number is not None and 0 <= number <= 30:
            self.seconds = number
        elif line.lower() in ("0", "o", "。") and 12 <= width <= 17 and 6 <= x <= 12:
            contours, links = cv2.findContours(glyphs, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            if links is not None:
                holes = sum(parent >= 0 and cv2.contourArea(contour) >= 20
                            for contour, (_, _, _, parent) in zip(contours, links[0], strict=True))
                if holes == 1:
                    self.seconds = 0
        return self.seconds


class CachedFinalBids:
    def __init__(self, reader: ScreenReader, ranking_rows: tuple[int, ...], *,
                 read_amount: bool = True, read_raise: bool = True, wide_amount: bool = False):
        self.reader = reader
        self.ranking_rows = ranking_rows
        self.read_amount, self.read_raise = read_amount, read_raise
        self.amount_area = WIDE_BID_AMOUNT_IMAGE if wide_amount else BID_AMOUNT_IMAGE
        self.amount_confidence = .86 if wide_amount else .83
        self.regions = (
            *(r for enabled, r in ((read_amount, self.amount_area), (read_raise, BID_RAISE_IMAGE)) if enabled),
            BID_ATTEMPTS_IMAGE, BID_CONFIRM_IMAGE, *(np.s_[y-19:y+18, 1037:1144] for y in ranking_rows),
        )
        self.reference = ()
        self.jump_enabled = None
        self.decoded = None
        self.provider = reader.gpu_ocr
        self.text_fields: OrderedDict[tuple[tuple[int, ...], float, bytes], tuple[str, float]] = OrderedDict()
        self.reads = 0
        self.reused = 0
        self.blocks_read = 0
        self.blocks_reused = 0

    def read(self, frame: np.ndarray) -> tuple[BidPanel, dict[int, int | None]]:
        crops = tuple(frame[area] for area in self.regions)
        jump_enabled = button_text_is_bright(frame, "+100,000")
        if self.provider is not self.reader.gpu_ocr:
            self.reference = ()
            self.text_fields.clear()
        if (self.reference and jump_enabled == self.jump_enabled
                and all(np.array_equal(before, after) for before, after in zip(self.reference, crops, strict=True))):
            self.reused += 1
            return self.decoded
        self.decoded = self.reader.read_final(frame, self.ranking_rows, cache=self)
        self.reference = tuple(crop.copy() for crop in crops)
        self.jump_enabled = jump_enabled
        self.provider = self.reader.gpu_ocr
        return self.decoded

    def recognize_blocks(self, blocks: dict[str | int, tuple[np.ndarray, float]]) -> dict[str | int, tuple[str, float]]:
        provider = self.reader.gpu_ocr
        engine = provider or self.reader.ocr
        _, height, width = engine.text_rec.rec_image_shape
        # Reusing individual outputs is valid only if removing fields cannot
        # change the width to which RapidOCR pads the remaining fields.
        reusable = all(image.shape[1] * height <= width * image.shape[0] for image, _ in blocks.values())
        keys = {name: (image.shape, scale, image.tobytes()) for name, (image, scale) in blocks.items()} if reusable else {}
        current = {}
        pending = {}
        for name, (image, scale) in blocks.items():
            key = keys.get(name)
            earlier = self.text_fields.get(key) if reusable else None
            if earlier is not None:
                self.text_fields.move_to_end(key)
                current[name] = earlier
            else:
                pending[name] = image, scale
        if pending:
            results = self.reader.read_blocks(list(pending.values()))
            self.reads += 1
            self.blocks_read += len(pending)
            if provider is not self.reader.gpu_ocr:
                self.text_fields.clear()
                if current:
                    current.clear()
                    pending = blocks
                    results = self.reader.read_blocks(list(blocks.values()))
                    self.reads += 1
                    self.blocks_read += len(blocks)
                # The fallback may use a different model layout. Refill on the next read.
                keys.clear()
            self.blocks_reused += len(current)
            for name, result in zip(pending, results, strict=True):
                current[name] = result
                if key := keys.get(name):
                    self.text_fields[key] = result
                    self.text_fields.move_to_end(key)
                    if len(self.text_fields) > 192:
                        self.text_fields.popitem(last=False)
        else:
            self.blocks_reused += len(current)
        return current


class CachedScreenText:
    """Reuse OCR only while the visible text regions are effectively unchanged."""

    AREAS = (
        (np.s_[6:16, 116:201], 4),       # phase and round
        (np.s_[22:159, 203:304], 16),    # cards, prices and standings
        (np.s_[152:174, 145:304], 10),   # controls and settlement buttons
        (np.s_[29:135, 83:225], 46),     # lobby controls, prompts and transient notices
        (np.s_[5:19, 239:293], 5),       # wallet
    )

    def __init__(self, reader: ScreenReader):
        self.reader = reader
        self.reference = None
        self.texts = []
        self.checked_at = float("-inf")
        self.full_reads = 0
        self.cached_reads = 0

    def read(self, frame: np.ndarray, now: float) -> list[Text]:
        compact = cv2.cvtColor(cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if self.reference is not None and now - self.checked_at < 1.35:
            difference = cv2.absdiff(compact, self.reference) > 17
            difference[5:18, 151:168] = False
            new_settlement_totals = (
                np.count_nonzero(difference[131:139, 60:132]) > 4
                and find_text(self.texts, "下一步", SETTLEMENT_LABEL_BOX) is not None
            )
            if not new_settlement_totals and all(
                np.count_nonzero(difference[region]) <= maximum for region, maximum in self.AREAS
            ):
                self.cached_reads += 1
                if find_text(self.texts, ("线索购买", "公共线索", "线索公示", "线索拍卖", "抢拍阶段"), HEADER_RIGHT):
                    fresh, confidence = self.reader.read_static_line(frame[24:59, 615:664], scale=2)
                    other = [t for t in self.texts if not (.48 <= t.x <= .525 and .025 <= t.y <= .092)]
                    if confidence >= .78 and re.fullmatch(r"\d{1,2}", fresh):
                        other.append(Text(fresh, .50, .057, confidence))
                    return other
                return self.texts
        self.full_reads += 1
        self.reference = compact
        self.checked_at = now
        self.texts = self.reader.read(frame)
        return self.texts


class NativeTouchError(RuntimeError):
    pass


class GrayCaptureError(RuntimeError):
    pass


def has_gray_capture_band(pixels: np.ndarray) -> bool:
    """Detect the full-width #ccc band seen in damaged MuMu frames."""
    probe = pixels[::4, ::96, :3]
    rows = np.all((203 <= probe) & (probe <= 205), axis=(1, 2))
    if not rows.any():
        return False
    changes = np.flatnonzero(np.diff(rows.astype(np.int8), prepend=0, append=0))
    for start, end in zip(changes[::2], changes[1::2], strict=True):
        if 0 < start < end < len(rows) and end-start >= 4:
            # Confirm across every pixel after the sparse test. Skip the band's boundary rows.
            band = pixels[4*(start+1):4*(end-1), :, :3]
            if np.all((203 <= band) & (band <= 205)):
                return True
    return False


class MuMu:
    def __init__(self, root: Path, serial: str, index: int, *, native_touch: bool = False,
                 android_version: str = "15.0", preview_only: bool = False):
        self.root = root
        home = root / "nx_device" / android_version / "shell"
        self.adb = [str(home / "adb.exe"), "-s", serial]
        self.serial = serial
        self.index = index
        self.sdk = ct.CDLL(str(home / "sdk" / "external_renderer_ipc.dll"))
        integer = ct.c_int
        pointer = ct.POINTER(integer)
        self.sdk.nemu_connect.argtypes = [ct.c_wchar_p, integer]
        self.sdk.nemu_connect.restype = integer
        self.sdk.nemu_disconnect.argtypes = [integer]
        self.sdk.nemu_disconnect.restype = None
        self.sdk.nemu_get_display_id.argtypes = [integer, ct.c_char_p, integer]
        self.sdk.nemu_get_display_id.restype = integer
        self.sdk.nemu_capture_display.argtypes = [
            integer, integer, integer, pointer, pointer, ct.c_void_p
        ]
        self.sdk.nemu_capture_display.restype = integer
        self.handle = 0
        self.capture_lock = Lock()
        self.gray_frames_discarded = 0
        self.gray_capture_blocked = False
        self.preview_only = preview_only
        self.native_touch_requested = native_touch
        self._native_fingers = None
        self._direct_adb = not any(os.getenv(name) for name in (
            "ADB_SERVER_SOCKET", "ANDROID_ADB_SERVER_ADDRESS", "ANDROID_ADB_SERVER_PORT", "ADB_SERVER_PORT",
        ))
        self._used_direct_adb = False
        self._used_adb_cli = False
        self.tap_latencies_ms: dict[str, list[float]] = {}

    def __enter__(self):
        if self.adb_run("get-state", check=False) != "device":
            self.adb_run("connect", self.serial)
            if self.adb_run("get-state", check=False) != "device":
                raise RuntimeError(f"ADB 未连接到 {self.serial}")
        self.handle = self.sdk.nemu_connect(str(self.root), self.index)
        if not self.handle:
            raise RuntimeError(f"MuMu 原生截图接口无法连接到实例 {self.index}")
        try:
            display = self.sdk.nemu_get_display_id(self.handle, b"default", 0)
            if display != 0:
                raise RuntimeError(f"无法确认截图和触控使用同一屏幕（MuMu 屏幕编号 {display}）")
            self.width, self.height = ct.c_int(), ct.c_int()
            ret = self.sdk.nemu_capture_display(
                self.handle, 0, 0, ct.byref(self.width), ct.byref(self.height), None
            )
            self.size = self.width.value, self.height.value
            if ret:
                raise RuntimeError(f"MuMu 原生接口无法读取画面尺寸（返回码 {ret}）")
            if not self.preview_only and self.size != (1280, 720):
                raise RuntimeError(f"请将 MuMu 游戏画面设为 1280 × 720，当前为 {self.size}")
            w, h = self.size
            if w <= 0 or h <= 0 or w*h > 16_000_000:
                raise RuntimeError(f"MuMu 返回了异常画面尺寸：{self.size}")
            self.buffer = (ct.c_uint8 * (w*h*4))()
            self.pixels = np.ctypeslib.as_array(self.buffer).reshape(h, w, 4)
            self._native_fingers = self._configure_native_touch() if self.native_touch_requested and not self.preview_only else None
        except BaseException:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_):
        self._native_fingers = None
        if self.handle:
            self.sdk.nemu_disconnect(self.handle)
            self.handle = 0

    def adb_run(self, *args: str, check: bool = True) -> str:
        result = subprocess.run(
            [*self.adb, *args], check=check, capture_output=True, text=True, timeout=6
        )
        return result.stdout.strip()

    def _configure_native_touch(self):
        down = getattr(self.sdk, "nemu_input_event_finger_touch_down", None)
        up = getattr(self.sdk, "nemu_input_event_finger_touch_up", None)
        if down is None or up is None:
            return None
        try:
            viewports = self.adb_run("shell", "dumpsys", "input")
        except (OSError, subprocess.SubprocessError):
            return None
        sizes = re.findall(r"Viewport INTERNAL: displayId=0,[^\n]*logicalFrame=\[0, 0, (\d+), (\d+)\][^\n]*isActive=\[1\]",
                           viewports)
        if {tuple(map(int, size)) for size in sizes} != {self.size}:
            return None
        down.argtypes, down.restype = [ct.c_int] * 5, ct.c_int
        up.argtypes, up.restype = [ct.c_int] * 3, ct.c_int
        return down, up

    @property
    def touch_transport(self) -> str:
        if self._native_fingers is not None:
            return "MuMu"
        if self._used_direct_adb and self._used_adb_cli:
            return "ADB 直连和命令行"
        return "ADB 直连" if self._direct_adb else "ADB"

    def screenshot(self, *, gray_attempts: int = 20) -> np.ndarray:
        sdk_errors = gray_frames = 0
        while True:
            with self.capture_lock:
                ret = self.sdk.nemu_capture_display(
                    self.handle, 0, len(self.buffer), ct.byref(self.width),
                    ct.byref(self.height), self.buffer,
                )
                if not ret:
                    size = self.width.value, self.height.value
                    if size != self.size:
                        raise RuntimeError(f"MuMu 画面尺寸从 {self.size} 变为 {size}")
                    self.gray_capture_blocked = has_gray_capture_band(self.pixels)
                    if not self.gray_capture_blocked:
                        return cv2.flip(cv2.cvtColor(self.pixels, cv2.COLOR_RGBA2BGR), 0)
                    self.gray_frames_discarded += 1
            if ret:
                sdk_errors += 1
                if sdk_errors == 2:
                    raise RuntimeError(f"MuMu 原生截图连续失败（返回码 {ret}）")
                time.sleep(.10)
            else:
                gray_frames += 1
                if gray_frames >= gray_attempts:
                    raise GrayCaptureError("MuMu 连续返回带灰条的截图，无法确认当前画面")
                time.sleep(.018)

    def tap(self, button: str) -> None:
        self.tap_at(*BUTTONS[button])

    def tap_at(self, x: int, y: int) -> None:
        if self.preview_only:
            raise RuntimeError("只识图模式不能发送点击")
        if not (0 <= x < self.size[0] and 0 <= y < self.size[1]):
            raise ValueError(f"点击坐标超出 MuMu 画面范围：{(x, y)}")
        started = time.perf_counter()
        if self._native_fingers is not None:
            press, release = self._native_fingers
            with self.capture_lock:
                try:
                    down = press(self.handle, 0, 1, x, y)
                    time.sleep(.05)
                finally:
                    up = release(self.handle, 0, 1)
            if down or up:
                self._native_fingers = None
                raise NativeTouchError(f"MuMu 触控回执异常（按下 {down}，抬起 {up}）")
            self.tap_latencies_ms.setdefault("MuMu", []).append(round((time.perf_counter() - started) * 1000, 1))
            return
        if self._direct_adb:
            try:
                adb_touch(self.serial, x, y)
            except AdbTouchUnavailable:
                self._direct_adb = False
            else:
                self._used_direct_adb = True
                self.tap_latencies_ms.setdefault("ADB 直连", []).append(round((time.perf_counter() - started) * 1000, 1))
                return
        self.adb_run("shell", "input", "tap", str(x), str(y))
        self._used_adb_cli = True
        self.tap_latencies_ms.setdefault("ADB", []).append(round((time.perf_counter() - started) * 1000, 1))


BUTTONS = {
    "大众场": (328, 397),
    "新贵场": (640, 397),
    "富豪场": (952, 397),
    "匹配": (1122, 678),
    "准备": (784, 572),
    "继续": (1099, 666),
    "+20,000": (988, 524),
    "+100,000": (1129, 524),
    "+250,000": (988, 524),
    "+1,000,000": (1129, 524),
    "小幅加价": (988, 524),
    "大幅加价": (1129, 524),
    "最低出价": (880, 666),
    "确认出价": (1099, 666),
    "下一步": (640, 619),
    CONVERSION_NEXT: (783, 602),
    COINS_ACK: (655, 518),
    BID_REJECT_ACK: (655, 433),
    ACTION_UNAVAILABLE_ACK: (655, 433),
}
HEADER_LEFT = (0.37, 0.025, 0.46, 0.09)
HEADER_TIMER = (0.485, 0.025, 0.515, 0.09)
HEADER_RIGHT = (0.54, 0.025, 0.63, 0.09)
BID_TARGET = 120_000
BID_STEP = 20_000
BID_JUMP = 100_000
MAX_RAISES = 2
BID_LABELS = ("确认出价", "请提高出价", "已领先", "资金不足", "余额不足")
FINAL_TITLE_IMAGE = np.s_[26:58, 482:575]
FINAL_PHASE_IMAGE = np.s_[26:58, 689:803]
BID_AMOUNT_IMAGE = np.s_[451:479, 971:1095]
WIDE_BID_AMOUNT_IMAGE = np.s_[451:479, 971:1108]
FINAL_CONFIRM_AMOUNT_IMAGE = np.s_[451:479, 969:1090]
FINAL_RANK_ROWS = (194, 265, 336, 407)
FINAL_RANK_FIELDS = tuple(np.s_[y-19:y+18, 1037:1184] for y in FINAL_RANK_ROWS)
BID_ATTEMPTS_IMAGE = np.s_[603:635, 1032:1061]
BID_CONFIRM_IMAGE = np.s_[645:684, 1034:1168]
LOWEST_BID_IMAGE = np.s_[648:682, 821:937]
BID_RAISE_IMAGE = np.s_[506:542, 943:1029]
BID_INCREMENT_IMAGE = np.s_[506:542, 929:1049]
BID_JUMP_IMAGE = np.s_[506:542, 1070:1190]


def bid_number(text: str) -> int | None:
    if not re.fullmatch(r"(?:\d{1,3}(?:[,，]\d{3})+|\d+)", text):
        return None
    return int(text.replace(",", "").replace("，", ""))


def read_bid_increments(frame: np.ndarray, reader: ScreenReader) -> dict[str, int]:
    increments = {}
    for name, region in (("small", BID_INCREMENT_IMAGE), ("large", BID_JUMP_IMAGE)):
        line, score = reader.read_static_line(frame[region])
        if score >= .86 and line.startswith(("+", "＋")) and (amount := bid_number(line[1:])):
            increments[name] = amount
    return increments


def lowest_bid_available(frame: np.ndarray, reader: ScreenReader) -> bool:
    if not button_text_is_bright(frame, "最低出价"):
        return False
    label, confidence = reader.read_static_line(frame[LOWEST_BID_IMAGE])
    return label == "最低出价" and confidence >= .9


class Stage(Enum):
    LOBBY = "拍卖大亨大厅"
    MATCHING = "匹配中"
    READY = "匹配成功，准备界面"
    BUY_CLUES = "线索购买"
    PUBLIC_CLUES = "公共线索"
    AUCTION_CLUES = "线索拍卖"
    RUSH_NOTICE = "抢拍提示"
    RUSH = "抢拍阶段"
    FINAL = "最终拍卖"
    BID_REJECTED = "出价过低提示"
    ACTION_UNAVAILABLE = "操作状态提示"
    SETTLEMENT = "结算"
    SETTLEMENT_CONVERSION = "研究站物品转化"
    SETTLEMENT_COINS = "获得竞拍硬币"
    TRANSITION = "切换界面"
    UNKNOWN = "暂未识别到对局界面"


@dataclass(frozen=True)
class BidPanel:
    amount: int | None
    attempts_left: int | None
    confirm_label: str | None
    raise_enabled: bool
    confirm_enabled: bool
    highest: int | None = None
    jump_enabled: bool = False


@dataclass(frozen=True)
class Screen:
    stage: Stage
    button: str | None = None
    round_number: int | None = None
    bid_panel: BidPanel | None = None

    @property
    def description(self) -> str:
        if self.round_number is not None:
            return f"第 {self.round_number} 回合 · {self.stage.value}"
        return self.stage.value


def room_selected(frame: np.ndarray, room: str) -> bool:
    # The selected card has a bright yellow line down its left edge.
    x, _ = BUTTONS[room]
    hsv = cv2.cvtColor(frame[223:562, x-155:x-120], cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (19, 145, 165), (41, 255, 255))
    return bool((np.count_nonzero(yellow, axis=0) >= 0.7 * yellow.shape[0]).any())


def button_text_is_bright(frame: np.ndarray, button: str) -> bool:
    x, y = BUTTONS[button]
    patch = frame[y - 10:y + 11, x - 29:x + 30]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray > 180)) > 0.08


def same_final_header(before: np.ndarray, after: np.ndarray) -> bool:
    return all(
        float(cv2.absdiff(before[r], after[r]).mean()) < 7.0
        for r in (FINAL_TITLE_IMAGE, FINAL_PHASE_IMAGE)
    )


def same_button(before: np.ndarray, after: np.ndarray, button: str) -> bool:
    x, y = BUTTONS[button]
    if button == "匹配":
        # The moving chevrons around 匹配 belong to the same active button.
        label = np.s_[y - 9:y + 10, x - 26:x + 27]
        return (
            button_text_is_bright(after, button)
            and float(cv2.absdiff(before[label], after[label]).mean()) < 10.0
        )
    region = np.s_[y - 18:y + 18, x - 65:x + 65]
    if float(cv2.absdiff(before[region], after[region]).mean()) >= 7.0:
        return False
    if button == CONVERSION_NEXT:
        title = np.s_[160:195, 260:1020]
        return (button_text_is_bright(after, button)
                and float(cv2.absdiff(before[title], after[title]).mean()) < 7.0)
    if button == COINS_ACK:
        return button_text_is_bright(after, button) and all(
            float(cv2.absdiff(before[area], after[area]).mean()) < 8.0
            for area in (np.s_[250:273, 616:663], np.s_[423:441, 610:668])
        )
    if button in (BID_REJECT_ACK, ACTION_UNAVAILABLE_ACK):
        title = np.s_[334:362, 460:818]
        return (button_text_is_bright(after, button)
                and float(cv2.absdiff(before[title], after[title]).mean()) < 9.0)
    if button == "最低出价":
        return (same_final_header(before, after) and button_text_is_bright(after, button)
                and all(float((cv2.absdiff(before[area], after[area]).max(axis=2) > 32).mean()) < .008
                        for area in (*FINAL_RANK_FIELDS, BID_ATTEMPTS_IMAGE, LOWEST_BID_IMAGE)))
    if button not in ("继续", "+20,000", "+100,000", "+250,000", "+1,000,000", "小幅加价", "大幅加价", "确认出价"):
        return True
    # Recheck the round number and phase around the timer just before tapping.
    # The timer digits themselves can legitimately change between frames.
    if not same_final_header(before, after):
        return False
    if button != "继续":
        # Keep both the selected amount and the bottom-right button in view
        # while confirming the screenshot is still current.
        regions = (WIDE_BID_AMOUNT_IMAGE, *FINAL_RANK_FIELDS, BID_ATTEMPTS_IMAGE,
                   np.s_[652:680, 1055:1150])
        if not button_text_is_bright(after, button):
            return False
        return all(
            float((cv2.absdiff(before[r], after[r]).max(axis=2) > 32).mean()) < 0.008
            for r in regions
        )
    return True


def same_final_quote(before: np.ndarray, after: np.ndarray) -> bool:
    """Verify the selected amount and the visible ranking digits before confirmation."""
    amount_field = np.s_[451:479, 950:1124]
    if not np.array_equal(before[amount_field], after[amount_field]):
        return False
    for y in FINAL_RANK_ROWS:
        field = np.s_[y-19:y+18, 1037:1144]
        earlier = cv2.cvtColor(before[field], cv2.COLOR_BGR2GRAY) >= 166
        current = cv2.cvtColor(after[field], cv2.COLOR_BGR2GRAY) >= 166
        if not np.array_equal(earlier, current):
            return False
    return np.array_equal(before[BID_ATTEMPTS_IMAGE], after[BID_ATTEMPTS_IMAGE])


def settlement_totals_visible(texts: list[Text]) -> bool:
    return any(0.19 <= item.x <= 0.41 and 0.73 <= item.y <= 0.77 and item.confidence >= 0.68
               and re.fullmatch(r"[+-]?[0-9][0-9,，]*", item.label) for item in texts)


def recognize(frame: np.ndarray, texts: list[Text], *, bidding: bool = False, room: str = "大众场") -> Screen:
    def has(labels, box):
        return find_text(texts, labels, box) is not None

    def active(button, box):
        return button if has(button, box) and button_text_is_bright(frame, button) else None

    def number_in(pattern, box):
        x0, y0, x1, y1 = box
        for item in texts:
            if item.confidence >= 0.78 and x0 <= item.x <= x1 and y0 <= item.y <= y1:
                match = re.fullmatch(pattern, item.label)
                if match:
                    return int(match[1].replace(",", "").replace("，", ""))
        return None

    if has((ACTION_UNAVAILABLE_NOTICE, RUSH_INITIATOR_ONLY_NOTICE), (.33, .44, .68, .53)):
        visible = has("确定", (.46, .575, .56, .625)) and button_text_is_bright(frame, ACTION_UNAVAILABLE_ACK)
        return Screen(Stage.ACTION_UNAVAILABLE, ACTION_UNAVAILABLE_ACK if visible else None)

    if (has("抢拍者", (.51, .41, .58, .45))
            and has("即将进入终拍环节", (.54, .54, .64, .58))):
        return Screen(Stage.RUSH_NOTICE)

    if any(CONVERSION_NOTICE in item.label and item.confidence >= .78
           and .30 <= item.x <= .63 and .22 <= item.y <= .28 for item in texts):
        visible = has("下一步", (.57, .80, .66, .87)) and button_text_is_bright(frame, CONVERSION_NEXT)
        return Screen(Stage.SETTLEMENT_CONVERSION, CONVERSION_NEXT if visible else None)

    if has("获得", (.45, .335, .55, .39)) and has("竞拍硬币", (.45, .565, .55, .625)):
        visible = has("确认", (.47, .69, .55, .75)) and button_text_is_bright(frame, COINS_ACK)
        return Screen(Stage.SETTLEMENT_COINS, COINS_ACK if visible else None)

    if has("下一步", SETTLEMENT_LABEL_BOX):
        button = "下一步" if button_text_is_bright(frame, "下一步") else None
        return Screen(Stage.SETTLEMENT, button)

    rejection = "".join(item.label for item in sorted(texts, key=lambda item: item.x)
                        if item.confidence >= .78 and .26 < item.x < .74 and .45 < item.y < .52)
    if "出价过低" in rejection and "请按最新价格重新出价" in rejection:
        visible = has("确定", (.46, .575, .56, .625)) and button_text_is_bright(frame, BID_REJECT_ACK)
        return Screen(Stage.BID_REJECTED, BID_REJECT_ACK if visible else None)

    if has("最终拍卖", HEADER_LEFT) or has("出价阶段", HEADER_RIGHT):
        if not bidding:
            return Screen(Stage.FINAL)
        confirm_box = (0.81, 0.89, 0.91, 0.96)
        confirm = find_text(texts, BID_LABELS, confirm_box)
        return Screen(
            Stage.FINAL,
            bid_panel=BidPanel(
                amount=number_in(r"我的出价[:：]([0-9][0-9,，]*)", (0.69, 0.61, 0.84, 0.68)),
                attempts_left=number_in(r"可出价次数[:：]([0-9]+)", (0.69, 0.82, 0.85, 0.88)),
                confirm_label=confirm.label if confirm else None,
                raise_enabled=bool(active("+20,000", (0.73, 0.70, 0.82, 0.76))),
                confirm_enabled=bool(active("确认出价", confirm_box)),
                highest=number_in(r"([0-9][0-9,，]*)", (0.812, 0.246, 0.894, 0.295)),
                jump_enabled=bool(active("+100,000", (.83, .70, .94, .76))),
            ),
        )

    loading_round = number_in(r"第([1-4])/4回合", (0.40, 0.36, 0.60, 0.47))
    if loading_round:
        return Screen(Stage.TRANSITION, round_number=loading_round)

    phases = {
        "线索购买": Stage.BUY_CLUES,
        "线索公示": Stage.PUBLIC_CLUES,
        "公共线索": Stage.PUBLIC_CLUES,
        "线索拍卖": Stage.AUCTION_CLUES,
        "抢拍阶段": Stage.RUSH,
    }
    title = find_text(texts, tuple(phases), HEADER_RIGHT)
    if title:
        number = number_in(r"第([1-4])回合", HEADER_LEFT)
        stage = phases[title.label]
        countdown = number_in(r"([0-9]{1,2})", HEADER_TIMER)
        advance = None
        if stage in (Stage.BUY_CLUES, Stage.PUBLIC_CLUES) and number and (countdown is None or countdown >= 3):
            advance = active("继续", (0.82, 0.89, 0.90, 0.955))
        return Screen(stage, advance, number)

    if has("匹配成功", (0.39, 0.23, 0.61, 0.34)):
        expected_room = has(room, (0.41, 0.35, 0.59, 0.47))
        return Screen(Stage.READY, active("准备", (0.56, 0.74, 0.66, 0.84)) if expected_room else None)
    if has("匹配中", (0.40, 0.35, 0.60, 0.44)):
        return Screen(Stage.MATCHING)

    if (
        has("拍卖大亨", (0.10, 0.02, 0.24, 0.10))
        and has("大众场", (0.20, 0.50, 0.30, 0.60))
        and has("匹配", (0.83, 0.90, 0.93, 0.98))
    ):
        x = BUTTONS[room][0] / 1280
        button = None
        if has(room, (x-.08, .51, x+.08, .59)):
            button = active("匹配", (0.83, 0.90, 0.93, 0.98)) if room_selected(frame, room) else room
        return Screen(Stage.LOBBY, button)

    return Screen(Stage.UNKNOWN)


class BidPlan:
    def __init__(self, target: int = BID_TARGET, max_raises: int = MAX_RAISES,
                 origin: BidPanel | None = None, *, allow_jump: bool = False, step: int = BID_STEP,
                 jump: int = BID_JUMP, dynamic_controls: bool = False):
        self.target = target
        self.max_raises = max_raises
        self.starting_amount = origin.amount if origin else None
        self.starting_highest = origin.highest if origin else None
        self.attempts = origin.attempts_left if origin else 5
        self.saw_confirm = origin is None or (origin.confirm_enabled and origin.amount is not None
                                              and origin.highest is not None and origin.amount > origin.highest)
        self.allow_jump = allow_jump
        self.step, self.jump = step, jump
        self.step_button, self.jump_button = ("小幅加价", "大幅加价") if dynamic_controls else (f"+{step:,}", f"+{jump:,}")
        self.added = 0
        self.raises = 0
        self.finished = False
        self.submitted = False
        self.stop_reason: str | None = None

    def stop(self, reason: str) -> None:
        self.finished = True
        self.stop_reason = reason

    def next_button(self, panel: BidPanel) -> str | None:
        if self.finished:
            return None
        if (
            self.starting_highest is not None and panel.highest is not None
            and panel.highest != self.starting_highest
        ):
            self.stop("最高价变化")
        elif self.attempts is not None and panel.attempts_left is not None and panel.attempts_left < self.attempts:
            self.stop("可出价次数变化")
        elif panel.confirm_label in ("已领先", "资金不足", "余额不足"):
            self.stop(panel.confirm_label)
        elif self.saw_confirm and panel.confirm_label == "请提高出价":
            self.stop(panel.confirm_label)
        if (
            self.finished or panel.amount is None or not self.attempts or panel.attempts_left != self.attempts
            or panel.highest is None or panel.highest >= self.target
        ):
            return None
        if self.starting_amount is not None and panel.amount != self.starting_amount + self.added:
            return None
        # A rolling amount can briefly show the confirm label before the increment lands.
        if panel.confirm_label == "确认出价":
            self.saw_confirm |= panel.confirm_enabled and panel.amount > panel.highest
        elif panel.confirm_label != "请提高出价":
            return None
        gap = self.target - panel.amount
        if gap == 0:
            return "确认出价" if panel.confirm_enabled and panel.confirm_label == "确认出价" else None
        remaining_raises, remainder = divmod(gap, self.step)
        available_taps = self.max_raises - self.raises
        if (self.allow_jump and panel.jump_enabled and gap >= self.jump and remainder == 0
                and 0 < gap//self.jump + (gap % self.jump)//self.step <= available_taps):
            return self.jump_button
        if remainder == 0 and 0 < remaining_raises <= available_taps and panel.raise_enabled:
            return self.step_button
        return None

    def applied(self, panel: BidPanel, button: str) -> None:
        if button in (self.step_button, self.jump_button):
            if self.starting_amount is None:
                self.starting_amount = panel.amount
                self.starting_highest = panel.highest
            self.raises += 1
            self.added += self.jump if button == self.jump_button else self.step
        if button == "确认出价":
            self.finished = True
            self.submitted = True


class Round:
    def __init__(self, *, bidding: bool = False):
        self.matching = False
        self.prepare_taps = 0
        self.in_round = False
        self.final = False
        self.saw_settlement = False
        self.settlement_taps = 0
        self.conversion_taps = 0
        self.coin_taps = 0
        self.rejection_taps = 0
        self.action_ack_taps = 0
        self.continue_taps: dict[tuple[Stage, int | None], int] = {}
        self.lobby_since: float | None = None
        self.match_wallet: int | None = None
        self.done = False
        self.last: Screen | None = None
        self.consecutive = 0
        self.last_tap = float("-inf")
        self.bid_plan = BidPlan() if bidding else None

    def next_button(self, screen: Screen, now: float, *, paid_room_wallet: int | None = None,
                    settlement_recorded: bool = True) -> str | None:
        self.consecutive = self.consecutive + 1 if screen == self.last else 1
        self.last = screen
        stage = screen.stage
        if stage is Stage.ACTION_UNAVAILABLE:
            if screen.button and now-self.last_tap >= .8:
                if self.action_ack_taps >= 3:
                    raise RuntimeError("操作状态提示的「确定」仍未生效")
                return screen.button
            return None
        self.action_ack_taps = 0
        if stage == Stage.LOBBY:
            if self.lobby_since is None:
                self.lobby_since = now
            stable_time = now - self.lobby_since
            if self.in_round:
                if self.saw_settlement and self.consecutive >= 2:
                    self.done = True
                elif stable_time >= 5:
                    raise RuntimeError("对局后回到大厅，未识别到结算")
                return None
            if self.matching and stable_time < 5:
                # A paid-room cancellation restores the active lobby without deducting entry.
                if (screen.button != "匹配" or not self.prepare_taps or stable_time < 1.5
                        or self.consecutive < 2 or paid_room_wallet is None or paid_room_wallet != self.match_wallet):
                    return None
            return screen.button

        self.lobby_since = None
        if stage in (Stage.MATCHING, Stage.READY):
            self.matching = True
            if not self.in_round and self.prepare_taps < 3 and now - self.last_tap >= 1.5:
                return screen.button
            return None
        if stage is Stage.BID_REJECTED:
            self.in_round = self.final = True
            if self.bid_plan:
                self.bid_plan.stop("出价过低")
            if screen.button and (self.rejection_taps == 0 or now-self.last_tap >= 2):
                if self.rejection_taps >= 3:
                    raise RuntimeError("出价过低提示的「确定」仍未生效")
                return screen.button
            return None
        if stage in (Stage.SETTLEMENT, Stage.SETTLEMENT_CONVERSION, Stage.SETTLEMENT_COINS):
            self.in_round = True
            self.saw_settlement = True
            if stage is Stage.SETTLEMENT_COINS:
                if screen.button and (self.coin_taps == 0 or now - self.last_tap >= 2):
                    if self.coin_taps >= 3:
                        raise RuntimeError("竞拍硬币领取页的「确认」仍未生效")
                    return screen.button
                return None
            if stage is Stage.SETTLEMENT_CONVERSION:
                if screen.button and (self.conversion_taps == 0 or now - self.last_tap >= 2):
                    if self.conversion_taps >= 3:
                        raise RuntimeError("研究站物品转化页的「下一步」仍未生效")
                    return screen.button
                return None
            if not settlement_recorded:
                return None
            if screen.button and now - self.last_tap >= (2 if self.settlement_taps else .6):
                if self.settlement_taps >= 3:
                    raise RuntimeError("结算页的「下一步」仍未生效")
                return screen.button
            return None
        if stage == Stage.FINAL:
            self.in_round = True
            self.final = True
            if self.bid_plan and screen.bid_panel:
                return self.bid_plan.next_button(screen.bid_panel)
            return None
        if stage in (Stage.TRANSITION, Stage.RUSH_NOTICE):
            self.in_round = True
            return None
        if stage in (Stage.BUY_CLUES, Stage.PUBLIC_CLUES, Stage.AUCTION_CLUES, Stage.RUSH):
            self.in_round = True
            if (not self.final and self.continue_taps.get((stage, screen.round_number), 0) < 3
                    and now - self.last_tap >= 1.5):
                return screen.button
        return None

    def applied(self, screen: Screen, button: str, now: float, *, paid_room_wallet: int | None = None) -> None:
        if button == "匹配":
            self.matching = True
            self.prepare_taps = 0
            self.lobby_since = now
            self.match_wallet = paid_room_wallet
        if button == "准备":
            self.prepare_taps += 1
        if button == "继续":
            key = screen.stage, screen.round_number
            self.continue_taps[key] = self.continue_taps.get(key, 0) + 1
        if button == "下一步":
            self.settlement_taps += 1
        if button == CONVERSION_NEXT:
            self.conversion_taps += 1
        if button == COINS_ACK:
            self.coin_taps += 1
        if button == BID_REJECT_ACK:
            self.rejection_taps += 1
        if button == ACTION_UNAVAILABLE_ACK:
            self.action_ack_taps += 1
        if self.bid_plan and screen.bid_panel:
            self.bid_plan.applied(screen.bid_panel, button)
        self.last_tap = now


def run(device: MuMu, reader: ScreenReader, timeout: int, inspect: bool, *, bidding: bool = False) -> None:
    round_ = Round(bidding=bidding)
    started = time.monotonic()
    previous_status = ""
    previous_bid_status = None
    final_reference = None
    text_cache = CachedScreenText(reader)
    while time.monotonic() - started < timeout:
        frame = device.screenshot()
        if final_reference is not None and same_final_header(final_reference, frame):
            screen = Screen(Stage.FINAL, bid_panel=reader.read_bid_panel(frame))
        else:
            screen = recognize(frame, text_cache.read(frame, time.monotonic()), bidding=bidding)
            if bidding and screen.stage == Stage.FINAL:
                final_reference = frame
            elif screen.stage != Stage.UNKNOWN:
                final_reference = None
        now = time.monotonic()
        button = round_.next_button(screen, now)
        if inspect:
            print(f"当前画面：{screen.description}")
            if button:
                print(f"候选按钮：{button}，坐标 {BUTTONS[button]}")
            else:
                print("当前画面没有匹配到可点击按钮")
            return
        if screen.description != previous_status:
            print(screen.description, flush=True)
            previous_status = screen.description
        if screen.bid_panel and screen.bid_panel.confirm_label:
            panel = screen.bid_panel
            bid_status = panel.confirm_label, panel.attempts_left, panel.highest
            if bid_status != previous_bid_status:
                amount = f"{panel.amount:,}" if panel.amount is not None else "未识别"
                attempts = panel.attempts_left if panel.attempts_left is not None else "未识别"
                highest = f"{panel.highest:,}" if panel.highest is not None else "未识别"
                print(
                    f"出价状态「{panel.confirm_label}」，报价 {amount}，可出价次数 {attempts}，"
                    f"最高已出价 {highest}", flush=True,
                )
                previous_bid_status = bid_status
        if round_.done:
            print("已回到拍卖大亨大厅，一局结束。", flush=True)
            return
        in_fast_bid = bidding and screen.stage == Stage.FINAL
        settle = button in ("下一步", CONVERSION_NEXT, COINS_ACK, BID_REJECT_ACK, ACTION_UNAVAILABLE_ACK)
        minimum_delay = 0.24 if in_fast_bid or settle else 1.0
        if (
            button and (settle or round_.consecutive >= 2) and now - round_.last_tap >= minimum_delay
            and same_button(frame, device.screenshot(), button)
        ):
            device.tap(button)
            round_.applied(screen, button, now)
            if screen.bid_panel and screen.bid_panel.amount is not None:
                print(f"点击「{button}」，当时报价 {screen.bid_panel.amount:,}", flush=True)
            else:
                print(f"点击「{button}」", flush=True)
        time.sleep(0.035 if in_fast_bid else 0.25)
    raise RuntimeError(f"单局超时，已停止。最后识别：{previous_status}")


def main(*, bidding: bool = False) -> int:
    parser = argparse.ArgumentParser(description="识图执行一局拍卖大亨大众场")
    parser.add_argument("--inspect", action="store_true", help="只识别当前画面，不点击")
    parser.add_argument("--timeout", type=int, default=600, help="单局最长秒数")
    parser.add_argument("--mumu", type=Path, default=DEFAULT_ROOT, help="MuMu 安装根目录")
    parser.add_argument("--serial", default=DEFAULT_SERIAL, help="ADB 地址")
    parser.add_argument("--instance", type=int, default=0, help="MuMu 实例编号")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout 必须大于 0")
    cv2.setNumThreads(1)
    try:
        reader = ScreenReader()
        with MuMu(args.mumu, args.serial, args.instance) as device:
            run(device, reader, args.timeout, args.inspect, bidding=bidding)
    except KeyboardInterrupt:
        print("已停止。")
        return 130
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"停止：{error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
