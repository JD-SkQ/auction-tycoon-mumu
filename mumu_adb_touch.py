"""Send the emulator's standard Android tap through an already running local ADB server."""

import socket
from struct import Struct


_SHELL_HEADER = Struct("<BI")


class AdbTouchUnavailable(RuntimeError):
    """The server refused the command or failed before it was sent."""


class _ServiceRefused(Exception):
    pass


def _read_exact(stream, size: int) -> bytes:
    payload = stream.read(size)
    if len(payload) != size:
        raise OSError("ADB 连接在返回完整回执前关闭")
    return payload


def _request(connection, stream, service: str) -> None:
    value = service.encode("ascii")
    connection.sendall(f"{len(value):04x}".encode("ascii") + value)
    status = _read_exact(stream, 4)
    if status == b"FAIL":
        size = int(_read_exact(stream, 4), 16)
        raise _ServiceRefused(_read_exact(stream, size).decode("utf-8", errors="replace"))
    if status != b"OKAY":
        raise OSError("ADB 服务返回未知状态")


def tap(serial: str, x: int, y: int) -> None:
    sent = False
    try:
        with socket.create_connection(("127.0.0.1", 5037), timeout=1) as connection, connection.makefile("rb") as stream:
            _request(connection, stream, f"host:transport:{serial}")
            sent = True
            _request(connection, stream, f"shell,v2,raw:input tap {x:d} {y:d}")
            while True:
                channel, length = _SHELL_HEADER.unpack(_read_exact(stream, _SHELL_HEADER.size))
                if length > 65_536 or channel not in (1, 2, 3):
                    raise OSError("ADB 触控回执格式异常")
                payload = _read_exact(stream, length)
                if channel == 3:
                    if payload != b"\0":
                        raise RuntimeError(f"ADB 触控返回异常退出码 {payload.hex()}")
                    return
    except _ServiceRefused as error:
        raise AdbTouchUnavailable(str(error)) from error
    except (OSError, ValueError) as error:
        if not sent:
            raise AdbTouchUnavailable(str(error)) from error
        # Losing the acknowledgement does not establish that the tap failed.
        raise RuntimeError(f"ADB 触控已发送，回执异常：{error}") from error
