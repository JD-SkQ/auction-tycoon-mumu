"""Mirror a foreground terminal's output to a log beside the scripts."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", required=True)
    parser.add_argument("--log", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("缺少要启动的程序")
    if sys.platform == "win32":
        import ctypes

        set_title = ctypes.windll.kernel32.SetConsoleTitleW
        set_title.argtypes = [ctypes.c_wchar_p]
        set_title(args.title)

    with args.log.open("ab", buffering=0) as log:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as child:
            for line in child.stdout:
                log.write(line)
                print(line.decode("utf-8", errors="replace"), end="", flush=True)
            return child.wait()


if __name__ == "__main__":
    raise SystemExit(main())
