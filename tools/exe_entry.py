"""Entry point of the Windows executable built by ``.github/workflows/release.yml`` (PyInstaller).

* double-click ``open-ai-hci.exe``       -> the desktop control panel (its own console window is hidden)
* ``open-ai-hci.exe doctor`` / ``selftest`` / ``run --websocket`` ...  -> the normal command line
* ``open-ai-hci.exe -m open_ai_hci record ...``  -> what the control panel's Record / Train buttons run: they start
  ``sys.executable -m open_ai_hci ...``, and in a frozen program ``sys.executable`` is this exe, which has no ``-m``.
"""
from __future__ import annotations

import multiprocessing
import sys
from collections.abc import Callable, Sequence


def _hide_own_console() -> None:
    """Hide the console window Windows opened for a double-click (but never a terminal the user started us from)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        pids = (ctypes.c_uint * 4)()
        if kernel32.GetConsoleProcessList(pids, 4) == 1:  # only this process is attached: it was a double-click
            hwnd = kernel32.GetConsoleWindow()
            if hwnd:
                ctypes.windll.user32.ShowWindow(hwnd, 0)
    except Exception:  # cosmetic only
        pass


def dispatch(argv: Sequence[str], *, cli: Callable[[list[str]], int], gui: Callable[[list[str]], int], hide_console: Callable[[], None]) -> int:
    """Decide what the executable should do for ``argv`` (everything after the program name)."""
    args = list(argv)
    if args[:2] == ["-m", "open_ai_hci"]:
        return cli(args[2:])
    if not args:
        hide_console()
        return gui([])
    return cli(args)


def main() -> int:
    multiprocessing.freeze_support()
    from open_ai_hci.__main__ import main as cli_main
    from open_ai_hci.ui.gui import main as gui_main

    return dispatch(sys.argv[1:], cli=cli_main, gui=gui_main, hide_console=_hide_own_console)


if __name__ == "__main__":
    raise SystemExit(main())
