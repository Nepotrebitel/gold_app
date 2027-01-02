from __future__ import annotations

import ctypes
import sys
import time
from ctypes import wintypes

from .humanizer import TapAction


def precise_sleep(seconds: float) -> None:
    """Sub-millisecond accurate sleep using coarse OS sleep + perf_counter spin-wait."""
    if seconds <= 0.0:
        return
    target = time.perf_counter() + seconds
    # macOS timer coalescing can wake 3-5ms late; keep a wider spin-wait margin on darwin
    spin_margin = 0.006 if sys.platform == "darwin" else 0.0025
    coarse = seconds - spin_margin
    if coarse > 0.0:
        time.sleep(coarse)
    while time.perf_counter() < target:
        pass


if sys.platform == "win32":
    # Direct Win32 SendInput structures for minimal latency and multi-monitor accuracy
    _INPUT_MOUSE = 0
    _MOUSEEVENTF_MOVE = 0x0001
    _MOUSEEVENTF_LEFTDOWN = 0x0002
    _MOUSEEVENTF_LEFTUP = 0x0004
    _MOUSEEVENTF_ABSOLUTE = 0x8000
    _MOUSEEVENTF_VIRTUALDESK = 0x4000

    _SM_XVIRTUALSCREEN = 76
    _SM_YVIRTUALSCREEN = 77
    _SM_CXVIRTUALSCREEN = 78
    _SM_CYVIRTUALSCREEN = 79

    _ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", _ULONG_PTR),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [("mi", _MOUSEINPUT)]

    class _INPUT(ctypes.Structure):
        _anonymous_ = ("u",)
        _fields_ = [
            ("type", wintypes.DWORD),
            ("u", _INPUT_UNION),
        ]

    _user32 = ctypes.windll.user32
    _user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int)
    _user32.SendInput.restype = wintypes.UINT


class InputController:
    """Low-latency cross-platform mouse tapper (Win32 SendInput on Windows, Quartz CGEvent on macOS, pynput on Linux)."""

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self._pynput_mouse = None
        self._mac_mouse = None
        if not dry_run:
            if sys.platform == "darwin":
                from .macos import MacOSMouseController

                self._mac_mouse = MacOSMouseController()
            elif sys.platform != "win32":
                from pynput.mouse import Button, Controller

                self._pynput_mouse = Controller()
                self._pynput_left = Button.left

    def _win32_send_mouse(self, dx: int, dy: int, flags: int) -> None:
        inp = _INPUT(
            type=_INPUT_MOUSE,
            mi=_MOUSEINPUT(dx=dx, dy=dy, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=0),
        )
        _user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))

    def _win32_abs_coords(self, x: int, y: int) -> tuple[int, int]:
        vx = _user32.GetSystemMetrics(_SM_XVIRTUALSCREEN)
        vy = _user32.GetSystemMetrics(_SM_YVIRTUALSCREEN)
        vw = max(1, _user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN))
        vh = max(1, _user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN))
        nx = int(round((x - vx) * 65535 / max(1, vw - 1)))
        ny = int(round((y - vy) * 65535 / max(1, vh - 1)))
        return nx, ny

    def tap(self, action: TapAction, pre_delay_sec: float = 0.0) -> None:
        """Execute a humanized press-hold-(optional micro-drag)-release."""
        if self.dry_run:
            if pre_delay_sec > 0.0:
                precise_sleep(pre_delay_sec)
            return

        if sys.platform == "darwin":
            assert self._mac_mouse is not None
            self._mac_mouse.tap(
                x=action.x,
                y=action.y,
                hold_sec=action.hold_sec,
                drag_dx=action.drag_dx,
                drag_dy=action.drag_dy,
                pre_delay_sec=pre_delay_sec,
                sleep_fn=precise_sleep,
            )
            return

        if pre_delay_sec > 0.0:
            precise_sleep(pre_delay_sec)

        if sys.platform == "win32":
            nx, ny = self._win32_abs_coords(action.x, action.y)
            self._win32_send_mouse(
                nx,
                ny,
                _MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK,
            )
            self._win32_send_mouse(0, 0, _MOUSEEVENTF_LEFTDOWN)

            if action.drag_dx != 0 or action.drag_dy != 0:
                half = action.hold_sec * 0.5
                precise_sleep(half)
                nx2, ny2 = self._win32_abs_coords(
                    action.x + action.drag_dx,
                    action.y + action.drag_dy,
                )
                self._win32_send_mouse(
                    nx2,
                    ny2,
                    _MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK,
                )
                precise_sleep(action.hold_sec - half)
            else:
                precise_sleep(action.hold_sec)

            self._win32_send_mouse(0, 0, _MOUSEEVENTF_LEFTUP)
        else:
            assert self._pynput_mouse is not None
            self._pynput_mouse.position = (action.x, action.y)
            self._pynput_mouse.press(self._pynput_left)
            if action.drag_dx != 0 or action.drag_dy != 0:
                half = action.hold_sec * 0.5
                precise_sleep(half)
                self._pynput_mouse.position = (
                    action.x + action.drag_dx,
                    action.y + action.drag_dy,
                )
                precise_sleep(action.hold_sec - half)
            else:
                precise_sleep(action.hold_sec)
            self._pynput_mouse.release(self._pynput_left)
