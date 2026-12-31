from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Callable


@dataclass(slots=True)
class MacOSPermissions:
    accessibility: bool
    screen_recording: bool


def check_macos_permissions() -> MacOSPermissions:
    """Check macOS Accessibility and Screen Recording permissions."""
    if sys.platform != "darwin":
        return MacOSPermissions(accessibility=True, screen_recording=True)

    accessibility = True
    screen_recording = True
    try:
        import ApplicationServices

        accessibility = bool(ApplicationServices.AXIsProcessTrusted())
    except Exception:
        pass

    try:
        import Quartz

        if hasattr(Quartz, "CGPreflightScreenCaptureAccess"):
            screen_recording = bool(Quartz.CGPreflightScreenCaptureAccess())
    except Exception:
        pass

    return MacOSPermissions(
        accessibility=accessibility,
        screen_recording=screen_recording,
    )


def print_macos_permission_warnings(perms: MacOSPermissions) -> None:
    """Print actionable warnings if macOS permissions are missing."""
    if perms.accessibility and perms.screen_recording:
        return

    print("\n[macOS WARNING] Не выданы системные разрешения macOS:")
    if not perms.screen_recording:
        print(
            "  - Screen Recording (Запись экрана): НЕТ ДОСТУПА "
            "-> бот может видеть чёрный экран / обои вместо окна игры."
        )
    if not perms.accessibility:
        print(
            "  - Accessibility (Универсальный доступ): НЕТ ДОСТУПА "
            "-> macOS молча игнорирует клики бота!"
        )
    print(
        "  Открой: Системные настройки -> Конфиденциальность и безопасность -> "
        "добавь Терминал (и/или VS Code / Antigravity) и перезапусти его через Cmd+Q.\n"
    )


def find_window_at(x: int, y: int) -> tuple[int, str] | None:
    """Return (owner_pid, owner_name) of the topmost normal window containing logical point (x, y)."""
    if sys.platform != "darwin":
        return None
    try:
        import Quartz

        options = (
            Quartz.kCGWindowListOptionOnScreenOnly
            | Quartz.kCGWindowListExcludeDesktopElements
        )
        win_list = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID)
        if not win_list:
            return None
        for win in win_list:
            layer = int(win.get("kCGWindowLayer", 0))
            if layer != 0:
                continue
            bounds = win.get("kCGWindowBounds")
            if not bounds:
                continue
            bx = float(bounds.get("X", 0))
            by = float(bounds.get("Y", 0))
            bw = float(bounds.get("Width", 0))
            bh = float(bounds.get("Height", 0))
            if bx <= x <= (bx + bw) and by <= y <= (by + bh):
                pid = int(win.get("kCGWindowOwnerPID", 0))
                name = str(win.get("kCGWindowOwnerName", ""))
                if pid > 0:
                    return pid, name
    except Exception:
        return None
    return None


def focus_window_at(x: int, y: int) -> str | None:
    """Activate the application owning the window under (x, y) so clicks aren't swallowed."""
    if sys.platform != "darwin":
        return None
    found = find_window_at(x, y)
    if found is None:
        return None
    pid, owner_name = found
    try:
        import AppKit

        app = AppKit.NSRunningApplication.runningApplicationWithProcessIdentifier_(pid)
        if app is not None and not app.isActive():
            app.activateWithOptions_(AppKit.NSApplicationActivateIgnoringOtherApps)
            time.sleep(0.05)
        return owner_name
    except Exception:
        return owner_name


class MacOSMouseController:
    """
    Native Quartz CGEvent mouse tapper for macOS.

    Fixes two critical pynput bugs on macOS:
    1. Passes explicit (x, y) coordinates directly to LeftMouseDown/Dragged/Up
       instead of reading stale NSEvent.mouseLocation() right after MouseMoved.
    2. Sets kCGMouseEventClickState = 1 so iPhone Mirroring (ScreenContinuity)
       and SDL2 (scrcpy) reliably register synthetic taps.
    """

    def __init__(self, move_settle_sec: float = 0.002) -> None:
        import Quartz

        self._q = Quartz
        self._move_settle_sec = max(0.0, float(move_settle_sec))
        self._source = Quartz.CGEventSourceCreate(
            Quartz.kCGEventSourceStateHIDSystemState
        )

    def _post_mouse(
        self,
        event_type: int,
        x: float,
        y: float,
        button: int = 0,
        click_state: int | None = None,
    ) -> None:
        ev = self._q.CGEventCreateMouseEvent(
            self._source, event_type, (float(x), float(y)), button
        )
        if click_state is not None:
            self._q.CGEventSetIntegerValueField(
                ev, self._q.kCGMouseEventClickState, int(click_state)
            )
        self._q.CGEventPost(self._q.kCGHIDEventTap, ev)

    def tap(
        self,
        x: int,
        y: int,
        hold_sec: float,
        drag_dx: int = 0,
        drag_dy: int = 0,
        pre_delay_sec: float = 0.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        q = self._q
        # Move cursor early during pre_delay_sec so move_settle_sec adds 0ms latency when possible
        if pre_delay_sec > self._move_settle_sec:
            sleep_fn(pre_delay_sec - self._move_settle_sec)
            self._post_mouse(q.kCGEventMouseMoved, x, y, button=0)
            if self._move_settle_sec > 0.0:
                sleep_fn(self._move_settle_sec)
        else:
            self._post_mouse(q.kCGEventMouseMoved, x, y, button=0)
            wait_after_move = max(pre_delay_sec, self._move_settle_sec)
            if wait_after_move > 0.0:
                sleep_fn(wait_after_move)

        self._post_mouse(
            q.kCGEventLeftMouseDown,
            x,
            y,
            button=q.kCGMouseButtonLeft,
            click_state=1,
        )

        x_end, y_end = x, y
        if drag_dx != 0 or drag_dy != 0:
            half = hold_sec * 0.5
            sleep_fn(half)
            x_end = x + drag_dx
            y_end = y + drag_dy
            self._post_mouse(
                q.kCGEventLeftMouseDragged,
                x_end,
                y_end,
                button=q.kCGMouseButtonLeft,
                click_state=1,
            )
            sleep_fn(hold_sec - half)
        else:
            sleep_fn(hold_sec)

        self._post_mouse(
            q.kCGEventLeftMouseUp,
            x_end,
            y_end,
            button=q.kCGMouseButtonLeft,
            click_state=1,
        )
