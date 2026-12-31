from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tower_bot.bot import TowerBot
from tower_bot.config import BotConfig
from tower_bot.humanizer import TapAction
from tower_bot.input_ctrl import InputController


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="External CV bot for 2D mobile game 'Башня'"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.json"),
        help="Path to JSON config file (default: config.json)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show live OpenCV debug overlay with scan strips, velocity, and t_hit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full vision & prediction pipeline without sending mouse clicks",
    )
    parser.add_argument(
        "--latency-ms",
        type=float,
        default=None,
        help="Override predictor.latency_sec in milliseconds (e.g. 70)",
    )
    parser.add_argument(
        "--instant",
        action="store_true",
        help="Click instantly at alignment (latency=0ms, disables latency auto-tune & timing jitter)",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Record per-floor CSV telemetry and snapshots on cuts > 5px into recordings/",
    )
    parser.add_argument(
        "--test-click",
        action="store_true",
        help="Check permissions, focus window under thumb_zone, and send 1 test click then exit",
    )
    return parser.parse_args()


def _run_test_click(cfg: BotConfig) -> None:
    tz = cfg.thumb_zone
    cx = int(tz.left + tz.width * 0.5)
    cy = int(tz.top + tz.height * 0.5)
    print(f"[TEST-CLICK] thumb_zone=({tz.left}, {tz.top}, {tz.width}x{tz.height}) -> center=({cx}, {cy})")

    if sys.platform == "darwin":
        from tower_bot.macos import (
            check_macos_permissions,
            find_window_at,
            focus_window_at,
            print_macos_permission_warnings,
        )

        perms = check_macos_permissions()
        print(
            f"[macOS] Permissions: Accessibility={perms.accessibility}, "
            f"ScreenRecording={perms.screen_recording}"
        )
        print_macos_permission_warnings(perms)
        found = find_window_at(cx, cy)
        print(f"[macOS] Window under thumb_zone center: {found}")
        focus_window_at(cx, cy)

    ctrl = InputController(dry_run=False)
    ctrl.tap(TapAction(x=cx, y=cy, hold_sec=0.075, drag_dx=0, drag_dy=0))
    print("[TEST-CLICK] Sent 1 tap. Check if the game reacted!")


def main() -> None:
    args = parse_args()
    if not args.config.exists():
        raise FileNotFoundError(
            f"Config file '{args.config}' not found. "
            f"Run 'python calibrate.py' first or copy 'config.example.json' to 'config.json'."
        )

    cfg = BotConfig.load(args.config)
    if args.test_click:
        _run_test_click(cfg)
        return

    if args.instant:
        cfg.predictor.latency_sec = 0.0
        cfg.predictor.auto_tune_latency = False
        cfg.humanizer.timing_jitter_std_ms = 0.0
        cfg.humanizer.timing_jitter_cap_ms = 0.0
        print("[MODE] Instant click mode enabled (latency=0ms, auto_tune=off, timing_jitter=0ms)")
    elif args.latency_ms is not None:
        cfg.predictor.latency_sec = max(0.0, args.latency_ms / 1000.0)

    bot = TowerBot(
        config=cfg,
        dry_run=args.dry_run,
        debug_view=args.debug,
        config_path=args.config,
        record=args.record,
    )
    bot.run()


if __name__ == "__main__":
    main()
