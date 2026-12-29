from __future__ import annotations

import argparse
from pathlib import Path

from tower_bot.bot import TowerBot
from tower_bot.config import BotConfig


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
        "--record",
        action="store_true",
        help="Record per-floor CSV telemetry and snapshots on cuts > 5px into recordings/",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.config.exists():
        raise FileNotFoundError(
            f"Config file '{args.config}' not found. "
            f"Run 'python calibrate.py' first or copy 'config.example.json' to 'config.json'."
        )

    cfg = BotConfig.load(args.config)
    if args.latency_ms is not None:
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
