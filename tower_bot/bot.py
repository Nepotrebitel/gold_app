from __future__ import annotations

import csv
from datetime import datetime
import sys
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pynput import keyboard

from .capture import ScreenCapture
from .config import BotConfig
from .humanizer import Humanizer
from .input_ctrl import InputController
from .predictor import DropPredictor, PredictionDecision
from .vision import IsometricTowerVision, VisionScanResult


class TowerBot:
    """Universal real-time loop: dedup -> settling -> dual-mask 2D vision -> 2D predictor -> humanized tap."""

    def __init__(
        self,
        config: BotConfig,
        dry_run: bool = False,
        debug_view: bool = False,
        config_path: Path | None = None,
        record: bool = False,
    ) -> None:
        self.config = config
        self.dry_run = dry_run
        self.debug_view = debug_view
        self.config_path = config_path
        self.record = record

        self.vision = IsometricTowerVision(config.vision)
        self.humanizer = Humanizer(config.thumb_zone, config.humanizer)
        self.predictor = DropPredictor(config.predictor, self.humanizer)
        self.input_ctrl = InputController(dry_run=dry_run)

        self._paused = False
        self._stop_event = threading.Event()
        self._listener: keyboard.Listener | None = None
        self._last_moving_seen_ts: float = time.perf_counter()

        # Landing feedback & optional session recorder state
        self._awaiting_landing_feedback: bool = False
        self._last_tap_info: dict[str, Any] | None = None
        self._last_tap_frame: np.ndarray | None = None
        self._record_dir: Path | None = None
        self._csv_file: Any = None
        self._csv_writer: Any = None

    def _init_recorder(self) -> None:
        if not self.record:
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._record_dir = Path("recordings") / stamp
        self._record_dir.mkdir(parents=True, exist_ok=True)
        csv_path = self._record_dir / "telemetry.csv"
        self._csv_file = csv_path.open("w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(
            [
                "floor", "mode", "dir", "vx", "speed", "exp_v", "samples",
                "score", "fps", "cv_ms", "delay_ms", "lat_ms", "err_px",
                "err_ms", "true_lat_ms", "tower_w",
            ]
        )
        self._csv_file.flush()
        print(f"[REC] Recording telemetry to {self._record_dir}")

    def _close_recorder(self) -> None:
        if self._csv_file is not None:
            try:
                self._csv_file.flush()
                self._csv_file.close()
            finally:
                self._csv_file = None
                self._csv_writer = None

    def _focus_target_window_macos(self) -> None:
        if sys.platform != "darwin" or self.dry_run:
            return
        from .macos import focus_window_at

        tz = self.config.thumb_zone
        cx = int(tz.left + tz.width * 0.5)
        cy = int(tz.top + tz.height * 0.5)
        owner = focus_window_at(cx, cy)
        if owner:
            print(f"[macOS] Focused target window under thumb_zone: '{owner}'")

    def _toggle_pause(self) -> None:
        self._paused = not self._paused
        if not self._paused:
            self.predictor.reset()
            self.vision.reset_all()
            self._awaiting_landing_feedback = False
            self._last_tap_info = None
            self._last_tap_frame = None
            self._last_moving_seen_ts = time.perf_counter()
            self._focus_target_window_macos()
        status = "PAUSED" if self._paused else "RUNNING"
        print(f"[BOT] {status}")

    def _adjust_latency(self, delta_sec: float) -> None:
        self.config.predictor.latency_sec = max(
            0.0, min(0.35, self.config.predictor.latency_sec + delta_sec)
        )
        print(f"[LATENCY] -> {self.config.predictor.latency_sec * 1000:.0f} ms")

    def _save_config(self) -> None:
        if self.config_path is not None:
            self.config.save(self.config_path)
            print(
                f"[CONFIG] Saved latency={self.config.predictor.latency_sec * 1000:.0f} ms "
                f"to {self.config_path}"
            )

    def _start_hotkeys(self) -> None:
        pause_key = self.config.hotkeys.toggle_pause.lower()
        stop_key = self.config.hotkeys.stop.lower()
        lat_down_key = self.config.hotkeys.latency_down.lower()
        lat_up_key = self.config.hotkeys.latency_up.lower()
        save_key = self.config.hotkeys.save_config.lower()

        def _key_name(key: keyboard.Key | keyboard.KeyCode | None) -> str:
            if key is None:
                return ""
            if isinstance(key, keyboard.Key):
                return key.name.lower()
            if isinstance(key, keyboard.KeyCode) and key.char:
                return key.char.lower()
            return ""

        def on_press(key: keyboard.Key | keyboard.KeyCode | None) -> None:
            name = _key_name(key)
            if name == pause_key:
                self._toggle_pause()
            elif name == stop_key:
                print("[BOT] Stopping...")
                self._stop_event.set()
            elif name == lat_down_key:
                self._adjust_latency(-0.005)
            elif name == lat_up_key:
                self._adjust_latency(+0.005)
            elif name == save_key:
                self._save_config()

        self._listener = keyboard.Listener(on_press=on_press)
        self._listener.daemon = True
        self._listener.start()

    def _execute_tap(
        self,
        decision: PredictionDecision,
        scan: VisionScanResult | None,
        frame_ts: float,
        now_ts: float,
        frame_bgr: np.ndarray | None = None,
        fps: float = 0.0,
    ) -> None:
        tap = self.humanizer.sample_tap()
        n_samples = self.predictor.sample_count
        exp_v = self.predictor.expected_speed or 0.0
        self.input_ctrl.tap(tap, pre_delay_sec=decision.delay_sec)
        drop_ts = time.perf_counter()
        next_sz = scan.moving.equiv_size if (scan and scan.moving) else None
        self.predictor.notify_dropped(
            drop_ts,
            next_block_size=next_sz,
            speed_px_s=decision.speed_px_s,
        )
        self._last_moving_seen_ts = drop_ts
        self._awaiting_landing_feedback = True
        tag = "DRY-TAP" if self.dry_run else "TAP"
        spd = decision.speed_px_s or 0.0
        vx = decision.velocity_xy[0] if decision.velocity_xy else 0.0
        dir_ch = "R" if vx >= 0.0 else "L"
        age_ms = (now_ts - frame_ts) * 1000.0
        mode = scan.mode if scan else "DUP"
        score = scan.moving.score if (scan and scan.moving) else 0.0
        lat_ms = self.config.predictor.latency_sec * 1000.0
        self._last_tap_info = {
            "floor": self.predictor.drops_count,
            "mode": mode,
            "dir": dir_ch,
            "vx": vx,
            "speed": spd,
            "exp_v": exp_v,
            "samples": n_samples,
            "score": score,
            "fps": fps,
            "cv_ms": age_ms,
            "delay_ms": decision.delay_sec * 1000.0,
            "lat_ms": lat_ms,
        }
        self._last_tap_frame = frame_bgr.copy() if (self.record and frame_bgr is not None) else None
        print(
            f"[{tag} #{self.predictor.drops_count}] "
            f"mode={mode} dir={dir_ch} n={n_samples} s={score:.2f} "
            f"|v|={spd:.0f}({exp_v:.0f})px/s fps={fps:.0f} "
            f"cv={age_ms:.1f}ms delay={decision.delay_sec*1000:.1f}ms "
            f"lat={lat_ms:.1f}ms hold={tap.hold_sec*1000:.0f}ms"
        )

    def _handle_landing_feedback(
        self,
        new_tower_x: float,
        new_tower_w: int = 0,
        land_frame_bgr: np.ndarray | None = None,
    ) -> None:
        self._awaiting_landing_feedback = False
        fb = self.predictor.report_landing_feedback(new_tower_x)
        info = self._last_tap_info
        tap_frame = self._last_tap_frame
        self._last_tap_info = None
        self._last_tap_frame = None
        if fb is None:
            return

        floor_num = info["floor"] if info else self.predictor.drops_count
        direction = "LATE" if fb.err_px >= 0.0 else "EARLY"
        snap_tag = "SNAP" if abs(fb.err_px) <= 1.2 else "CUT"
        true_lat_ms = fb.old_latency_ms + fb.err_ms
        print(
            f"[LAND #{floor_num}] {snap_tag} err={fb.err_px:+.1f}px "
            f"({direction} {fb.err_ms:+.1f}ms, true_lat≈{true_lat_ms:.0f}ms) "
            f"w={new_tower_w}px streak={self.predictor.err_streak:+d} -> lat={fb.new_latency_ms:.1f}ms"
        )

        if self._csv_writer is not None and info is not None:
            self._csv_writer.writerow(
                [
                    floor_num,
                    info["mode"],
                    info["dir"],
                    f"{info['vx']:.1f}",
                    f"{info['speed']:.1f}",
                    f"{info['exp_v']:.1f}",
                    info["samples"],
                    f"{info['score']:.2f}",
                    f"{info['fps']:.1f}",
                    f"{info['cv_ms']:.1f}",
                    f"{info['delay_ms']:.2f}",
                    f"{info['lat_ms']:.1f}",
                    f"{fb.err_px:.2f}",
                    f"{fb.err_ms:.2f}",
                    f"{true_lat_ms:.1f}",
                    new_tower_w,
                ]
            )
            self._csv_file.flush()

            if self._record_dir is not None and abs(fb.err_px) > 5.0:
                if tap_frame is not None:
                    cv2.imwrite(str(self._record_dir / f"floor_{floor_num:03d}_tap.png"), tap_frame)
                if land_frame_bgr is not None:
                    cv2.imwrite(str(self._record_dir / f"floor_{floor_num:03d}_land.png"), land_frame_bgr)

    def run(self) -> None:
        if sys.platform == "darwin":
            from .macos import check_macos_permissions, print_macos_permission_warnings

            perms = check_macos_permissions()
            print_macos_permission_warnings(perms)
            self._focus_target_window_macos()

        self._start_hotkeys()
        self._init_recorder()
        min_frame_dt = 1.0 / max(1, self.config.target_fps)
        last_debug_draw = 0.0
        debug_interval = 0.08 if sys.platform == "darwin" else 0.04
        debug_window_shown = False
        last_scan: VisionScanResult | None = None
        last_vel_xy: tuple[float, float] | None = None
        last_t_hit: float | None = None
        last_state: str = "SEARCHING"
        self._last_moving_seen_ts = time.perf_counter()

        print(
            f"[BOT] Started universal 2D mode (dry_run={self.dry_run}, debug={self.debug_view}, "
            f"latency={self.config.predictor.latency_sec * 1000:.0f} ms, "
            f"layer_dy={self.config.vision.layer_offset_y_px:.1f} px)"
        )
        print(
            f"[BOT] Hotkeys: {self.config.hotkeys.toggle_pause.upper()}=pause/resume, "
            f"{self.config.hotkeys.stop.upper()}=stop, "
            f"{self.config.hotkeys.latency_down.upper()}=-5ms, "
            f"{self.config.hotkeys.latency_up.upper()}=+5ms, "
            f"{self.config.hotkeys.save_config.upper()}=save config"
        )

        try:
            with ScreenCapture(self.config.roi) as cap:
                while not self._stop_event.is_set():
                    loop_start = time.perf_counter()
                    frame = cap.grab()
                    now_ts = time.perf_counter()

                    if self._paused:
                        last_state = "PAUSED"
                        last_vel_xy = None
                        last_t_hit = None
                    else:
                        is_dup = self.vision.is_duplicate_frame(frame.image_bgr)
                        if is_dup:
                            # Duplicate 60Hz scrcpy frame: skip CV, check exact subframe click timing!
                            decision = self.predictor.evaluate_now(now_ts)
                            last_state = decision.state
                            last_vel_xy = decision.velocity_xy or last_vel_xy
                            last_t_hit = decision.t_hit_sec
                            if decision.should_tap:
                                self._execute_tap(
                                    decision, last_scan, frame.timestamp, now_ts, frame.image_bgr, fps=cap.fps
                                )
                        elif self.predictor.state in ("COOLDOWN", "SETTLING"):
                            settled = self.vision.is_camera_settled(frame.image_bgr)
                            decision = self.predictor.update(
                                timestamp=frame.timestamp,
                                moving=None,
                                target=None,
                                now_ts=time.perf_counter(),
                                camera_settled=settled,
                            )
                            last_state = decision.state
                            last_vel_xy = None
                            last_t_hit = None
                            last_scan = VisionScanResult(
                                moving=None,
                                tower=self.vision._tower,
                                target=self.vision._target,
                                mode=decision.state,
                            )
                            self._last_moving_seen_ts = now_ts
                            if decision.cooldown_finished:
                                self.vision.reset_level()
                        else:
                            pred_center = self.predictor.predict_next_center(frame.timestamp)
                            scan = self.vision.scan(
                                frame.image_bgr,
                                return_mask=False,
                                predicted_center=pred_center,
                                timestamp=frame.timestamp,
                            )
                            last_scan = scan
                            now_ts = time.perf_counter()

                            if scan.mode == "STUCK":
                                print("[WATCHDOG] Moving tracker stuck -> resetting level!")
                                self.vision.reset_level()
                                self.predictor.reset()
                                self._awaiting_landing_feedback = False
                                self._last_tap_info = None
                                self._last_tap_frame = None
                                last_state = "WATCHDOG_RESET"
                                last_vel_xy = None
                                last_t_hit = None
                            else:
                                if (
                                    self._awaiting_landing_feedback
                                    and scan.mode == "SEPARATED"
                                    and scan.tower is not None
                                ):
                                    self._handle_landing_feedback(
                                        scan.tower.center_x,
                                        new_tower_w=scan.tower.width,
                                        land_frame_bgr=frame.image_bgr,
                                    )

                                if scan.moving is not None:
                                    self._last_moving_seen_ts = now_ts

                                decision = self.predictor.update(
                                    timestamp=frame.timestamp,
                                    moving=scan.moving,
                                    target=scan.target,
                                    now_ts=now_ts,
                                )
                                last_state = decision.state
                                last_vel_xy = decision.velocity_xy
                                last_t_hit = decision.t_hit_sec

                                if decision.skipped_pass:
                                    print(
                                        f"[HUMAN] Intentionally skipped 1 pass "
                                        f"(total skips={self.predictor.skips_count})"
                                    )

                                if decision.should_tap:
                                    self._execute_tap(
                                        decision, scan, frame.timestamp, now_ts, frame.image_bgr, fps=cap.fps
                                    )

                        # Idle Auto-Pause (Game Over / menu / ad protection)
                        idle_limit = self.config.predictor.idle_autopause_sec
                        if (
                            not self._paused
                            and idle_limit > 0
                            and self.predictor.state not in ("COOLDOWN", "SETTLING")
                            and (now_ts - self._last_moving_seen_ts) >= idle_limit
                        ):
                            self._paused = True
                            print(
                                f"[BOT] Auto-paused: no moving block for {idle_limit:.1f}s "
                                f"(Game Over / menu?). Press {self.config.hotkeys.toggle_pause.upper()} to resume."
                            )

                    if self.debug_view and (now_ts - last_debug_draw) >= debug_interval:
                        last_debug_draw = now_ts
                        if last_scan is None:
                            last_scan = VisionScanResult(None, None, None, "SEARCHING")
                        overlay = self.vision.draw_debug_overlay(
                            frame.image_bgr,
                            scan=last_scan,
                            velocity_xy=last_vel_xy,
                            t_hit_sec=last_t_hit,
                            fps=cap.fps,
                            state=last_state,
                            latency_ms=self.config.predictor.latency_sec * 1000.0,
                        )
                        cv2.imshow("TowerBot Debug (Q=stop, P=pause, -/+=lat, S=save)", overlay)
                        key = cv2.waitKey(1) & 0xFF
                        if not debug_window_shown:
                            debug_window_shown = True
                            self._focus_target_window_macos()
                        if key in (ord("q"), ord("Q"), 27):
                            self._stop_event.set()
                            break
                        elif key in (ord("p"), ord("P")):
                            self._toggle_pause()
                        elif key in (ord("-"), ord("_")):
                            self._adjust_latency(-0.005)
                        elif key in (ord("="), ord("+")):
                            self._adjust_latency(+0.005)
                        elif key in (ord("s"), ord("S")):
                            self._save_config()

                    elapsed = time.perf_counter() - loop_start
                    if elapsed < min_frame_dt:
                        time.sleep(min_frame_dt - elapsed)
        finally:
            self._close_recorder()
            if self._listener is not None:
                self._listener.stop()
            if self.debug_view:
                cv2.destroyAllWindows()
            print(
                f"[BOT] Stopped. Drops={self.predictor.drops_count}, "
                f"Skips={self.predictor.skips_count}, "
                f"FinalLatency={self.config.predictor.latency_sec * 1000:.0f}ms"
            )
