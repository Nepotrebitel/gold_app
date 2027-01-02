from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

from .config import PredictorConfig
from .humanizer import Humanizer, PassProfile
from .vision import Block2D


@dataclass(slots=True)
class PredictionDecision:
    should_tap: bool
    delay_sec: float = 0.0
    velocity_xy: tuple[float, float] | None = None
    speed_px_s: float | None = None
    t_hit_sec: float | None = None
    state: str = "TRACKING"
    skipped_pass: bool = False
    cooldown_finished: bool = False


@dataclass(slots=True)
class LandingFeedback:
    err_px: float
    err_ms: float
    old_latency_ms: float
    new_latency_ms: float
    adjusted: bool


class DropPredictor:
    """Full-pass robust X-predictor with ballistic fallback, SETTLING, dedup & latency auto-tune."""

    def __init__(self, cfg: PredictorConfig, humanizer: Humanizer) -> None:
        self.cfg = cfg
        self.humanizer = humanizer
        self._samples: deque[tuple[float, float, float]] = deque(
            maxlen=max(2, cfg.velocity_window)
        )
        self._last_dir: tuple[float, float] | None = None
        self._last_vel: tuple[float, float] | None = None
        self._last_fit: tuple[float, float, float] | None = None  # (t_last, x_fit, y_fit)
        self._last_target: tuple[float, float] | None = None
        self._pending_drop_tower_x: float | None = None
        self._pending_drop_vx: float | None = None
        self._state: str = "TRACKING"
        self._min_wait_until: float = 0.0
        self._cooldown_until: float = 0.0
        self._max_settle_until: float = 0.0
        self._profile: PassProfile = self.humanizer.sample_pass_profile()
        self._approaching_for_skip: bool = False
        self._expected_speed: float | None = None
        self._err_sign_streak: int = 0
        self._last_err_sign: int = 0
        self.drops_count: int = 0
        self.skips_count: int = 0

    @property
    def state(self) -> str:
        return self._state

    @property
    def sample_count(self) -> int:
        return len(self._samples)

    @property
    def expected_speed(self) -> float | None:
        return self._expected_speed

    @property
    def err_streak(self) -> int:
        return self._err_sign_streak * self._last_err_sign

    def predict_next_center(self, now_ts: float) -> tuple[float, float] | None:
        """Extrapolate current moving block center for faster local template search."""
        if self._last_vel is None:
            return None
        ref = self._last_fit if self._last_fit is not None else (self._samples[-1] if self._samples else None)
        if ref is None:
            return None
        t_last, x_last, y_last = ref
        dt = now_ts - t_last
        max_dt = max(0.08, self.cfg.ballistic_max_blind_sec)
        if dt <= 0.0 or dt > max_dt:
            return None
        return (
            x_last + self._last_vel[0] * dt,
            y_last + self._last_vel[1] * dt,
        )

    def reset(self) -> None:
        self._samples.clear()
        self._last_dir = None
        self._last_vel = None
        self._last_fit = None
        self._last_target = None
        self._pending_drop_tower_x = None
        self._pending_drop_vx = None
        self._state = "TRACKING"
        self._min_wait_until = 0.0
        self._cooldown_until = 0.0
        self._max_settle_until = 0.0
        self._approaching_for_skip = False
        self._expected_speed = None
        self._err_sign_streak = 0
        self._last_err_sign = 0
        self._profile = self.humanizer.sample_pass_profile()

    def notify_dropped(
        self,
        timestamp: float,
        next_block_size: float | None = None,
        speed_px_s: float | None = None,
        tower_x: float | None = None,
        vx: float | None = None,
    ) -> None:
        """Enter post-drop COOLDOWN -> SETTLING and record drop kinematics for landing feedback."""
        self.drops_count += 1
        self._pending_drop_tower_x = (
            tower_x
            if tower_x is not None
            else (self._last_target[0] if self._last_target is not None else None)
        )
        self._pending_drop_vx = (
            vx
            if vx is not None
            else (self._last_vel[0] if self._last_vel is not None else None)
        )
        if speed_px_s is not None and speed_px_s >= self.cfg.min_speed_px_s:
            if self._expected_speed is None:
                self._expected_speed = float(speed_px_s)
            else:
                self._expected_speed = 0.75 * self._expected_speed + 0.25 * float(speed_px_s)
        self._state = "COOLDOWN"
        self._min_wait_until = timestamp + self.cfg.min_drop_wait_sec
        self._cooldown_until = timestamp + self.cfg.post_drop_cooldown_sec
        self._max_settle_until = timestamp + self.cfg.max_settle_wait_sec
        self._samples.clear()
        self._last_dir = None
        self._last_vel = None
        self._last_fit = None
        self._last_target = None
        self._approaching_for_skip = False
        self._profile = self.humanizer.sample_pass_profile(
            block_width_px=next_block_size,
            speed_px_s=speed_px_s,
        )

    def report_landing_feedback(self, new_tower_x: float) -> LandingFeedback | None:
        """Compute landing error from new tower center shift and optionally auto-tune latency."""
        prev_x = self._pending_drop_tower_x
        vx = self._pending_drop_vx
        self._pending_drop_tower_x = None
        self._pending_drop_vx = None
        if prev_x is None or vx is None or abs(vx) < 10.0:
            return None

        # A trimmed block shifts its center by half the overhang in the direction of motion
        sign_vx = 1.0 if vx > 0.0 else -1.0
        err_px = 2.0 * (new_tower_x - prev_x) * sign_vx
        err_ms = (err_px / abs(vx)) * 1000.0
        old_lat_ms = self.cfg.latency_sec * 1000.0
        new_lat_ms = old_lat_ms
        adjusted = False

        if self.cfg.auto_tune_latency and 0.8 < abs(err_px) < 20.0:
            err_sign = 1 if err_ms > 0.0 else -1
            # Only count real cuts (>= 3.2px, outside Perfect-Snap window) toward fast streak jumps
            if abs(err_px) >= 3.2 and err_sign == self._last_err_sign:
                self._err_sign_streak += 1
            elif abs(err_px) >= 3.2:
                self._err_sign_streak = 1
                self._last_err_sign = err_sign
            else:
                self._err_sign_streak = 0
                self._last_err_sign = 0

            # Accelerate latency convergence on 2+ consecutive cuts OR large initial mismatch (floors 1-3)
            if self._err_sign_streak >= 2 or (self.drops_count <= 3 and abs(err_px) >= 4.0):
                gain = max(self.cfg.auto_tune_gain, 0.35)
                max_step = max(self.cfg.auto_tune_max_step_ms, 5.0)
            else:
                gain = self.cfg.auto_tune_gain
                max_step = max(0.1, self.cfg.auto_tune_max_step_ms)

            step_ms = max(-max_step, min(max_step, gain * err_ms))
            new_lat_ms = max(40.0, min(180.0, old_lat_ms + step_ms))
            self.cfg.latency_sec = new_lat_ms / 1000.0
            adjusted = abs(new_lat_ms - old_lat_ms) > 1e-6
        elif abs(err_px) <= 0.8:
            self._err_sign_streak = 0
            self._last_err_sign = 0

        return LandingFeedback(
            err_px=err_px,
            err_ms=err_ms,
            old_latency_ms=old_lat_ms,
            new_latency_ms=new_lat_ms,
            adjusted=adjusted,
        )

    @staticmethod
    def _ols_2d(
        ts: list[float],
        xs: list[float],
        ys: list[float],
    ) -> tuple[float, float, float, float] | None:
        n = len(ts)
        if n < 2:
            return None
        t_mean = sum(ts) / n
        x_mean = sum(xs) / n
        y_mean = sum(ys) / n
        den = sum((ti - t_mean) ** 2 for ti in ts)
        if den <= 1e-12:
            return None
        vx = sum((ti - t_mean) * (xi - x_mean) for ti, xi in zip(ts, xs)) / den
        vy = sum((ti - t_mean) * (yi - y_mean) for ti, yi in zip(ts, ys)) / den
        x0 = x_mean - vx * t_mean
        y0 = y_mean - vy * t_mean
        return vx, vy, x0, y0

    def _estimate_velocity_2d(self) -> tuple[float, float, float, float] | None:
        """Trimmed OLS over full pass (up to velocity_window samples) -> (vx, vy, x_fit, y_fit)."""
        n = len(self._samples)
        if n < 2:
            return None
        t0 = self._samples[0][0]
        dt_total = self._samples[-1][0] - t0
        if dt_total < 0.003:
            return None

        ts = [s[0] - t0 for s in self._samples]
        xs = [s[1] for s in self._samples]
        ys = [s[2] for s in self._samples]

        fit = self._ols_2d(ts, xs, ys)
        if fit is None:
            return None
        vx, vy, x0, y0 = fit

        # Robust trimming: drop worst 20% residuals when we have >= 6 samples
        if n >= 6:
            residuals = [
                (math.hypot(xs[i] - (x0 + vx * ts[i]), ys[i] - (y0 + vy * ts[i])), i)
                for i in range(n)
            ]
            residuals.sort(key=lambda item: item[0])
            trim_k = max(1, int(n * 0.20))
            keep_n = max(4, n - trim_k)
            keep_idx = sorted(item[1] for item in residuals[:keep_n])
            ts_clean = [ts[i] for i in keep_idx]
            xs_clean = [xs[i] for i in keep_idx]
            ys_clean = [ys[i] for i in keep_idx]
            clean_fit = self._ols_2d(ts_clean, xs_clean, ys_clean)
            if clean_fit is not None:
                vx, vy, x0, y0 = clean_fit

        t_end = ts[-1]
        x_fit = x0 + vx * t_end
        y_fit = y0 + vy * t_end
        return vx, vy, x_fit, y_fit

    def _evaluate_trigger(
        self,
        x: float,
        y: float,
        pos_ts: float,
        eval_ts: float,
        vel: tuple[float, float],
        target: tuple[float, float],
    ) -> PredictionDecision:
        vx, vy = vel
        v_sq = vx * vx + vy * vy
        speed = math.sqrt(v_sq)
        processing_age = max(0.0, eval_ts - pos_ts)

        rx = target[0] - x
        ry = target[1] - y
        dist_to_target = math.hypot(rx, ry)

        if speed < self.cfg.min_speed_px_s:
            if dist_to_target <= self.cfg.slow_align_tolerance_px and not self._profile.skip_first_pass:
                return PredictionDecision(
                    should_tap=True,
                    delay_sec=0.0,
                    velocity_xy=vel,
                    speed_px_s=speed,
                    t_hit_sec=0.0,
                    state="DROP_SLOW",
                )
            return PredictionDecision(
                should_tap=False,
                velocity_xy=vel,
                speed_px_s=speed,
                state="TRACKING",
            )

        if abs(vx) < self.cfg.min_speed_px_s * 0.6 or (abs(vy) / max(1.0, abs(vx))) > 1.5:
            return PredictionDecision(
                should_tap=False,
                velocity_xy=vel,
                speed_px_s=speed,
                state="OFF_AXIS",
            )

        # Reject bogus turnaround/edge velocity estimates (speed never drops sharply between floors)
        if self._expected_speed is not None and self._expected_speed >= self.cfg.min_speed_px_s:
            min_ratio = 0.88 if self.drops_count >= 3 else 0.72
            max_ratio = 1.22 if self.drops_count >= 3 else 1.45
            if speed < min_ratio * self._expected_speed or speed > max_ratio * self._expected_speed:
                return PredictionDecision(
                    should_tap=False,
                    velocity_xy=vel,
                    speed_px_s=speed,
                    state="BAD_SPEED",
                )

        # Exact isometric X-trigger: vertical layer_offset_y_px never affects horizontal alignment!
        t_hit_capture = rx / vx
        t_hit_now = t_hit_capture - processing_age

        # Soft Y-corridor guard (tolerates layer_offset_y_px calibration error without false OFF_AXIS)
        y_err_at_hit = abs((y + vy * t_hit_capture) - target[1])
        if y_err_at_hit > max(70.0, self.cfg.max_perp_error_px * 2.5):
            return PredictionDecision(
                should_tap=False,
                velocity_xy=vel,
                speed_px_s=speed,
                t_hit_sec=t_hit_now,
                state="OFF_AXIS",
            )

        if self._profile.skip_first_pass:
            if t_hit_now > 0:
                self._approaching_for_skip = True
            elif self._approaching_for_skip and t_hit_now <= 0:
                self._profile.skip_first_pass = False
                self._approaching_for_skip = False
                self.skips_count += 1
                return PredictionDecision(
                    should_tap=False,
                    velocity_xy=vel,
                    speed_px_s=speed,
                    t_hit_sec=t_hit_now,
                    state="SKIPPED_PASS",
                    skipped_pass=True,
                )
            return PredictionDecision(
                should_tap=False,
                velocity_xy=vel,
                speed_px_s=speed,
                t_hit_sec=t_hit_now,
                state="SKIPPING",
            )

        effective_lead = max(0.0, self.cfg.latency_sec + self._profile.timing_jitter_sec)
        wait_sec = t_hit_now - effective_lead
        max_late_sec = max(0.012, self.cfg.max_subframe_wait_sec * 0.7)

        if wait_sec < -max_late_sec:
            return PredictionDecision(
                should_tap=False,
                velocity_xy=vel,
                speed_px_s=speed,
                t_hit_sec=t_hit_now,
                state="TOO_LATE",
            )

        if wait_sec <= 0.0:
            return PredictionDecision(
                should_tap=True,
                delay_sec=0.0,
                velocity_xy=vel,
                speed_px_s=speed,
                t_hit_sec=t_hit_now,
                state="FIRE_NOW",
            )

        if wait_sec <= self.cfg.max_subframe_wait_sec:
            return PredictionDecision(
                should_tap=True,
                delay_sec=wait_sec,
                velocity_xy=vel,
                speed_px_s=speed,
                t_hit_sec=t_hit_now,
                state="FIRE_SUBFRAME",
            )

        return PredictionDecision(
            should_tap=False,
            velocity_xy=vel,
            speed_px_s=speed,
            t_hit_sec=t_hit_now,
            state="ARMED",
        )

    def evaluate_now(self, now_ts: float) -> PredictionDecision:
        """Called on duplicate frames or brief TEMPLATE blind gaps: checks exact trigger ballistically."""
        if self._state in ("COOLDOWN", "SETTLING"):
            if self._state == "COOLDOWN" and now_ts >= self._min_wait_until:
                self._state = "SETTLING"
            return PredictionDecision(should_tap=False, state=self._state)

        min_samples = min(3, self._samples.maxlen or 2)
        if len(self._samples) < min_samples or self._last_vel is None or self._last_target is None:
            return PredictionDecision(should_tap=False, state="TRACKING")

        ref = self._last_fit if self._last_fit is not None else self._samples[-1]
        t_last, x_last, y_last = ref
        max_age = (
            max(0.08, self.cfg.ballistic_max_blind_sec)
            if len(self._samples) >= 5
            else 0.08
        )
        if (now_ts - t_last) > max_age:
            return PredictionDecision(should_tap=False, state="TRACKING")

        return self._evaluate_trigger(
            x=x_last,
            y=y_last,
            pos_ts=t_last,
            eval_ts=now_ts,
            vel=self._last_vel,
            target=self._last_target,
        )

    def update(
        self,
        timestamp: float,
        moving: Block2D | None,
        target: tuple[float, float] | None,
        now_ts: float | None = None,
        camera_settled: bool | None = None,
    ) -> PredictionDecision:
        eval_ts = timestamp if now_ts is None else max(timestamp, now_ts)

        if self._state == "COOLDOWN":
            if camera_settled is None:
                # Legacy time-only cooldown (used when caller doesn't supply camera_settled)
                if eval_ts < self._cooldown_until:
                    return PredictionDecision(should_tap=False, state="COOLDOWN")
                self._state = "TRACKING"
                self._samples.clear()
                self._last_dir = None
                self._last_vel = None
                return PredictionDecision(
                    should_tap=False,
                    state="TRACKING",
                    cooldown_finished=True,
                )
            if eval_ts < self._min_wait_until:
                return PredictionDecision(should_tap=False, state="COOLDOWN")
            self._state = "SETTLING"

        if self._state == "SETTLING":
            if camera_settled or eval_ts >= self._max_settle_until:
                self._state = "TRACKING"
                self._samples.clear()
                self._last_dir = None
                self._last_vel = None
                return PredictionDecision(
                    should_tap=False,
                    state="TRACKING",
                    cooldown_finished=True,
                )
            return PredictionDecision(should_tap=False, state="SETTLING")

        if moving is None or target is None:
            # Ballistic fallback: if TEMPLATE dropped an outlier near the tower, finish the crossing!
            if (
                self._last_vel is not None
                and self._last_target is not None
                and self._last_fit is not None
                and len(self._samples) >= 5
                and (eval_ts - self._last_fit[0]) <= self.cfg.ballistic_max_blind_sec
            ):
                return self._evaluate_trigger(
                    x=self._last_fit[1],
                    y=self._last_fit[2],
                    pos_ts=self._last_fit[0],
                    eval_ts=eval_ts,
                    vel=self._last_vel,
                    target=self._last_target,
                )

            max_clear_age = max(0.10, self.cfg.ballistic_max_blind_sec)
            if self._samples and (timestamp - self._samples[-1][0]) > max_clear_age:
                self._samples.clear()
                self._last_dir = None
                self._last_vel = None
                self._last_fit = None
            return PredictionDecision(should_tap=False, state="SEARCHING")

        self._last_target = target
        x, y = moving.center_x, moving.center_y
        pos_ts = timestamp
        is_duplicate_frame = False

        if self._samples:
            t_prev, x_prev, y_prev = self._samples[-1]
            dt = timestamp - t_prev
            if dt <= 0:
                return PredictionDecision(should_tap=False, state="TRACKING")

            dx_step = x - x_prev
            dy_step = y - y_prev
            step_dist = math.hypot(dx_step, dy_step)
            jump_limit = max(95.0, moving.equiv_size * 1.1)

            if step_dist < 0.35 and dt < 0.025:
                is_duplicate_frame = True
                x, y = x_prev, y_prev
                pos_ts = t_prev
            elif dt > 0.12 or step_dist > jump_limit:
                self._samples.clear()
                self._last_dir = None
                self._last_vel = None
                self._last_fit = None
            elif step_dist >= 2.0:
                ux = dx_step / step_dist
                uy = dy_step / step_dist
                if self._last_dir is not None:
                    dot = ux * self._last_dir[0] + uy * self._last_dir[1]
                    if dot < 0.0:
                        self._samples.clear()
                        self._samples.append((t_prev, x_prev, y_prev))
                        self._last_vel = None
                        self._last_fit = None
                        self._approaching_for_skip = False
                self._last_dir = (ux, uy)

        if not is_duplicate_frame:
            self._samples.append((timestamp, x, y))

        min_samples = min(3, self._samples.maxlen or 2)
        if len(self._samples) < min_samples:
            return PredictionDecision(should_tap=False, state="TRACKING")

        est = self._estimate_velocity_2d()
        if est is None:
            return PredictionDecision(should_tap=False, state="TRACKING")
        vx, vy, x_fit, y_fit = est
        vel = (vx, vy)
        self._last_vel = vel
        self._last_fit = (pos_ts, x_fit, y_fit)

        # Use robust regression position when >= 6 samples protect against single-frame jitter
        eval_x = x_fit if len(self._samples) >= 6 else x
        eval_y = y_fit if len(self._samples) >= 6 else y

        return self._evaluate_trigger(
            x=eval_x,
            y=eval_y,
            pos_ts=pos_ts,
            eval_ts=eval_ts,
            vel=vel,
            target=target,
        )
