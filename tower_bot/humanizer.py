from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .config import HumanizerConfig, ThumbZoneConfig


@dataclass(slots=True)
class TapAction:
    x: int
    y: int
    hold_sec: float
    drag_dx: int
    drag_dy: int


@dataclass(slots=True)
class PassProfile:
    """Humanization parameters sampled once per block pass."""
    timing_jitter_sec: float
    skip_first_pass: bool


class Humanizer:
    """Generates human-like tap coordinates, hold durations, micro-drags, jitter, and pass skips."""

    def __init__(
        self,
        thumb_zone: ThumbZoneConfig,
        cfg: HumanizerConfig,
        seed: int | None = None,
    ) -> None:
        self.thumb_zone = thumb_zone
        self.cfg = cfg
        self._rng = random.Random(seed)
        self._drift_x = 0.0
        self._drift_y = 0.0
        self._blocks_since_skip = cfg.skip_pass_min_interval

    def _clamp(self, value: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, value))

    def sample_pass_profile(
        self,
        block_width_px: float | None = None,
        speed_px_s: float | None = None,
    ) -> PassProfile:
        """Sample timing jitter and optional pass-skip once per incoming block."""
        if not self.cfg.enabled:
            return PassProfile(timing_jitter_sec=0.0, skip_first_pass=False)

        cap_ms = self.cfg.timing_jitter_cap_ms
        std_ms = self.cfg.timing_jitter_std_ms
        if (
            self.cfg.scale_jitter_on_thin_blocks
            and block_width_px is not None
            and block_width_px < self.cfg.thin_block_px
        ):
            scale = max(0.30, block_width_px / max(1.0, self.cfg.thin_block_px))
            cap_ms *= scale
            std_ms *= scale

        # Speed-aware jitter bound so high-speed floors stay inside perfect-drop tolerance
        if speed_px_s is not None and speed_px_s > 50.0 and self.cfg.max_jitter_error_px > 0:
            speed_cap_ms = max(1.5, (self.cfg.max_jitter_error_px / speed_px_s) * 1000.0)
            if speed_cap_ms < cap_ms:
                ratio = speed_cap_ms / max(0.1, cap_ms)
                cap_ms = speed_cap_ms
                std_ms = max(0.8, std_ms * ratio)

        jitter_ms = self._clamp(self._rng.gauss(0.0, std_ms), -cap_ms, cap_ms)

        skip = False
        if self._blocks_since_skip >= self.cfg.skip_pass_min_interval:
            if self._rng.random() < self.cfg.skip_pass_prob:
                skip = True
                self._blocks_since_skip = 0
            else:
                self._blocks_since_skip += 1
        else:
            self._blocks_since_skip += 1

        return PassProfile(
            timing_jitter_sec=jitter_ms / 1000.0,
            skip_first_pass=skip,
        )

    def sample_tap(self) -> TapAction:
        """Sample a humanized tap inside the thumb zone with slow drift and micro-drag."""
        tz = self.thumb_zone
        cx = tz.left + tz.width * 0.5
        cy = tz.top + tz.height * 0.5

        if not self.cfg.enabled:
            return TapAction(
                x=int(round(cx)),
                y=int(round(cy)),
                hold_sec=self.cfg.hold_mean_sec,
                drag_dx=0,
                drag_dy=0,
            )

        # Ornstein-Uhlenbeck style slow thumb drift (mean-reverting random walk)
        self._drift_x = self._clamp(
            0.92 * self._drift_x + self._rng.gauss(0.0, self.cfg.drift_step_px),
            -self.cfg.drift_max_px,
            self.cfg.drift_max_px,
        )
        self._drift_y = self._clamp(
            0.92 * self._drift_y + self._rng.gauss(0.0, self.cfg.drift_step_px),
            -self.cfg.drift_max_px,
            self.cfg.drift_max_px,
        )

        sigma_x = max(1.0, tz.width * self.cfg.coord_sigma_ratio)
        sigma_y = max(1.0, tz.height * self.cfg.coord_sigma_ratio)

        raw_x = cx + self._drift_x + self._rng.gauss(0.0, sigma_x)
        raw_y = cy + self._drift_y + self._rng.gauss(0.0, sigma_y)

        margin_x = min(4, max(0, tz.width // 10))
        margin_y = min(4, max(0, tz.height // 10))
        x = int(round(self._clamp(raw_x, tz.left + margin_x, tz.left + tz.width - 1 - margin_x)))
        y = int(round(self._clamp(raw_y, tz.top + margin_y, tz.top + tz.height - 1 - margin_y)))

        hold = self._clamp(
            self._rng.gauss(self.cfg.hold_mean_sec, self.cfg.hold_std_sec),
            self.cfg.hold_min_sec,
            self.cfg.hold_max_sec,
        )

        drag_dx = 0
        drag_dy = 0
        if self.cfg.micro_drag_max_px > 0 and self._rng.random() < self.cfg.micro_drag_prob:
            m = self.cfg.micro_drag_max_px
            while drag_dx == 0 and drag_dy == 0:
                drag_dx = self._rng.randint(-m, m)
                drag_dy = self._rng.randint(-m, m)

        return TapAction(x=x, y=y, hold_sec=hold, drag_dx=drag_dx, drag_dy=drag_dy)
