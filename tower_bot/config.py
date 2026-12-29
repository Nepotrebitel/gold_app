from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ROIConfig:
    left: int = 100
    top: int = 100
    width: int = 420
    height: int = 760


@dataclass
class HSVRange:
    """OpenCV HSV bounds: H in [0, 179], S in [0, 255], V in [0, 255]."""
    lower: list[int] = field(default_factory=lambda: [5, 65, 90])
    upper: list[int] = field(default_factory=lambda: [50, 255, 255])


@dataclass
class VisionConfig:
    """Universal isometric 2.5D tracker (dedup + settling + HSV&Motion + Y-bounded template + watchdog)."""
    hsv_ranges: list[HSVRange] = field(default_factory=lambda: [HSVRange()])
    layer_offset_y_px: float = 72.0
    min_block_area_px: int = 80
    morph_open_px: int = 5
    morph_close_px: int = 5
    template_downscale: float = 0.5
    small_block_fullres_px: int = 45
    local_search_pad_px: int = 55
    min_match_score: float = 0.55
    motion_diff_thresh: int = 16
    duplicate_frame_thresh: float = 0.6
    settle_motion_ratio: float = 0.012
    stuck_timeout_sec: float = 0.25
    auto_adapt_color: bool = True
    tower_peak_suppress_radius_px: int = 12
    max_tracking_jump_px: float = 14.0


@dataclass
class PredictorConfig:
    latency_sec: float = 0.095
    min_speed_px_s: float = 25.0
    max_perp_error_px: float = 28.0
    velocity_window: int = 20
    max_subframe_wait_sec: float = 0.022
    post_drop_cooldown_sec: float = 0.32
    min_drop_wait_sec: float = 0.25
    max_settle_wait_sec: float = 0.90
    idle_autopause_sec: float = 4.0
    slow_align_tolerance_px: float = 4.0
    auto_tune_latency: bool = True
    auto_tune_gain: float = 0.25
    auto_tune_max_step_ms: float = 2.5
    ballistic_max_blind_sec: float = 0.14


@dataclass
class ThumbZoneConfig:
    """Screen-space rectangle where humanized taps land."""
    left: int = 220
    top: int = 620
    width: int = 180
    height: int = 140


@dataclass
class HumanizerConfig:
    enabled: bool = True
    coord_sigma_ratio: float = 0.18
    drift_step_px: float = 1.6
    drift_max_px: float = 18.0
    hold_mean_sec: float = 0.075
    hold_std_sec: float = 0.014
    hold_min_sec: float = 0.042
    hold_max_sec: float = 0.125
    micro_drag_prob: float = 0.35
    micro_drag_max_px: int = 2
    timing_jitter_std_ms: float = 3.0
    timing_jitter_cap_ms: float = 7.0
    max_jitter_error_px: float = 1.4
    scale_jitter_on_thin_blocks: bool = True
    thin_block_px: float = 55.0
    skip_pass_prob: float = 0.05
    skip_pass_min_interval: int = 8


@dataclass
class HotkeyConfig:
    toggle_pause: str = "f8"
    stop: str = "f9"
    latency_down: str = "f6"
    latency_up: str = "f7"
    save_config: str = "f5"


@dataclass
class BotConfig:
    roi: ROIConfig = field(default_factory=ROIConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    predictor: PredictorConfig = field(default_factory=PredictorConfig)
    thumb_zone: ThumbZoneConfig = field(default_factory=ThumbZoneConfig)
    humanizer: HumanizerConfig = field(default_factory=HumanizerConfig)
    hotkeys: HotkeyConfig = field(default_factory=HotkeyConfig)
    target_fps: int = 120

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BotConfig":
        roi = ROIConfig(**{
            k: v for k, v in data.get("roi", {}).items()
            if k in ROIConfig.__dataclass_fields__
        })

        vision_raw = dict(data.get("vision", {}))
        hsv_raw = vision_raw.pop("hsv_ranges", None)
        if hsv_raw is not None:
            hsv_ranges = [HSVRange(**r) for r in hsv_raw]
        else:
            hsv_ranges = [HSVRange()]
        vision_filtered = {
            k: v for k, v in vision_raw.items()
            if k in VisionConfig.__dataclass_fields__
        }
        vision = VisionConfig(hsv_ranges=hsv_ranges, **vision_filtered)

        pred_filtered = {
            k: v for k, v in data.get("predictor", {}).items()
            if k in PredictorConfig.__dataclass_fields__
        }
        predictor = PredictorConfig(**pred_filtered)

        tz_filtered = {
            k: v for k, v in data.get("thumb_zone", {}).items()
            if k in ThumbZoneConfig.__dataclass_fields__
        }
        thumb_zone = ThumbZoneConfig(**tz_filtered)

        hum_filtered = {
            k: v for k, v in data.get("humanizer", {}).items()
            if k in HumanizerConfig.__dataclass_fields__
        }
        humanizer = HumanizerConfig(**hum_filtered)

        hk_filtered = {
            k: v for k, v in data.get("hotkeys", {}).items()
            if k in HotkeyConfig.__dataclass_fields__
        }
        hotkeys = HotkeyConfig(**hk_filtered)

        target_fps = int(data.get("target_fps", 120))
        return cls(
            roi=roi,
            vision=vision,
            predictor=predictor,
            thumb_zone=thumb_zone,
            humanizer=humanizer,
            hotkeys=hotkeys,
            target_fps=target_fps,
        )

    @classmethod
    def load(cls, path: str | Path) -> "BotConfig":
        p = Path(path)
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
