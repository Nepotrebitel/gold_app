from __future__ import annotations

import math
import random
import statistics
from pathlib import Path

import cv2
import numpy as np

from tower_bot.config import (
    BotConfig,
    HSVRange,
    HumanizerConfig,
    PredictorConfig,
    ThumbZoneConfig,
    VisionConfig,
)
from tower_bot.humanizer import Humanizer
from tower_bot.predictor import DropPredictor
from tower_bot.vision import Block2D, IsometricTowerVision


def _draw_isometric_cake(
    frame: np.ndarray,
    cx: float,
    cy: float,
    half_w: float,
    half_h: float,
    thickness: int = 24,
) -> None:
    """Draw a realistic 2.5D isometric cake layer (glaze diamond top + biscuit side walls)."""
    icx, icy = int(round(cx)), int(round(cy))
    hw, hh = max(8, int(round(half_w))), max(5, int(round(half_h)))

    # Top diamond (glaze: warm cream/yellow BGR -> HSV ~ H=32, S=100, V=245)
    top_pts = np.array(
        [
            [icx, icy - hh],
            [icx + hw, icy],
            [icx, icy + hh],
            [icx - hw, icy],
        ],
        dtype=np.int32,
    )
    # Left biscuit side (warm caramel BGR -> HSV ~ H=15, S=190, V=200)
    left_pts = np.array(
        [
            [icx - hw, icy],
            [icx, icy + hh],
            [icx, icy + hh + thickness],
            [icx - hw, icy + thickness],
        ],
        dtype=np.int32,
    )
    # Right biscuit side (slightly shaded caramel)
    right_pts = np.array(
        [
            [icx, icy + hh],
            [icx + hw, icy],
            [icx + hw, icy + thickness],
            [icx, icy + hh + thickness],
        ],
        dtype=np.int32,
    )

    cv2.fillPoly(frame, [left_pts], (55, 130, 210))
    cv2.fillPoly(frame, [right_pts], (42, 105, 185))
    cv2.fillPoly(frame, [top_pts], (145, 232, 248))
    cv2.polylines(frame, [top_pts], True, (110, 195, 225), 1, cv2.LINE_AA)


def _render_isometric_frame(
    width: int,
    height: int,
    tower_xy: tuple[float, float],
    moving_xy: tuple[float, float],
    half_w: float,
    half_h: float,
    rng: random.Random,
    snowflakes: int = 150,
) -> np.ndarray:
    """Render a synthetic 2.5D isometric 'Башня' frame with winter background and falling snow."""
    # Blue-purple winter background (HSV H ~ 120)
    frame = np.full((height, width, 3), (185, 135, 115), dtype=np.uint8)

    for _ in range(snowflakes):
        sx = rng.randint(0, width - 1)
        sy = rng.randint(0, height - 1)
        r = rng.choice([1, 1, 2])
        cv2.circle(frame, (sx, sy), r, (245, 240, 235), -1)

    # Tower base first, then moving cake layer on top (creates realistic overlap!)
    _draw_isometric_cake(frame, tower_xy[0], tower_xy[1], half_w, half_h)
    _draw_isometric_cake(frame, moving_xy[0], moving_xy[1], half_w, half_h)

    # Foreground snowflakes over the moving cake
    for _ in range(8):
        sx = rng.randint(0, width - 1)
        sy = rng.randint(0, height - 1)
        cv2.circle(frame, (sx, sy), 2, (250, 245, 240), -1)

    return frame


def test_isometric_vision_separated_and_overlap_with_snow() -> None:
    rng = random.Random(42)
    layer_dy = 34.0
    vcfg = VisionConfig(
        hsv_ranges=[HSVRange(lower=[5, 65, 90], upper=[50, 255, 255])],
        layer_offset_y_px=layer_dy,
        min_block_area_px=200,
    )
    vision = IsometricTowerVision(vcfg)
    tower_xy = (210.0, 320.0)
    target_expected = (210.0, 320.0 - layer_dy)

    # Frame 1 & 2: separated with real diagonal motion to lock level
    f1 = _render_isometric_frame(420, 560, tower_xy, (87.0, 224.0), 58, 32, rng)
    f2 = _render_isometric_frame(420, 560, tower_xy, (95.0, 228.0), 58, 32, rng)
    r0 = vision.scan(f1, return_mask=True)
    assert r0.mode == "SEARCHING"
    r1 = vision.scan(f2, return_mask=True)
    assert r1.mode == "SEPARATED"
    assert r1.moving is not None and r1.tower is not None and r1.target is not None
    assert math.hypot(r1.moving.center_x - 95.0, r1.moving.center_y - 237.0) < 16.0

    # Frame 3: heavy visual overlap right near target point (contours merge into 1 blob!)
    f_overlap = _render_isometric_frame(
        420, 560, tower_xy, (target_expected[0] - 8.0, target_expected[1] - 4.0), 58, 32, rng
    )
    r_ov = vision.scan(f_overlap, return_mask=True)
    assert r_ov.mode == "TEMPLATE"
    assert r_ov.moving is not None
    assert r_ov.moving.score >= 0.70
    assert r_ov.target is not None
    # Tracked moving center should be right near the true overlapped position
    assert abs(r_ov.moving.center_x - (target_expected[0] - 8.0)) <= 6.0


def test_2d_predictor_diagonal_bounce_and_latency_lead() -> None:
    for axis_name, (ux, uy) in [("NW-SE", (0.866, 0.5)), ("NE-SW", (-0.866, 0.5))]:
        hum = Humanizer(ThumbZoneConfig(0, 0, 100, 100), HumanizerConfig(enabled=False))
        pcfg = PredictorConfig(
            latency_sec=0.070,
            velocity_window=5,
            max_subframe_wait_sec=0.012,
            post_drop_cooldown_sec=0.30,
        )
        pred = DropPredictor(pcfg, hum)
        target = (200.0, 260.0)

        # Start slightly past wall, move away toward wall, bounce 180 deg, then approach target
        speed = 320.0
        s = -110.0  # signed distance along diagonal axis
        ds = -speed  # moving away from target first toward s = -160
        dt = 1.0 / 100.0
        t = 0.0
        landed = None

        for _ in range(200):
            t += dt
            s += ds * dt
            if s <= -160.0:
                s = -160.0
                ds = +speed
            mx = target[0] + ux * s
            my = target[1] + uy * s
            moving = Block2D(center_x=mx, center_y=my, bbox=(int(mx - 40), int(my - 25), 80, 50), area=3000)
            dec = pred.update(t, moving, target)
            if dec.should_tap:
                s_land = s + ds * (dec.delay_sec + pcfg.latency_sec)
                landed = (target[0] + ux * s_land, target[1] + uy * s_land)
                break

        assert landed is not None, f"Failed to fire on {axis_name}"
        err = math.hypot(landed[0] - target[0], landed[1] - target[1])
        assert err <= 3.0, f"High landing error {err:.2f}px on {axis_name}"


def test_humanizer_distributions_and_bounds() -> None:
    tz = ThumbZoneConfig(left=200, top=500, width=160, height=120)
    cfg = HumanizerConfig(
        enabled=True,
        hold_mean_sec=0.075,
        hold_std_sec=0.014,
        micro_drag_prob=0.35,
        micro_drag_max_px=2,
        timing_jitter_std_ms=4.5,
        timing_jitter_cap_ms=10.0,
        skip_pass_prob=0.10,
        skip_pass_min_interval=5,
    )
    hum = Humanizer(tz, cfg, seed=123)

    taps = [hum.sample_tap() for _ in range(400)]
    xs = [t.x for t in taps]
    ys = [t.y for t in taps]
    holds = [t.hold_sec for t in taps]
    drags = [t for t in taps if t.drag_dx != 0 or t.drag_dy != 0]

    assert all(tz.left <= x < tz.left + tz.width for x in xs)
    assert all(tz.top <= y < tz.top + tz.height for y in ys)
    assert 0.068 <= statistics.mean(holds) <= 0.082
    assert 0.25 <= len(drags) / len(taps) <= 0.45
    assert all(abs(t.drag_dx) <= 2 and abs(t.drag_dy) <= 2 for t in drags)

    profiles = [hum.sample_pass_profile(block_width_px=120.0) for _ in range(300)]
    jitters_ms = [p.timing_jitter_sec * 1000.0 for p in profiles]
    skips = [i for i, p in enumerate(profiles) if p.skip_first_pass]

    assert all(-10.01 <= j <= 10.01 for j in jitters_ms)
    assert len(skips) >= 5
    for a, b in zip(skips, skips[1:]):
        assert (b - a) >= cfg.skip_pass_min_interval


def test_end_to_end_isometric_25_levels() -> None:
    """25-level isometric simulation with alternating diagonals, overlap, snow, 70ms latency & humanization."""
    rng = random.Random(11)
    layer_dy = 34.0
    vcfg = VisionConfig(
        hsv_ranges=[HSVRange(lower=[5, 65, 90], upper=[50, 255, 255])],
        layer_offset_y_px=layer_dy,
        min_block_area_px=160,
        template_downscale=0.5,
        local_search_pad_px=60,
    )
    pcfg = PredictorConfig(
        latency_sec=0.070,
        velocity_window=5,
        max_subframe_wait_sec=0.012,
        post_drop_cooldown_sec=0.25,
    )
    hcfg = HumanizerConfig(
        enabled=True,
        timing_jitter_std_ms=4.0,
        timing_jitter_cap_ms=8.0,
        skip_pass_prob=0.08,
        skip_pass_min_interval=5,
    )

    vision = IsometricTowerVision(vcfg)
    hum = Humanizer(ThumbZoneConfig(200, 500, 150, 120), hcfg, seed=11)
    pred = DropPredictor(pcfg, hum)

    tower_xy = (220.0, 340.0)
    half_w = 62.0
    half_h = 34.0
    latency = 0.070
    dt = 1.0 / 90.0
    t = 0.0

    # Alternating diagonal axes: NW->SE and NE->SW
    axes = [(0.866, 0.5), (-0.866, 0.5)]

    for level in range(25):
        ux, uy = axes[level % 2]
        speed = 180.0 + level * 12.0  # ramps from 180 to 468 px/s
        s = -170.0
        ds = +speed
        target_xy = (tower_xy[0], tower_xy[1] - layer_dy)
        dropped = False

        for _ in range(450):
            t += dt
            s += ds * dt
            if s < -175.0:
                s = -175.0
                ds = +speed
            elif s > 175.0:
                s = 175.0
                ds = -speed

            mx = target_xy[0] + ux * s
            my = target_xy[1] + uy * s

            frame = _render_isometric_frame(
                width=440,
                height=560,
                tower_xy=tower_xy,
                moving_xy=(mx, my),
                half_w=half_w,
                half_h=half_h,
                rng=rng,
                snowflakes=100,
            )
            scan = vision.scan(frame)
            dec = pred.update(t, scan.moving, scan.target)
            if dec.cooldown_finished:
                vision.reset_level()

            if dec.should_tap:
                s_land = s + ds * (dec.delay_sec + latency)
                err = abs(s_land)
                # Trim proportional to diagonal misalignment
                block_span = 2.0 * math.hypot(half_w * 0.7, half_h * 0.7)
                assert err < block_span * 0.5, f"Missed tower at level {level} (err={err:.1f}px)"
                trim_ratio = max(0.0, 1.0 - err / block_span)
                half_w = max(14.0, half_w * (0.5 + 0.5 * trim_ratio))
                half_h = max(9.0, half_h * (0.5 + 0.5 * trim_ratio))
                t += dec.delay_sec + latency
                pred.notify_dropped(t, next_block_size=half_w * 2.0)
                vision.reset_level()
                dropped = True
                break

        assert dropped, f"Bot failed to drop at level {level}"

    assert pred.drops_count == 25
    assert half_w >= 22.0


def test_real_screenshots_hybrid_tracking() -> None:
    """Verify IsometricTowerVision on real game screenshots in фото/ if present."""
    photo_dir = Path("фото")
    files = [photo_dir / f"положение_{i}.jpg" for i in (1, 2, 3)]
    if not all(p.exists() for p in files):
        return

    imgs = []
    for p in files:
        data = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        assert img is not None
        # Crop central gameplay ROI (exclude top HUD and bottom UI)
        h, w = img.shape[:2]
        imgs.append(img[int(h * 0.18) : int(h * 0.80), int(w * 0.05) : int(w * 0.95)])

    vision = IsometricTowerVision(VisionConfig())

    # Feed separated frame first to lock tower + capture moving template, then test all frames
    scans_initial = [vision.scan(im, allow_single_frame_init=True) for im in imgs]
    separated_idx = next((i for i, s in enumerate(scans_initial) if s.mode == "SEPARATED"), None)
    assert separated_idx is not None, "Expected at least one screenshot with separated blocks"

    vision.reset_level()
    sep_res = vision.scan(imgs[separated_idx], allow_single_frame_init=True)
    assert sep_res.mode == "SEPARATED"
    assert sep_res.moving is not None and sep_res.tower is not None

    for i, im in enumerate(imgs):
        if i == separated_idx:
            continue
        res = vision.scan(im)
        assert res.moving is not None, f"Failed to track moving block on положение_{i+1}.jpg"
        assert res.mode in ("SEPARATED", "TEMPLATE")
        if res.mode == "TEMPLATE":
            assert res.moving.score >= 0.65


def test_no_frame_swap_when_moving_is_tiny_and_below_tower() -> None:
    """Verify tower & moving boxes never swap even when moving cake is small and below tower."""
    rng = random.Random(99)
    vcfg = VisionConfig(
        hsv_ranges=[HSVRange(lower=[5, 65, 90], upper=[50, 255, 255])],
        layer_offset_y_px=34.0,
        min_block_area_px=120,
    )
    vision = IsometricTowerVision(vcfg)
    tower_xy = (210.0, 280.0)

    # Moving cake is much SMALLER (24x14) than tower (60x34) AND sits LOWER (y=360 > 280)
    # Plus a third stationary lower-floor block sits at (210, 420)
    def make_frame(mx: float, my: float) -> np.ndarray:
        frame = np.full((520, 420, 3), (185, 135, 115), dtype=np.uint8)
        _draw_isometric_cake(frame, 210.0, 420.0, 58, 30)  # lower floor
        _draw_isometric_cake(frame, tower_xy[0], tower_xy[1], 56, 30)  # tower top
        _draw_isometric_cake(frame, mx, my, 22, 12, thickness=12)  # tiny moving cake
        return frame

    # Two consecutive frames: moving cake travels diagonally from (320, 360) -> (310, 354)
    vision.scan(make_frame(320.0, 360.0))
    r2 = vision.scan(make_frame(310.0, 354.0))
    assert r2.mode == "SEPARATED"
    assert r2.moving is not None and r2.tower is not None
    # Moving MUST be the tiny moving cake near (310, 354), NOT the tower or lower floor!
    assert math.hypot(r2.moving.center_x - 310.0, r2.moving.center_y - 360.0) < 20.0
    # Tower MUST be the topmost stationary layer near (210, 280), NOT the lower floor at y=420!
    assert math.hypot(r2.tower.center_x - 210.0, r2.tower.center_y - 290.0) < 25.0


def test_processing_age_compensation() -> None:
    """Verify a 20ms CV processing delay is subtracted so click timing does not lag."""
    hum = Humanizer(ThumbZoneConfig(0, 0, 100, 100), HumanizerConfig(enabled=False))
    pcfg = PredictorConfig(latency_sec=0.080, velocity_window=4, max_subframe_wait_sec=0.020)
    pred = DropPredictor(pcfg, hum)
    target = (200.0, 200.0)

    # Moving at +400 px/s horizontally toward x=200
    cv_delay = 0.020
    dt = 0.010
    t = 0.0
    x = 120.0
    fired_land_x = None
    for _ in range(40):
        t += dt
        x += 400.0 * dt
        blk = Block2D(center_x=x, center_y=200.0, bbox=(int(x - 20), 180, 40, 40), area=1600)
        dec = pred.update(timestamp=t, moving=blk, target=target, now_ts=t + cv_delay)
        if dec.should_tap:
            # Real tap happens at t + cv_delay + dec.delay_sec; lands after latency_sec
            land_t = t + cv_delay + dec.delay_sec + pcfg.latency_sec
            fired_land_x = 120.0 + 400.0 * land_t
            break

    assert fired_land_x is not None
    assert abs(fired_land_x - 200.0) <= 1.5


def test_end_to_end_isometric_500_levels() -> None:
    """500-floor endurance test with high speed, perfect-drop zone, alternating diagonals & humanization."""
    pcfg = PredictorConfig(
        latency_sec=0.095,
        velocity_window=5,
        max_subframe_wait_sec=0.022,
        post_drop_cooldown_sec=0.25,
    )
    hcfg = HumanizerConfig(
        enabled=True,
        timing_jitter_std_ms=3.0,
        timing_jitter_cap_ms=7.0,
        max_jitter_error_px=2.2,
        skip_pass_prob=0.05,
        skip_pass_min_interval=8,
    )
    hum = Humanizer(ThumbZoneConfig(200, 500, 150, 120), hcfg, seed=2026)
    pred = DropPredictor(pcfg, hum)

    target_xy = (220.0, 300.0)
    block_span = 120.0
    perfect_tol_px = 3.5  # typical Stacker/Башня perfect-drop tolerance
    latency = 0.095
    dt = 1.0 / 90.0
    t = 0.0
    axes = [(0.866, 0.5), (-0.866, 0.5)]
    perfect_drops = 0

    for level in range(500):
        ux, uy = axes[level % 2]
        speed = min(620.0, 200.0 + level * 2.5)
        s = -175.0
        ds = +speed
        dropped = False

        for _ in range(500):
            t += dt
            s += ds * dt
            if s < -180.0:
                s = -180.0
                ds = +speed
            elif s > 180.0:
                s = 180.0
                ds = -speed

            mx = target_xy[0] + ux * s
            my = target_xy[1] + uy * s
            moving = Block2D(
                center_x=mx,
                center_y=my,
                bbox=(int(mx - block_span / 2), int(my - 20), int(block_span), 40),
                area=int(block_span * 40),
            )
            dec = pred.update(timestamp=t, moving=moving, target=target_xy, now_ts=t + 0.003)
            if dec.should_tap:
                s_land = s + ds * (0.003 + dec.delay_sec + latency)
                err = abs(s_land)
                assert err < block_span, f"Missed tower at floor {level} (err={err:.1f}px)"
                if err <= perfect_tol_px:
                    perfect_drops += 1
                else:
                    block_span -= err
                assert block_span > 10.0, f"Block vanished at floor {level}"
                t += 0.003 + dec.delay_sec + latency
                pred.notify_dropped(t, next_block_size=block_span, speed_px_s=speed)
                dropped = True
                break

        assert dropped, f"Bot failed to drop at floor {level}"

    assert pred.drops_count == 500
    assert perfect_drops >= 470
    assert block_span >= 80.0


def test_overlap_with_lower_floor_stripes_enters_template_mode() -> None:
    """
    Reproduce Screenshots 2, 3, 4:
    3-story tower with separate lower-floor glaze stripes + narrower trimmed top layer.
    Verifies:
    1) Orange box locks strictly onto the top trimmed layer (ignoring wider lower floors).
    2) When moving block overlaps tower (len(comps) >= 2 due to lower stripes!),
       vision switches immediately to TEMPLATE mode, tower/target do NOT shift by 1 px,
       and green box tracks the moving block through overlap instead of jumping to lower stripes.
    """
    # Glaze-only HSV matching the user's real config.json
    vcfg = VisionConfig(
        hsv_ranges=[HSVRange(lower=[13, 36, 173], upper=[53, 166, 255])],
        layer_offset_y_px=45.0,
        min_block_area_px=150,
    )
    vision = IsometricTowerVision(vcfg)

    def render_3story(mx: float, my: float) -> np.ndarray:
        frame = np.full((520, 420, 3), (185, 135, 115), dtype=np.uint8)
        # Floor 0 (wide, shifted right) + Floor 1 (wide) + Floor 2 (narrow trimmed top layer)
        _draw_isometric_cake(frame, 225.0, 390.0, 62, 32, thickness=26)
        _draw_isometric_cake(frame, 220.0, 352.0, 60, 30, thickness=26)
        _draw_isometric_cake(frame, 195.0, 314.0, 42, 22, thickness=24)  # top trimmed layer
        # Moving layer has the exact same trimmed size (42x22)
        _draw_isometric_cake(frame, mx, my, 42, 22, thickness=24)
        return frame

    # 2 separated frames to confirm motion and freeze top layer of tower
    vision.scan(render_3story(70.0, 210.0))
    r_sep = vision.scan(render_3story(82.0, 217.0))
    assert r_sep.mode == "SEPARATED"
    assert r_sep.tower is not None and r_sep.moving is not None and r_sep.target is not None
    locked_tower = r_sep.tower
    locked_target = r_sep.target
    # Orange box must lock on the top trimmed layer near x=195 (NOT the wider lower floors at x=225)
    assert abs(locked_tower.center_x - 195.0) <= 8.0
    assert abs(locked_tower.width - r_sep.moving.width) <= 8

    # Overlap frame: moving cake overlaps right over the tower top, while lower glaze stripes remain separate!
    r_ov = vision.scan(render_3story(190.0, 275.0))
    assert r_ov.mode == "TEMPLATE"
    assert r_ov.tower == locked_tower
    assert r_ov.target == locked_target
    assert r_ov.moving is not None
    # Green box must track the overlapping moving cake near (190, 275), NOT jump to lower stripe at y~390!
    assert abs(r_ov.moving.center_x - 190.0) <= 8.0
    assert abs(r_ov.moving.center_y - 275.0) <= 10.0


def test_predictor_ignores_duplicate_scrcpy_frames() -> None:
    """Verify 60Hz scrcpy frames captured at 120Hz produce stable |v| within +-3%."""
    hum = Humanizer(ThumbZoneConfig(0, 0, 100, 100), HumanizerConfig(enabled=False))
    pcfg = PredictorConfig(latency_sec=0.090, velocity_window=5, max_subframe_wait_sec=0.020)
    pred = DropPredictor(pcfg, hum)
    target = (300.0, 300.0)

    true_speed = 240.0
    ux, uy = 0.8660254, 0.5
    speeds_observed: list[float] = []

    # 120 Hz capture loop, but video position only updates every 2nd capture (60 Hz scrcpy)
    t = 0.0
    dt = 1.0 / 120.0
    video_x, video_y = 60.0, 160.0
    for frame_idx in range(30):
        t += dt
        if frame_idx % 2 == 0:
            video_x += true_speed * ux * (2 * dt)
            video_y += true_speed * uy * (2 * dt)
        blk = Block2D(center_x=video_x, center_y=video_y, bbox=(int(video_x - 20), int(video_y - 12), 40, 24), area=900)
        dec = pred.update(timestamp=t, moving=blk, target=target, now_ts=t + 0.002)
        if dec.speed_px_s is not None:
            speeds_observed.append(dec.speed_px_s)

    assert len(speeds_observed) >= 10
    for s in speeds_observed:
        assert abs(s - true_speed) / true_speed <= 0.03, f"Unstable speed {s:.1f} vs {true_speed}"


def test_camera_scroll_settling_blocks_false_lock() -> None:
    """7-story tower scrolling down after drop: bot waits for camera to stop before locking."""
    vcfg = VisionConfig(
        hsv_ranges=[HSVRange(lower=[13, 36, 173], upper=[53, 166, 255])],
        layer_offset_y_px=45.0,
    )
    pcfg = PredictorConfig(min_drop_wait_sec=0.20, max_settle_wait_sec=0.90)
    vision = IsometricTowerVision(vcfg)
    pred = DropPredictor(pcfg, Humanizer(ThumbZoneConfig(0, 0, 100, 100), HumanizerConfig(enabled=False)))

    def render_tower_scroll(scroll_y: float) -> np.ndarray:
        frame = np.full((640, 400, 3), (185, 135, 115), dtype=np.uint8)
        for floor in range(7):
            _draw_isometric_cake(frame, 200.0, 560.0 - floor * 42.0 + scroll_y, 55, 26, thickness=24)
        return frame

    pred.notify_dropped(0.0)
    # Camera is scrolling down by 8 px per frame from t=0.22 to t=0.34
    t = 0.22
    for step in range(6):
        settled = vision.is_camera_settled(render_tower_scroll(step * 8.0))
        dec = pred.update(t, None, None, now_ts=t, camera_settled=settled)
        assert not dec.cooldown_finished
        assert dec.state == "SETTLING"
        t += 0.02

    # Camera stops at scroll_y = 48.0 -> after 2 static frames, SETTLING finishes!
    finished = False
    for _ in range(3):
        settled = vision.is_camera_settled(render_tower_scroll(48.0))
        dec = pred.update(t, None, None, now_ts=t, camera_settled=settled)
        t += 0.02
        if dec.cooldown_finished:
            finished = True
            break
    assert finished


def test_tall_7story_tower_with_falling_cutoff_slice() -> None:
    """7-story tower + vertical falling cut-off slice + diagonal moving cake -> locks top floor & moving cake."""
    vcfg = VisionConfig(
        hsv_ranges=[HSVRange(lower=[13, 36, 173], upper=[53, 166, 255])],
        layer_offset_y_px=45.0,
        min_block_area_px=80,
    )
    vision = IsometricTowerVision(vcfg)

    def render_scene(mx: float, my: float, slice_y: float) -> np.ndarray:
        frame = np.full((680, 400, 3), (185, 135, 115), dtype=np.uint8)
        # 7 stacked floors in tall ROI (top floor at y=308)
        for floor in range(7):
            _draw_isometric_cake(frame, 200.0, 560.0 - floor * 42.0, 50, 24, thickness=24)
        # Vertically falling cut-off slice on the right (pure vertical drop: dx=0, dy=+18)
        _draw_isometric_cake(frame, 305.0, slice_y, 16, 10, thickness=12)
        # Diagonally moving cake layer above top floor
        _draw_isometric_cake(frame, mx, my, 50, 24, thickness=24)
        return frame

    # Frame 1 & 2: moving cake glides diagonally (80,210)->(92,217), cut-off slice falls straight down (305,320)->(305,342)
    vision.scan(render_scene(80.0, 210.0, 320.0), timestamp=0.0)
    r2 = vision.scan(render_scene(92.0, 217.0, 342.0), timestamp=0.02)
    assert r2.mode == "SEPARATED"
    assert r2.moving is not None and r2.tower is not None
    # Moving must be the diagonal cake near (92, 217), NOT the falling slice at x=305!
    assert abs(r2.moving.center_x - 92.0) <= 10.0
    assert abs(r2.moving.center_y - 217.0) <= 12.0
    # Tower must be the 7th (top) floor near (200, 308), NOT lower floors at y=560!
    assert abs(r2.tower.center_y - 308.0) <= 16.0

    # Overlap frame: moving cake overlaps 7th floor while 6 lower floors sit below -> TEMPLATE stays high!
    r_ov = vision.scan(render_scene(196.0, 268.0, 365.0), timestamp=0.04)
    assert r_ov.mode == "TEMPLATE"
    assert r_ov.moving is not None
    assert abs(r_ov.moving.center_x - 196.0) <= 10.0
    assert r_ov.moving.center_y < 320.0  # never jumps down to lower floors (y=400..600)


def test_watchdog_recovers_from_stuck_template() -> None:
    """If TEMPLATE sticks on a static position (|v|=0) for >= stuck_timeout_sec, return mode='STUCK'."""
    vcfg = VisionConfig(
        hsv_ranges=[HSVRange(lower=[13, 36, 173], upper=[53, 166, 255])],
        layer_offset_y_px=40.0,
        stuck_timeout_sec=0.25,
    )
    vision = IsometricTowerVision(vcfg)
    rng = random.Random(5)
    tower_xy = (200.0, 340.0)

    # Lock level with 2 separated frames
    vision.scan(_render_isometric_frame(400, 520, tower_xy, (80.0, 220.0), 50, 26, rng), timestamp=0.0)
    r2 = vision.scan(_render_isometric_frame(400, 520, tower_xy, (92.0, 227.0), 50, 26, rng), timestamp=0.02)
    assert r2.mode == "SEPARATED"

    # Freeze overlapping frame at same spot for 0.30s -> Watchdog must emit STUCK!
    frozen_overlap = _render_isometric_frame(400, 520, tower_xy, (195.0, 305.0), 50, 26, rng)
    r_a = vision.scan(frozen_overlap, timestamp=0.05)
    assert r_a.mode == "TEMPLATE"
    r_b = vision.scan(frozen_overlap, timestamp=0.35)
    assert r_b.mode == "STUCK"


def test_duplicate_frame_deduplication_and_subframe_fire() -> None:
    """60Hz video polled at 120Hz: is_duplicate_frame skips dupes and evaluate_now fires accurately."""
    vcfg = VisionConfig(duplicate_frame_thresh=0.6)
    vision = IsometricTowerVision(vcfg)
    pcfg = PredictorConfig(latency_sec=0.080, velocity_window=4, max_subframe_wait_sec=0.015)
    pred = DropPredictor(pcfg, Humanizer(ThumbZoneConfig(0, 0, 100, 100), HumanizerConfig(enabled=False)))

    # Verify duplicate frame detection on identical vs shifted frames
    rng = random.Random(1)
    f_a = _render_isometric_frame(320, 320, (160.0, 220.0), (80.0, 140.0), 40, 20, rng, snowflakes=0)
    f_b = _render_isometric_frame(320, 320, (160.0, 220.0), (96.0, 149.0), 40, 20, rng, snowflakes=0)
    assert not vision.is_duplicate_frame(f_a)
    assert vision.is_duplicate_frame(f_a.copy())
    assert not vision.is_duplicate_frame(f_b)

    # Verify evaluate_now fires accurately on a duplicate tick
    target = (200.0, 200.0)
    speed = 300.0
    t = 0.0
    x = 110.0
    landed_x = None
    for idx in range(60):
        t += 1.0 / 120.0
        if idx % 2 == 0:
            x += speed * (2.0 / 120.0)
            blk = Block2D(center_x=x, center_y=200.0, bbox=(int(x - 20), 180, 40, 40), area=1600)
            dec = pred.update(timestamp=t, moving=blk, target=target, now_ts=t)
        else:
            dec = pred.evaluate_now(now_ts=t)
        if dec.should_tap:
            true_t_land = t + dec.delay_sec + pcfg.latency_sec
            # True phone position at true_t_land (continuous motion starting at x=110 at t=0)
            # First frame was idx=0 at t=1/120 where x=115 -> x(t) = 112.5 + 300*t
            landed_x = 112.5 + speed * true_t_land
            break

    assert landed_x is not None
    assert abs(landed_x - 200.0) <= 3.0


def test_auto_adapt_color_on_theme_change() -> None:
    """When cake color changes from yellow to pink (outside initial HSV), auto_adapt_color locks on."""
    # Initial HSV only sees yellow (H=13..53)
    vcfg = VisionConfig(
        hsv_ranges=[HSVRange(lower=[13, 36, 173], upper=[53, 166, 255])],
        layer_offset_y_px=40.0,
        min_block_area_px=80,
        auto_adapt_color=True,
    )
    vision = IsometricTowerVision(vcfg)

    def render_pink(mx: float, my: float) -> np.ndarray:
        frame = np.full((420, 400, 3), (185, 135, 115), dtype=np.uint8)
        # Pink glaze cake (BGR=(180, 95, 245) -> HSV H~162, S~155, V~245)
        for cx, cy in [(200, 290), (int(mx), int(my))]:
            pts = np.array([[cx, cy - 22], [cx + 46, cy], [cx, cy + 22], [cx - 46, cy]], dtype=np.int32)
            cv2.fillPoly(frame, [pts], (180, 95, 245))
        return frame

    # Feed moving pink frames for > 0.35s so auto_adapt_color triggers and locks on
    res = None
    for i in range(12):
        t = i * 0.05
        res = vision.scan(render_pink(70.0 + i * 10.0, 160.0 + i * 5.0), timestamp=t)
        if res.mode == "SEPARATED" and res.moving is not None:
            break

    assert res is not None
    assert res.mode == "SEPARATED"
    assert res.moving is not None


def test_config_roundtrip(tmp_path) -> None:
    cfg = BotConfig()
    cfg.predictor.latency_sec = 0.068
    cfg.vision.layer_offset_y_px = 68.5
    p = tmp_path / "cfg.json"
    cfg.save(p)
    loaded = BotConfig.load(p)
    assert loaded.predictor.latency_sec == 0.068
    assert loaded.vision.layer_offset_y_px == 68.5
    assert loaded.vision.hsv_ranges[0].lower == [5, 65, 90]

    # Backward compatibility with legacy "strips" key
    legacy = loaded.to_dict()
    legacy["strips"] = {"moving_y": 200, "tower_y": 400, "strip_height": 16}
    parsed = BotConfig.from_dict(legacy)
    assert parsed.vision.layer_offset_y_px == 68.5


def test_x_trigger_immune_to_wrong_layer_offset_y() -> None:
    """Even with +30px vertical target error, X-trigger lands within <= 1.5px on both diagonals."""
    for axis_name, (ux, uy) in [("NW-SE", (0.8660254, 0.5)), ("NE-SW", (-0.8660254, 0.5))]:
        hum = Humanizer(ThumbZoneConfig(0, 0, 100, 100), HumanizerConfig(enabled=False))
        pcfg = PredictorConfig(latency_sec=0.095, velocity_window=20, max_subframe_wait_sec=0.020)
        pred = DropPredictor(pcfg, hum)

        true_target = (200.0, 260.0)
        # Wrong layer_offset_y_px shifts perceived target 30.5 px upward!
        wrong_target = (200.0, 260.0 - 30.5)

        speed = 260.0
        s = -160.0
        dt = 1.0 / 60.0
        t = 0.0
        landed_x = None

        for _ in range(120):
            t += dt
            s += speed * dt
            mx = true_target[0] + ux * s
            my = true_target[1] + uy * s
            blk = Block2D(center_x=mx, center_y=my, bbox=(int(mx - 35), int(my - 20), 70, 40), area=2000)
            dec = pred.update(t, blk, wrong_target, now_ts=t)
            if dec.should_tap:
                s_land = s + speed * (dec.delay_sec + pcfg.latency_sec)
                landed_x = true_target[0] + ux * s_land
                break

        assert landed_x is not None, f"Failed to fire on {axis_name}"
        err_x = abs(landed_x - true_target[0])
        assert err_x <= 1.5, f"X error {err_x:.2f}px > 1.5px on {axis_name}"


def test_template_suppresses_stationary_tower_peak() -> None:
    """When moving cake overlaps tower with snow noise on moving cake, TEMPLATE never jumps to tower."""
    vcfg = VisionConfig(
        hsv_ranges=[HSVRange(lower=[13, 36, 173], upper=[53, 166, 255])],
        layer_offset_y_px=43.5,
        min_block_area_px=120,
        tower_peak_suppress_radius_px=12,
        max_tracking_jump_px=14.0,
    )
    vision = IsometricTowerVision(vcfg)
    tower_xy = (200.0, 320.0)

    def render(mx: float, my: float, add_noise_on_moving: bool = False) -> np.ndarray:
        frame = np.full((520, 400, 3), (185, 135, 115), dtype=np.uint8)
        _draw_isometric_cake(frame, tower_xy[0], tower_xy[1], 52, 26, thickness=24)
        _draw_isometric_cake(frame, mx, my, 52, 26, thickness=24)
        if add_noise_on_moving:
            # Slightly degrade moving cake visual match so stationary tower would otherwise win!
            cv2.circle(frame, (int(mx - 10), int(my)), 5, (250, 245, 240), -1)
            cv2.circle(frame, (int(mx + 12), int(my - 3)), 4, (250, 245, 240), -1)
        return frame

    # Lock level & clean template in SEPARATED mode
    vision.scan(render(75.0, 200.0), timestamp=0.0)
    r_sep = vision.scan(render(87.0, 207.0), timestamp=0.02)
    assert r_sep.mode == "SEPARATED"
    assert vision._template_locked is True

    # Moving cake is now overlapping right above tower at (192, 276.5) with noise on moving cake
    r_ov = vision.scan(
        render(192.0, 276.5, add_noise_on_moving=True),
        predicted_center=(192.0, 276.5),
        timestamp=0.04,
    )
    assert r_ov.mode == "TEMPLATE"
    assert r_ov.moving is not None
    # Must stay locked on moving cake (y ~ 276.5), NOT jump down to stationary tower (y ~ 320)!
    assert abs(r_ov.moving.center_x - 192.0) <= 6.0
    assert abs(r_ov.moving.center_y - 276.5) <= 8.0


def test_robust_velocity_and_ballistic_crossing() -> None:
    """2 outlier spikes do not corrupt |v| (<2% error), and ballistic fallback fires within <= 2px."""
    hum = Humanizer(ThumbZoneConfig(0, 0, 100, 100), HumanizerConfig(enabled=False))
    pcfg = PredictorConfig(
        latency_sec=0.090,
        velocity_window=20,
        max_subframe_wait_sec=0.020,
        ballistic_max_blind_sec=0.14,
    )
    pred = DropPredictor(pcfg, hum)
    target = (260.0, 260.0)
    ux, uy = 0.8660254, 0.5
    true_speed = 300.0
    dt = 1.0 / 60.0
    t = 0.0
    s = -170.0
    observed_speed = None
    landed_x = None

    for step in range(45):
        t += dt
        s += true_speed * dt
        mx = target[0] + ux * s
        my = target[1] + uy * s

        # Inject 2 large measurement outliers at steps 5 and 9
        if step in (5, 9):
            mx_meas, my_meas = mx + 9.0, my - 7.0
        else:
            mx_meas, my_meas = mx, my

        # Simulate TEMPLATE losing track (returning None) during the last ~80ms before trigger!
        t_to_hit = -s / true_speed
        if t_to_hit < 0.16:
            dec = pred.update(t, None, target, now_ts=t)
        else:
            blk = Block2D(
                center_x=mx_meas,
                center_y=my_meas,
                bbox=(int(mx_meas - 30), int(my_meas - 18), 60, 36),
                area=1600,
            )
            dec = pred.update(t, blk, target, now_ts=t)
            if step >= 12 and dec.speed_px_s is not None:
                observed_speed = dec.speed_px_s

        if dec.should_tap:
            s_land = s + true_speed * (dec.delay_sec + pcfg.latency_sec)
            landed_x = target[0] + ux * s_land
            break

    assert observed_speed is not None
    assert abs(observed_speed - true_speed) / true_speed < 0.02, f"Speed {observed_speed:.1f} vs {true_speed}"
    assert landed_x is not None, "Ballistic crossing failed to fire"
    assert abs(landed_x - target[0]) <= 2.0, f"Ballistic error {abs(landed_x - target[0]):.2f}px > 2px"


def test_auto_latency_converges_from_wrong_initial_latency() -> None:
    """Starting at 65ms when true latency is 105ms, auto_tune_latency converges to 105 +- 4ms."""
    hum = Humanizer(ThumbZoneConfig(0, 0, 100, 100), HumanizerConfig(enabled=False))
    pcfg = PredictorConfig(
        latency_sec=0.065,
        velocity_window=20,
        max_subframe_wait_sec=0.020,
        auto_tune_latency=True,
        auto_tune_gain=0.25,
        auto_tune_max_step_ms=2.5,
    )
    pred = DropPredictor(pcfg, hum)

    true_latency = 0.105
    tower_x = 200.0
    dt = 1.0 / 60.0
    t = 0.0

    for floor in range(25):
        ux = 0.8660254 if (floor % 2 == 0) else -0.8660254
        uy = 0.5
        speed = 240.0
        s = -150.0
        target = (tower_x, 260.0)
        dropped = False

        for _ in range(120):
            t += dt
            s += speed * dt
            mx = target[0] + ux * s
            my = target[1] + uy * s
            blk = Block2D(center_x=mx, center_y=my, bbox=(int(mx - 35), int(my - 20), 70, 40), area=2000)
            dec = pred.update(t, blk, target, now_ts=t)
            if dec.should_tap:
                s_land = s + speed * (dec.delay_sec + true_latency)
                # Center of trimmed block shifts by half of horizontal overhang
                overhang_x = ux * s_land
                new_tower_x = tower_x + 0.5 * overhang_x
                t += dec.delay_sec + true_latency
                pred.notify_dropped(t)
                # Fast-forward cooldown
                t += 0.35
                pred.update(t, None, None, now_ts=t)
                fb = pred.report_landing_feedback(new_tower_x)
                assert fb is not None
                tower_x = new_tower_x
                dropped = True
                break

        assert dropped, f"Failed to drop at floor {floor}"

    final_lat_ms = pcfg.latency_sec * 1000.0
    assert abs(final_lat_ms - 105.0) <= 4.0, f"Latency converged to {final_lat_ms:.1f}ms (expected ~105ms)"


def test_wait_for_biscuit_occlusion_to_clear_before_locking_tower() -> None:
    """With glaze-only HSV, vision waits while moving biscuit occludes tower glaze, then locks clean center."""
    vcfg = VisionConfig(
        hsv_ranges=[HSVRange(lower=[13, 36, 173], upper=[53, 166, 255])],
        layer_offset_y_px=43.5,
        min_block_area_px=120,
    )
    vision = IsometricTowerVision(vcfg)
    tower_xy = (200.0, 320.0)

    def render(mx: float, my: float) -> np.ndarray:
        frame = np.full((520, 400, 3), (185, 135, 115), dtype=np.uint8)
        _draw_isometric_cake(frame, tower_xy[0], tower_xy[1], 52, 26, thickness=26)
        _draw_isometric_cake(frame, mx, my, 52, 26, thickness=26)
        return frame

    # Frames 0..2: moving glaze is separated from tower glaze, but moving biscuit still cuts tower glaze area < 93%!
    r0 = vision.scan(render(170.0, 276.0), timestamp=0.00)
    r1 = vision.scan(render(158.0, 269.0), timestamp=0.02)
    r2 = vision.scan(render(146.0, 262.0), timestamp=0.04)
    assert r0.mode == "SEARCHING"
    assert r1.mode == "SEARCHING", "Should wait while biscuit occludes tower glaze"
    assert r2.mode == "SEARCHING", "Should still wait while biscuit cuts tower glaze area"

    # Frames 3..5: moving cake has moved clear to the left, fully exposing the top glaze diamond
    locked_res = None
    for idx, (mx, my) in enumerate([(92.0, 232.0), (80.0, 225.0), (68.0, 218.0)]):
        res = vision.scan(render(mx, my), timestamp=0.06 + idx * 0.02)
        if res.mode == "SEPARATED":
            locked_res = res
            break

    assert locked_res is not None and locked_res.tower is not None
    assert abs(locked_res.tower.center_x - tower_xy[0]) <= 2.0, (
        f"Locked distorted tower center {locked_res.tower.center_x:.1f} vs {tower_xy[0]}"
    )


def test_growing_tower_locks_new_top_floor_not_old_anchor() -> None:
    """When tower grows upward by 43px on floors 1->2->3, vision locks the NEW top floor, not the old floor."""
    vcfg = VisionConfig(
        hsv_ranges=[HSVRange(lower=[13, 36, 173], upper=[53, 166, 255])],
        layer_offset_y_px=43.5,
        min_block_area_px=120,
    )
    vision = IsometricTowerVision(vcfg)

    def render_floors(num_floors: int, mx: float, my: float) -> np.ndarray:
        frame = np.full((640, 400, 3), (185, 135, 115), dtype=np.uint8)
        for f in range(num_floors):
            _draw_isometric_cake(frame, 200.0, 490.0 - f * 43.0, 52, 26, thickness=24)
        _draw_isometric_cake(frame, mx, my, 52, 26, thickness=24)
        return frame

    # Floor 1: tower top at y=490 -> sets _persistent_tower_anchor near y=490
    vision.scan(render_floors(1, 80.0, 380.0), timestamp=0.00)
    r1 = vision.scan(render_floors(1, 90.0, 386.0), timestamp=0.02)
    assert r1.mode == "SEPARATED" and r1.tower is not None
    assert abs(r1.tower.center_y - 490.0) <= 8.0

    # Floor 2: reset_level() keeps anchor at y=490, but new tower top is at y=447!
    vision.reset_level()
    vision.scan(render_floors(2, 80.0, 337.0), timestamp=0.50)
    r2 = vision.scan(render_floors(2, 90.0, 343.0), timestamp=0.52)
    assert r2.mode == "SEPARATED" and r2.tower is not None
    assert abs(r2.tower.center_y - 447.0) <= 8.0, (
        f"Locked old floor y={r2.tower.center_y:.1f} instead of new top floor y=447"
    )

    # Floor 3: new tower top is at y=404!
    vision.reset_level()
    vision.scan(render_floors(3, 80.0, 294.0), timestamp=1.00)
    r3 = vision.scan(render_floors(3, 90.0, 300.0), timestamp=1.02)
    assert r3.mode == "SEPARATED" and r3.tower is not None
    assert abs(r3.tower.center_y - 404.0) <= 8.0


def test_moving_interior_never_becomes_tower_top() -> None:
    """Reproduce floor 20: when moving cake hangs over tower, its interior in static_mask never becomes tower_top."""
    vcfg = VisionConfig(
        hsv_ranges=[HSVRange(lower=[13, 36, 173], upper=[53, 166, 255])],
        layer_offset_y_px=43.5,
        min_block_area_px=120,
    )
    vision = IsometricTowerVision(vcfg)
    tower_xy = (200.0, 460.0)

    def render(mx: float, my: float) -> np.ndarray:
        frame = np.full((640, 400, 3), (185, 135, 115), dtype=np.uint8)
        for f in range(3, -1, -1):
            _draw_isometric_cake(frame, tower_xy[0], tower_xy[1] + f * 35.0, 50, 24, thickness=24)
        _draw_isometric_cake(frame, mx, my, 50, 24, thickness=24)
        return frame

    # Moving cake hangs right over the right half of tower, moving +2px/frame -> its solid interior is in static_mask!
    for i in range(5):
        r = vision.scan(render(230.0 + i * 2.5, 420.0 + i * 1.2), timestamp=i * 0.02)
        if r.mode == "SEPARATED":
            assert r.tower is not None and r.moving is not None
            # Tower MUST never be the moving cake at x~235!
            assert abs(r.tower.center_x - tower_xy[0]) <= 8.0
            assert r.tower.center_y > r.moving.center_y


def test_macos_mouse_controller_explicit_coords_and_click_state() -> None:
    """Verify MacOSMouseController sends explicit (x, y) and kCGMouseEventClickState=1."""
    from tower_bot.macos import MacOSMouseController

    events: list[dict] = []
    sleeps: list[float] = []

    class FakeQuartz:
        kCGEventSourceStateHIDSystemState = 1
        kCGHIDEventTap = 0
        kCGEventMouseMoved = 5
        kCGEventLeftMouseDown = 1
        kCGEventLeftMouseDragged = 6
        kCGEventLeftMouseUp = 2
        kCGMouseButtonLeft = 0
        kCGMouseEventClickState = 100

        @staticmethod
        def CGEventSourceCreate(state: int) -> str:
            return f"src:{state}"

        @staticmethod
        def CGEventCreateMouseEvent(src: object, ev_type: int, pos: tuple[float, float], btn: int) -> dict:
            return {"src": src, "type": ev_type, "pos": pos, "btn": btn, "fields": {}}

        @staticmethod
        def CGEventSetIntegerValueField(ev: dict, field: int, val: int) -> None:
            ev["fields"][field] = val

        @staticmethod
        def CGEventPost(tap: int, ev: dict) -> None:
            events.append({"tap": tap, **ev})

    ctrl = MacOSMouseController.__new__(MacOSMouseController)
    ctrl._q = FakeQuartz
    ctrl._move_settle_sec = 0.002
    ctrl._source = FakeQuartz.CGEventSourceCreate(1)

    ctrl.tap(
        x=950,
        y=790,
        hold_sec=0.080,
        drag_dx=2,
        drag_dy=-1,
        pre_delay_sec=0.010,
        sleep_fn=lambda s: sleeps.append(s),
    )

    assert [e["type"] for e in events] == [5, 1, 6, 2]
    assert events[0]["pos"] == (950.0, 790.0)
    assert events[1]["pos"] == (950.0, 790.0)
    assert events[1]["fields"][FakeQuartz.kCGMouseEventClickState] == 1
    assert events[2]["pos"] == (952.0, 789.0)
    assert events[2]["fields"][FakeQuartz.kCGMouseEventClickState] == 1
    assert events[3]["pos"] == (952.0, 789.0)
    assert events[3]["fields"][FakeQuartz.kCGMouseEventClickState] == 1
    # Pre-delay (10ms) split into 8ms before move + 2ms settle -> 0ms extra latency
    assert abs(sum(sleeps[:2]) - 0.010) < 1e-6
    assert abs(sum(sleeps[2:]) - 0.080) < 1e-6


def test_edge_clipped_spawning_cake_never_becomes_tower_top() -> None:
    """Reproduce 220424 floor 1: a cake clipped at the right ROI edge must never beat the real tower."""
    vcfg = VisionConfig(
        hsv_ranges=[HSVRange(lower=[24, 45, 195], upper=[45, 170, 255])],
        layer_offset_y_px=51.5,
        min_block_area_px=80,
    )
    vision = IsometricTowerVision(vcfg)
    # Establish persistent anchor at real tower center x=225
    vision._persistent_tower_anchor = (225.0, 510.0)

    def render(mx: float, my: float) -> np.ndarray:
        frame = np.full((640, 450, 3), (185, 135, 115), dtype=np.uint8)
        # Real tower centered at x=225, y=510
        _draw_isometric_cake(frame, 225.0, 510.0, 50, 24, thickness=24)
        # Stationary/spawning cake clipped at right ROI border (x=415 + 50 > 450)
        _draw_isometric_cake(frame, 415.0, 390.0, 50, 24, thickness=24)
        # Moving cake/fragment
        _draw_isometric_cake(frame, mx, my, 46, 22, thickness=20)
        return frame

    vision.scan(render(110.0, 420.0), timestamp=0.00)
    r = vision.scan(render(118.0, 424.0), timestamp=0.02)
    assert r.mode == "SEPARATED" and r.tower is not None
    assert abs(r.tower.center_x - 225.0) <= 5.0, f"Locked edge cake x={r.tower.center_x:.1f} instead of 225"


def test_predictor_rejects_bogus_speed_drop_at_high_floor() -> None:
    """Reproduce floor 66: when expected speed is ~235 px/s, a bogus 29 px/s turnaround estimate must NOT tap."""
    pcfg = PredictorConfig(latency_sec=0.10, min_speed_px_s=25.0, velocity_window=12)
    hum = Humanizer(ThumbZoneConfig(0, 0, 100, 100), HumanizerConfig(enabled=False))
    pred = DropPredictor(pcfg, hum)

    # Record a confirmed drop at 235 px/s
    pred.notify_dropped(0.0, speed_px_s=235.0)
    pred.update(0.40, None, None, now_ts=0.40)  # finish cooldown

    target = (200.0, 260.0)
    # Feed 4 frames moving at bogus ~30 px/s right into the trigger zone
    dec = None
    for i in range(4):
        t = 0.50 + i * 0.02
        mx = 195.0 + i * 0.6  # vx = 30 px/s
        my = 257.0 + i * 0.3
        blk = Block2D(center_x=mx, center_y=my, bbox=(int(mx - 15), int(my - 10), 30, 20), area=400)
        dec = pred.update(t, blk, target, now_ts=t)
        assert not dec.should_tap, "Must never fire on bogus 30 px/s when expected speed is 235 px/s"
    assert dec is not None and dec.state == "BAD_SPEED"


def test_streak_aware_latency_converges_fast_on_drift() -> None:
    """When real latency shifts by +35ms mid-run, streak-aware auto-tune catches up within 5 floors."""
    pcfg = PredictorConfig(
        latency_sec=0.090,
        auto_tune_latency=True,
        auto_tune_gain=0.15,
        auto_tune_max_step_ms=2.5,
    )
    hum = Humanizer(ThumbZoneConfig(0, 0, 100, 100), HumanizerConfig(enabled=False))
    pred = DropPredictor(pcfg, hum)

    true_lat_ms = 125.0
    vx = 180.0
    for _ in range(6):
        pred.notify_dropped(0.0, speed_px_s=190.0, tower_x=200.0, vx=vx)
        err_ms = true_lat_ms - pcfg.latency_sec * 1000.0
        overhang_px = vx * (err_ms / 1000.0)
        new_tower_x = 200.0 + 0.5 * overhang_px
        fb = pred.report_landing_feedback(new_tower_x)
        assert fb is not None

    remaining_err_px = vx * abs(pcfg.latency_sec * 1000.0 - true_lat_ms) / 1000.0
    assert remaining_err_px <= 2.5, (
        f"Expected convergence inside Perfect-Snap window (<=2.5px), got {remaining_err_px:.2f}px "
        f"(lat={pcfg.latency_sec * 1000:.1f}ms vs {true_lat_ms}ms)"
    )


def test_eroded_static_mask_upgrades_to_full_tower_component() -> None:
    """Reproduce floor 10: even if motion_mask erodes tower edges, locked tower keeps full width."""
    vcfg = VisionConfig(
        hsv_ranges=[HSVRange(lower=[24, 45, 195], upper=[45, 170, 255])],
        layer_offset_y_px=51.5,
        min_block_area_px=80,
    )
    vision = IsometricTowerVision(vcfg)

    def render(mx: float, my: float, ty_jitter: float = 0.0) -> np.ndarray:
        frame = np.full((600, 450, 3), (185, 135, 115), dtype=np.uint8)
        _draw_isometric_cake(frame, 225.0, 460.0 + ty_jitter, 95, 42, thickness=26)
        _draw_isometric_cake(frame, mx, my, 95, 42, thickness=26)
        return frame

    # Frame 1: slight 0.8px residual camera settle shifts tower edges into motion_mask
    vision.scan(render(105.0, 360.0, ty_jitter=0.8), timestamp=0.00)
    # Frame 2: tower settles, moving cake flies right
    r = vision.scan(render(115.0, 365.0, ty_jitter=0.0), timestamp=0.02)
    assert r.mode == "SEPARATED" and r.tower is not None
    assert r.tower.width >= 170, f"Tower width eroded to {r.tower.width}px instead of ~190px"
    assert abs(r.tower.center_x - 225.0) <= 3.0
