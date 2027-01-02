from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .config import VisionConfig


@dataclass(slots=True)
class Block2D:
    center_x: float
    center_y: float
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    area: int
    score: float = 1.0

    @property
    def width(self) -> int:
        return self.bbox[2]

    @property
    def height(self) -> int:
        return self.bbox[3]

    @property
    def equiv_size(self) -> float:
        return math.sqrt(max(1, self.area))


@dataclass(slots=True)
class VisionScanResult:
    moving: Block2D | None
    tower: Block2D | None
    target: tuple[float, float] | None
    mode: str  # "SEPARATED", "TEMPLATE", "SEARCHING", "LOST", "STUCK"
    mask: np.ndarray | None = None


class IsometricTowerVision:
    """
    Universal 2D tracker for isometric 2.5D 'Башня' (floors 1..500+):
    - Frame deduplication for 60Hz scrcpy at 120Hz capture
    - Camera scroll settling detector
    - Dual mask (HSV & Motion) to reject static lower floors & vertical cut-off slices
    - Top-layer tower freeze + hard Y-ceiling on TEMPLATE search
    - Adaptive full-res template for narrow blocks + Anti-Stuck Watchdog
    - Optional auto color adaptation on high-floor theme changes
    """

    def __init__(self, vision: VisionConfig) -> None:
        self.vision = vision
        self._open_kernel = (
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (max(1, vision.morph_open_px), max(1, vision.morph_open_px)),
            )
            if vision.morph_open_px > 1
            else None
        )
        self._close_kernel = (
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (max(1, vision.morph_close_px), max(1, vision.morph_close_px)),
            )
            if vision.morph_close_px > 1
            else None
        )
        self._motion_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._hsv_bounds: list[tuple[np.ndarray, np.ndarray]] = [
            (
                np.array(r.lower, dtype=np.uint8),
                np.array(r.upper, dtype=np.uint8),
            )
            for r in vision.hsv_ranges
        ]

        # Frame dedup & camera settling state
        self._prev_dup_thumb: np.ndarray | None = None
        self._prev_bgr: np.ndarray | None = None
        self._prev_settle_gray: np.ndarray | None = None
        self._settled_streak: int = 0

        # Persistent anchor across levels
        self._persistent_tower_anchor: tuple[float, float] | None = None

        # Per-level tracking state
        self._level_locked: bool = False
        self._template_locked: bool = False
        self._tower: Block2D | None = None
        self._tower_match_top_left: tuple[float, float] | None = None
        self._target: tuple[float, float] | None = None
        self._search_max_y: int | None = None
        self._template_bgr_small: np.ndarray | None = None
        self._template_mask_small: np.ndarray | None = None
        self._template_size_full: tuple[int, int] | None = None
        self._active_template_scale: float = float(vision.template_downscale)
        self._template_centroid_offset: tuple[float, float] = (0.0, 0.0)
        self._template_area: int = 0
        self._last_moving_center: tuple[float, float] | None = None
        self._prev_candidates: list[Block2D] | None = None

        # Anti-stuck watchdog & auto-color-adapt timers
        self._last_sig_move_pos: tuple[float, float] | None = None
        self._last_sig_move_ts: float | None = None
        self._empty_hsv_since: float | None = None
        self._occlusion_wait_frames: int = 0

    def reset_level(self) -> None:
        """Reset per-level freeze, template, and watchdog while keeping persistent anchor."""
        self._level_locked = False
        self._template_locked = False
        self._tower = None
        self._tower_match_top_left = None
        self._target = None
        self._search_max_y = None
        self._template_bgr_small = None
        self._template_mask_small = None
        self._template_size_full = None
        self._active_template_scale = float(self.vision.template_downscale)
        self._template_centroid_offset = (0.0, 0.0)
        self._template_area = 0
        self._last_moving_center = None
        self._prev_candidates = None
        self._last_sig_move_pos = None
        self._last_sig_move_ts = None
        self._prev_settle_gray = None
        self._settled_streak = 0
        self._occlusion_wait_frames = 0

    def reset_all(self) -> None:
        """Full reset (pause/resume or brand new game)."""
        self.reset_level()
        self._persistent_tower_anchor = None
        self._prev_dup_thumb = None
        self._prev_bgr = None
        self._empty_hsv_since = None

    def is_duplicate_frame(self, roi_bgr: np.ndarray) -> bool:
        """Detect duplicate frames from 60Hz scrcpy captured at 120Hz (ultra-fast stride check)."""
        # Stride-8 green channel covers the full ROI in ~0.01ms (130x faster than cvtColor+resize)
        h, w = roi_bgr.shape[:2]
        step_y = max(1, h // 64)
        step_x = max(1, w // 64)
        thumb = roi_bgr[::step_y, ::step_x, 1]
        if self._prev_dup_thumb is None or self._prev_dup_thumb.shape != thumb.shape:
            self._prev_dup_thumb = thumb.copy()
            return False
        mean_diff = float(np.mean(cv2.absdiff(thumb, self._prev_dup_thumb)))
        if mean_diff < self.vision.duplicate_frame_thresh:
            return True
        self._prev_dup_thumb = thumb.copy()
        return False

    def is_camera_settled(self, roi_bgr: np.ndarray) -> bool:
        """Return True once the bottom 28% of ROI (tower base, below flying cake) is static for 2 unique frames."""
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        h = gray.shape[0]
        y_start = int(h * 0.72)
        zone = gray[y_start:, :]
        if self._prev_settle_gray is None or self._prev_settle_gray.shape != zone.shape:
            self._prev_settle_gray = zone
            self._settled_streak = 0
            return False

        diff = cv2.absdiff(zone, self._prev_settle_gray)
        self._prev_settle_gray = zone
        # Also keep _prev_bgr fresh so motion_mask is ready immediately when settling finishes
        self._prev_bgr = roi_bgr.copy()

        changed_ratio = float(np.count_nonzero(diff > self.vision.motion_diff_thresh)) / float(
            max(1, diff.size)
        )
        if changed_ratio < self.vision.settle_motion_ratio:
            self._settled_streak += 1
        else:
            self._settled_streak = 0
        return self._settled_streak >= 2

    def _build_hsv_mask(self, roi_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        mask: np.ndarray | None = None
        for lower, upper in self._hsv_bounds:
            part = cv2.inRange(hsv, lower, upper)
            mask = part if mask is None else cv2.bitwise_or(mask, part)
        if mask is None:
            return np.zeros(roi_bgr.shape[:2], dtype=np.uint8)

        if self._open_kernel is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._open_kernel)
        if self._close_kernel is not None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._close_kernel)
        return mask

    def _build_motion_mask(self, roi_bgr: np.ndarray) -> np.ndarray | None:
        if self._prev_bgr is None or self._prev_bgr.shape != roi_bgr.shape:
            self._prev_bgr = roi_bgr.copy()
            return None
        # SIMD cv2.max across BGR channels catches color-contrast motion 6x faster than np.max
        ad = cv2.absdiff(roi_bgr, self._prev_bgr)
        diff = cv2.max(cv2.max(ad[:, :, 0], ad[:, :, 1]), ad[:, :, 2])
        self._prev_bgr = roi_bgr.copy()
        _, m = cv2.threshold(diff, self.vision.motion_diff_thresh, 255, cv2.THRESH_BINARY)
        m = cv2.dilate(m, self._motion_kernel, iterations=1)
        return m

    def _maybe_auto_adapt_color(
        self,
        roi_bgr: np.ndarray,
        hsv_mask: np.ndarray,
        motion_mask: np.ndarray | None,
        ts: float,
    ) -> np.ndarray:
        """If HSV mask is empty > 0.35s on a theme/color change, sample moving colored object."""
        if not self.vision.auto_adapt_color:
            return hsv_mask

        active_px = int(np.count_nonzero(hsv_mask))
        if active_px >= self.vision.min_block_area_px:
            self._empty_hsv_since = None
            return hsv_mask

        if self._empty_hsv_since is None:
            self._empty_hsv_since = ts
            return hsv_mask

        if (ts - self._empty_hsv_since) < 0.35 or motion_mask is None:
            return hsv_mask

        # Look for a sizable moving colored object in the upper 75% of ROI (exclude white snow S<35)
        h, _w = roi_bgr.shape[:2]
        upper_motion = motion_mask[: int(h * 0.75), :]
        comps = self._extract_components(upper_motion)
        hsv_full = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

        # Estimate background hue/val from static pixels so uncovered background in motion_mask is excluded
        bg_pixels = hsv_full[motion_mask == 0]
        bg_med = np.median(bg_pixels[::16], axis=0).astype(int) if len(bg_pixels) >= 16 else np.array([120, 70, 180])
        bg_h, bg_v = int(bg_med[0]), int(bg_med[2])

        for c in comps:
            if c.area < self.vision.min_block_area_px * 2:
                continue
            x, y, bw, bh = c.bbox
            patch_hsv = hsv_full[y : y + bh, x : x + bw]
            patch_m = upper_motion[y : y + bh, x : x + bw] > 0
            pixels = patch_hsv[patch_m]
            # Exclude desaturated snow (S < 35) and uncovered background pixels
            dh = np.minimum(
                np.abs(pixels[:, 0].astype(int) - bg_h),
                180 - np.abs(pixels[:, 0].astype(int) - bg_h),
            )
            dv = np.abs(pixels[:, 2].astype(int) - bg_v)
            fg = pixels[(pixels[:, 1] >= 35) & ((dh >= 15) | (dv >= 35))]
            if len(fg) < self.vision.min_block_area_px:
                continue
            med = np.median(fg, axis=0).astype(int)
            hc, sc, vc = int(med[0]), int(med[1]), int(med[2])
            lo = np.array([max(0, hc - 18), max(35, sc - 65), max(70, vc - 75)], dtype=np.uint8)
            hi = np.array([min(179, hc + 18), min(255, sc + 75), min(255, vc + 75)], dtype=np.uint8)
            self._hsv_bounds.append((lo, hi))
            self._empty_hsv_since = None
            return self._build_hsv_mask(roi_bgr)

        return hsv_mask

    def _extract_components(self, mask: np.ndarray) -> list[Block2D]:
        num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )
        comps: list[Block2D] = []
        min_area = self.vision.min_block_area_px
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            w = int(stats[lbl, cv2.CC_STAT_WIDTH])
            h = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            cx = float(centroids[lbl, 0])
            cy = float(centroids[lbl, 1])
            comps.append(Block2D(center_x=cx, center_y=cy, bbox=(x, y, w, h), area=area))

        comps.sort(key=lambda c: c.area, reverse=True)
        return comps[:12]

    @staticmethod
    def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    @staticmethod
    def _bbox_overlap_ratio(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ix0 = max(ax, bx)
        iy0 = max(ay, by)
        ix1 = min(ax + aw, bx + bw)
        iy1 = min(ay + ah, by + bh)
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        inter = float((ix1 - ix0) * (iy1 - iy0))
        min_area = float(max(1, min(aw * ah, bw * bh)))
        return inter / min_area

    @staticmethod
    def _bbox_min_gap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        dx = max(0, max(ax - (bx + bw), bx - (ax + aw)))
        dy = max(0, max(ay - (by + bh), by - (ay + ah)))
        return math.hypot(dx, dy)

    @classmethod
    def _is_tower_occluded_by_moving(cls, moving: Block2D, tower_blob: Block2D) -> bool:
        """True if tower top glaze area is occluded (smaller than 93% of moving glaze area)."""
        return tower_blob.area < 0.93 * moving.area

    def _can_lock_clean_template(
        self,
        moving: Block2D,
        tower: Block2D,
        roi_w: int,
    ) -> bool:
        mx, _my, mw, _mh = moving.bbox
        if mx < 6 or (mx + mw) > (roi_w - 6):
            return False
        if self._bbox_overlap_ratio(moving.bbox, tower.bbox) > 0.0:
            return False
        return self._bbox_min_gap(moving.bbox, tower.bbox) >= 6.0

    @staticmethod
    def _motion_overlap(
        c: Block2D,
        hsv_mask: np.ndarray,
        motion_mask: np.ndarray | None,
    ) -> float:
        if motion_mask is None:
            return 1.0
        x, y, w, h = c.bbox
        sub_h = hsv_mask[y : y + h, x : x + w]
        sub_m = motion_mask[y : y + h, x : x + w]
        both = cv2.bitwise_and(sub_h, sub_m)
        return float(np.count_nonzero(both)) / float(max(1, c.area))

    def _compute_displacements(
        self, comps: list[Block2D]
    ) -> list[tuple[float, float, float, float]] | None:
        """Return (dist, dx, dy, area_rel_diff) from nearest component in _prev_candidates."""
        if not self._prev_candidates:
            return None
        out: list[tuple[float, float, float, float]] = []
        for c in comps:
            best_p = min(
                self._prev_candidates,
                key=lambda p: self._dist((c.center_x, c.center_y), (p.center_x, p.center_y)),
            )
            dx = c.center_x - best_p.center_x
            dy = c.center_y - best_p.center_y
            area_rel_diff = abs(c.area - best_p.area) / float(max(1, best_p.area))
            out.append((math.hypot(dx, dy), dx, dy, area_rel_diff))
        return out

    def _capture_template(self, roi_bgr: np.ndarray, mask: np.ndarray, moving: Block2D) -> None:
        x, y, w, h = moving.bbox
        if w < 4 or h < 4:
            return
        crop_bgr = roi_bgr[y : y + h, x : x + w]
        crop_mask = mask[y : y + h, x : x + w]

        # Adaptive scale: 1.0x for narrow blocks, 0.35x for huge early cakes, 0.5x otherwise
        if min(w, h) < self.vision.small_block_fullres_px:
            scale = 1.0
        elif w >= 140 and h >= 60:
            scale = min(float(self.vision.template_downscale), 0.35)
        else:
            scale = float(self.vision.template_downscale)
        self._active_template_scale = scale
        sw = max(3, int(round(w * scale)))
        sh = max(3, int(round(h * scale)))

        if scale >= 0.99:
            self._template_bgr_small = crop_bgr.copy()
            _, bin_mask = cv2.threshold(crop_mask, 127, 255, cv2.THRESH_BINARY)
        else:
            self._template_bgr_small = cv2.resize(crop_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
            resized_mask = cv2.resize(crop_mask, (sw, sh), interpolation=cv2.INTER_NEAREST)
            _, bin_mask = cv2.threshold(resized_mask, 127, 255, cv2.THRESH_BINARY)

        self._template_mask_small = bin_mask
        self._template_size_full = (w, h)
        self._template_centroid_offset = (moving.center_x - x, moving.center_y - y)
        self._template_area = moving.area

    @staticmethod
    def _subpixel_peak(res: np.ndarray, mx: int, my: int) -> tuple[float, float]:
        h, w = res.shape
        dx = 0.0
        dy = 0.0
        if 0 < mx < w - 1:
            l, c, r = float(res[my, mx - 1]), float(res[my, mx]), float(res[my, mx + 1])
            denom = l - 2.0 * c + r
            if abs(denom) > 1e-6:
                dx = max(-0.5, min(0.5, 0.5 * (l - r) / denom))
        if 0 < my < h - 1:
            u, c, d = float(res[my - 1, mx]), float(res[my, mx]), float(res[my + 1, mx])
            denom = u - 2.0 * c + d
            if abs(denom) > 1e-6:
                dy = max(-0.5, min(0.5, 0.5 * (u - d) / denom))
        return mx + dx, my + dy

    def _match_in_region(
        self,
        roi_bgr: np.ndarray,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        suppress_top_left: tuple[float, float] | None = None,
    ) -> tuple[float, float, float] | None:
        assert self._template_bgr_small is not None
        assert self._template_mask_small is not None

        scale = self._active_template_scale
        sub = roi_bgr[y0:y1, x0:x1]
        if sub.size == 0:
            return None

        th, tw = self._template_bgr_small.shape[:2]
        if scale >= 0.99:
            sub_small = sub
        else:
            sw = max(1, int(round(sub.shape[1] * scale)))
            sh = max(1, int(round(sub.shape[0] * scale)))
            if sw < tw or sh < th:
                return None
            sub_small = cv2.resize(sub, (sw, sh), interpolation=cv2.INTER_AREA)

        if sub_small.shape[1] < tw or sub_small.shape[0] < th:
            return None

        res = cv2.matchTemplate(
            sub_small,
            self._template_bgr_small,
            cv2.TM_CCOEFF_NORMED,
            mask=self._template_mask_small,
        )
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)

        # Suppress stationary tower peak so matchTemplate never jumps onto the tower below
        if suppress_top_left is not None and self.vision.tower_peak_suppress_radius_px > 0:
            stx, sty = suppress_top_left
            rx = int(round((stx - x0) * scale))
            ry = int(round((sty - y0) * scale))
            rad = max(1, int(round(self.vision.tower_peak_suppress_radius_px * scale)))
            rh, rw = res.shape
            ry0 = max(0, ry - rad)
            ry1 = min(rh, ry + rad + 1)
            rx0 = max(0, rx - rad)
            rx1 = min(rw, rx + rad + 1)
            if ry1 > ry0 and rx1 > rx0:
                res[ry0:ry1, rx0:rx1] = -1.0

        _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(res)
        if not math.isfinite(max_val):
            return None

        sub_x, sub_y = self._subpixel_peak(res, max_loc[0], max_loc[1])
        full_x = x0 + (sub_x / scale)
        full_y = y0 + (sub_y / scale)
        return float(max_val), full_x, full_y

    def _extract_tower_top_layer(
        self,
        roi_bgr: np.ndarray,
        mask: np.ndarray,
        tower_blob: Block2D,
        moving: Block2D,
    ) -> Block2D:
        """Pinpoint ONLY the top trimmed cake layer of the tower, ignoring wider lower floors."""
        roi_h, roi_w = roi_bgr.shape[:2]
        tx, ty, tw, th = tower_blob.bbox
        mx, _my, mw, mh = moving.bbox
        off_x, off_y = self._template_centroid_offset

        moving_unclipped = (mx >= 4) and (mx + mw <= roi_w - 4)
        if moving_unclipped and self._template_bgr_small is not None:
            half_w = max(tw, mw) * 0.5 + 8.0
            sx0 = max(0, int(round(tower_blob.center_x - half_w)))
            sy0 = max(0, ty - 6)
            sx1 = min(roi_w, int(round(tower_blob.center_x + half_w)))
            sy1 = min(roi_h, ty + max(th, mh) + 16)
            match = self._match_in_region(roi_bgr, sx0, sy0, sx1, sy1)
            if match is not None and match[0] >= 0.72:
                score, fx, fy = match
                return Block2D(
                    center_x=fx + off_x,
                    center_y=fy + off_y,
                    bbox=(int(round(fx)), int(round(fy)), mw, mh),
                    area=moving.area,
                    score=score,
                )

        # If tower_blob is already a single isolated top layer (not merged with lower floors),
        # its full-diamond centroid is far more accurate than a top-55% slice!
        if th <= int(round(mh * 1.20)):
            return tower_blob

        slice_h = max(6, min(th, int(round(mh * 0.55))))
        top_slice = mask[ty : ty + slice_h, tx : tx + tw]
        _ys, xs = np.nonzero(top_slice)
        top_cx = float(tx + np.mean(xs)) if len(xs) > 0 else tower_blob.center_x
        top_cy = float(ty + (off_y if off_y > 0 else min(th, mh) * 0.5))
        box_w = min(tw, mw) if moving_unclipped else tw
        box_h = min(th, mh)
        box_x = int(round(top_cx - box_w * 0.5))
        return Block2D(
            center_x=top_cx,
            center_y=top_cy,
            bbox=(max(0, box_x), ty, box_w, box_h),
            area=min(tower_blob.area, moving.area),
            score=1.0,
        )

    def _find_separated_moving(
        self,
        comps: list[Block2D],
        hsv_mask: np.ndarray,
        motion_mask: np.ndarray | None,
        disps: list[tuple[float, float, float, float]] | None,
        predicted_center: tuple[float, float] | None,
    ) -> Block2D | None:
        if self._tower is None or self._template_area <= 0:
            return None

        min_area = 0.55 * self._template_area
        max_area = 1.45 * self._template_area
        tower_bbox = self._tower.bbox
        max_y = (
            self._search_max_y
            if self._search_max_y is not None
            else int(tower_bbox[1] + tower_bbox[3] * 0.85)
        )

        candidates: list[Block2D] = []
        for idx, c in enumerate(comps):
            if not (min_area <= c.area <= max_area):
                continue
            if self._bbox_overlap_ratio(c.bbox, tower_bbox) >= 0.12:
                continue
            if c.center_y > max_y + c.height * 0.5:
                continue
            # Require actual motion overlap or frame displacement (never grab static lower stripes)
            disp = disps[idx][0] if disps is not None else 0.0
            m_ov = self._motion_overlap(c, hsv_mask, motion_mask)
            if motion_mask is not None and m_ov < 0.04 and disp < 1.5:
                continue
            candidates.append(c)

        if not candidates:
            return None

        ref = predicted_center or self._last_moving_center
        if ref is not None:
            best = min(candidates, key=lambda c: self._dist((c.center_x, c.center_y), ref))
            max_jump = max(110.0, self._tower.equiv_size * 1.4)
            if self._dist((best.center_x, best.center_y), ref) > max_jump:
                return None
            return best
        return candidates[0]

    def _track_with_template(
        self,
        roi_bgr: np.ndarray,
        predicted_center: tuple[float, float] | None = None,
    ) -> Block2D | None:
        if self._template_bgr_small is None or self._template_size_full is None:
            return None

        h, w = roi_bgr.shape[:2]
        tw_full, th_full = self._template_size_full
        # Hard vertical ceiling: physically forbidden to search lower tower floors!
        y_ceil = (
            min(h, self._search_max_y + th_full)
            if self._search_max_y is not None
            else h
        )
        best: tuple[float, float, float] | None = None

        search_center = predicted_center or self._last_moving_center
        if search_center is not None:
            lx, ly = search_center
            pad = self.vision.local_search_pad_px
            x0 = max(0, int(round(lx - tw_full * 0.5 - pad)))
            y0 = max(0, int(round(ly - th_full * 0.5 - pad)))
            x1 = min(w, int(round(lx + tw_full * 0.5 + pad)))
            y1 = min(y_ceil, int(round(ly + th_full * 0.5 + pad)))
            if y1 > y0 + th_full:
                best = self._match_in_region(
                    roi_bgr, x0, y0, x1, y1, suppress_top_left=self._tower_match_top_left
                )

        # Fallback search: full width, but STILL strictly clamped by y_ceil and tower-suppressed!
        if best is None or best[0] < self.vision.min_match_score:
            if y_ceil >= th_full:
                full_best = self._match_in_region(
                    roi_bgr, 0, 0, w, y_ceil, suppress_top_left=self._tower_match_top_left
                )
                if full_best is not None and (best is None or full_best[0] > best[0]):
                    best = full_best

        if best is None or best[0] < self.vision.min_match_score:
            return None

        score, fx, fy = best
        off_x, off_y = self._template_centroid_offset
        cx = fx + off_x
        cy = fy + off_y

        # Outlier-gate: reject sudden TEMPLATE jumps away from predicted trajectory
        if predicted_center is not None and self.vision.max_tracking_jump_px > 0:
            if self._dist((cx, cy), predicted_center) > self.vision.max_tracking_jump_px:
                return None

        self._last_moving_center = (cx, cy)
        return Block2D(
            center_x=cx,
            center_y=cy,
            bbox=(int(round(fx)), int(round(fy)), tw_full, th_full),
            area=self._template_area,
            score=score,
        )

    def _try_lock_level(
        self,
        roi_bgr: np.ndarray,
        hsv_mask: np.ndarray,
        motion_mask: np.ndarray | None,
        comps: list[Block2D],
        disps: list[tuple[float, float, float, float]] | None,
        allow_single_frame_init: bool,
    ) -> Block2D | None:
        if len(comps) < 2:
            return None

        moving: Block2D | None = None
        tower_blob: Block2D | None = None

        if disps is not None:
            # 1) Identify moving candidate: rigid diagonal motion + motion_mask overlap
            #    Rejects stationary floors, vertical falling slices, AND growing/shrinking occluded fragments!
            moving_candidates: list[tuple[int, float]] = []
            for idx, (dist, dx, dy, area_rel_diff) in enumerate(disps):
                if dist < 1.1:
                    continue
                if abs(dx) < 0.9:
                    continue
                if (abs(dy) / max(0.5, abs(dx))) > 1.4:
                    continue
                if not allow_single_frame_init and area_rel_diff > 0.12:
                    continue
                m_ov = self._motion_overlap(comps[idx], hsv_mask, motion_mask)
                if motion_mask is not None and m_ov < 0.06:
                    continue
                moving_candidates.append((idx, dist))

            if not moving_candidates:
                return None

            # Pick the largest rigid moving diagonal candidate (never a small uncovering fragment!)
            moving_idx = max(moving_candidates, key=lambda item: comps[item[0]].area)[0]
            moving = comps[moving_idx]

            # 2) Find topmost static tower component from static_mask (hsv & ~motion)
            #    Exclude any component overlapping a MOVING blob (a solid moving diamond's
            #    interior has ~0 pixel diff and leaks into static_mask!), and never pick
            #    a tower_blob that sits ABOVE the moving cake.
            moving_bboxes = (
                [
                    comps[i].bbox for i in range(len(comps))
                    if disps[i][0] >= 1.1 and abs(disps[i][1]) >= 0.9
                ]
                if not allow_single_frame_init
                else []
            )
            min_tower_area = 0.40 * moving.area
            static_comps: list[Block2D] = []
            if motion_mask is not None:
                static_mask = cv2.bitwise_and(hsv_mask, cv2.bitwise_not(motion_mask))
                for sc in self._extract_components(static_mask):
                    if sc.area < min_tower_area:
                        continue
                    if self._bbox_overlap_ratio(sc.bbox, moving.bbox) >= 0.25:
                        continue
                    if any(self._bbox_overlap_ratio(sc.bbox, mb) >= 0.35 for mb in moving_bboxes):
                        continue
                    static_comps.append(sc)

            if static_comps:
                roi_w = roi_bgr.shape[1]
                # A real tower never sits clipped against the left/right ROI border (spawning cakes do!)
                unclipped_static = [
                    sc for sc in static_comps
                    if sc.bbox[0] > 2 and (sc.bbox[0] + sc.bbox[2]) < (roi_w - 2)
                ]
                if unclipped_static:
                    static_comps = unclipped_static

                # Prefer full-sized top layers (area >= 80% of moving) so lower glaze stripes
                # never win over the actual top diamond of the tower!
                full_static = [sc for sc in static_comps if sc.area >= 0.80 * moving.area]
                pool = full_static if full_static else static_comps

                # Once we know the tower's X anchor, reject far-off edge objects (> 0.75 * width away)
                if self._persistent_tower_anchor is not None:
                    anc_x = self._persistent_tower_anchor[0]
                    max_dx = max(75.0, moving.width * 0.75)
                    near_anchor = [sc for sc in pool if abs(sc.center_x - anc_x) <= max_dx]
                    if near_anchor:
                        pool = near_anchor

                top_y = min(sc.bbox[1] for sc in pool)
                # Window +18px (< half a layer height) guarantees lower floors never enter near_top
                near_top = [sc for sc in pool if sc.bbox[1] <= top_y + 18]
                if self._persistent_tower_anchor is not None:
                    anc_x = self._persistent_tower_anchor[0]
                    tower_blob = min(near_top, key=lambda sc: abs(sc.center_x - anc_x))
                else:
                    tower_blob = min(near_top, key=lambda sc: sc.bbox[1])

                # Upgrade static_mask fragment to full un-eroded HSV component when separated & static
                for idx_c, full_c in enumerate(comps):
                    if idx_c == moving_idx:
                        continue
                    if disps[idx_c][0] >= 1.2:
                        continue
                    if full_c.height > int(round(moving.height * 1.25)):
                        continue
                    if self._bbox_overlap_ratio(full_c.bbox, moving.bbox) >= 0.15:
                        continue
                    if self._bbox_overlap_ratio(tower_blob.bbox, full_c.bbox) >= 0.45:
                        tower_blob = full_c
                        break
            else:
                stationary = [
                    comps[i] for i in range(len(comps))
                    if i != moving_idx
                    and comps[i].area >= min_tower_area
                    and disps[i][0] < 1.2
                ]
                if not stationary and allow_single_frame_init:
                    stationary = [
                        comps[i] for i in range(len(comps))
                        if i != moving_idx and comps[i].area >= min_tower_area
                    ]
                if not stationary:
                    return None
                tower_blob = min(stationary, key=lambda sc: sc.bbox[1])

        elif allow_single_frame_init:
            c0, c1 = comps[0], comps[1]
            if c0.center_y >= c1.center_y:
                tower_blob, moving = c0, c1
            else:
                tower_blob, moving = c1, c0

        if moving is None or tower_blob is None:
            return None

        # Never lock onto an eroded/tiny tower fragment (moving cake & tower top have matching size)
        if not allow_single_frame_init:
            if tower_blob.area < 0.70 * moving.area or tower_blob.width < 0.72 * moving.width:
                return None

        # Never lock while the tower itself is still scrolling vertically (camera scroll on floor 7+)
        if not allow_single_frame_init and self._prev_candidates:
            nearest_prev_t = min(
                self._prev_candidates,
                key=lambda p: self._dist((tower_blob.center_x, tower_blob.center_y), (p.center_x, p.center_y)),
            )
            if self._dist(
                (tower_blob.center_x, tower_blob.center_y),
                (nearest_prev_t.center_x, nearest_prev_t.center_y),
            ) > 1.2:
                return None

        # Wait until moving cake clears the tower's top glaze diamond before locking!
        if not allow_single_frame_init and self._is_tower_occluded_by_moving(moving, tower_blob):
            self._occlusion_wait_frames += 1
            # Never force-lock a heavily occluded (<80% area) tower blob
            if tower_blob.area < 0.80 * moving.area or self._occlusion_wait_frames < 25:
                return None
        self._occlusion_wait_frames = 0

        self._capture_template(roi_bgr, hsv_mask, moving)
        static_for_refine = (
            cv2.bitwise_and(hsv_mask, cv2.bitwise_not(motion_mask))
            if motion_mask is not None
            else hsv_mask
        )
        tower_top = self._extract_tower_top_layer(roi_bgr, static_for_refine, tower_blob, moving)

        self._tower = tower_top
        off_x, off_y = self._template_centroid_offset
        self._tower_match_top_left = (
            tower_top.center_x - off_x,
            tower_top.center_y - off_y,
        )
        self._template_locked = self._can_lock_clean_template(
            moving, tower_top, roi_bgr.shape[1]
        )
        self._target = (
            tower_top.center_x,
            tower_top.center_y - self.vision.layer_offset_y_px,
        )
        self._search_max_y = int(tower_top.bbox[1] + tower_top.height * 0.65)
        self._last_moving_center = (moving.center_x, moving.center_y)
        self._level_locked = True

        if self._persistent_tower_anchor is None:
            self._persistent_tower_anchor = (tower_top.center_x, tower_top.center_y)
        else:
            ax, ay = self._persistent_tower_anchor
            self._persistent_tower_anchor = (
                0.7 * ax + 0.3 * tower_top.center_x,
                0.7 * ay + 0.3 * tower_top.center_y,
            )
        return moving

    def _check_watchdog(self, moving: Block2D, ts: float) -> bool:
        """Return True if tracked moving position is stuck (< 3px for >= stuck_timeout_sec)."""
        pos = (moving.center_x, moving.center_y)
        if self._last_sig_move_pos is None or self._last_sig_move_ts is None:
            self._last_sig_move_pos = pos
            self._last_sig_move_ts = ts
            return False
        if self._dist(pos, self._last_sig_move_pos) >= 3.0:
            self._last_sig_move_pos = pos
            self._last_sig_move_ts = ts
            return False
        return (ts - self._last_sig_move_ts) >= self.vision.stuck_timeout_sec

    def scan(
        self,
        roi_bgr: np.ndarray,
        return_mask: bool = False,
        predicted_center: tuple[float, float] | None = None,
        allow_single_frame_init: bool = False,
        timestamp: float | None = None,
    ) -> VisionScanResult:
        ts = time.perf_counter() if timestamp is None else timestamp
        motion_mask = self._build_motion_mask(roi_bgr)
        hsv_mask = self._build_hsv_mask(roi_bgr)
        hsv_mask = self._maybe_auto_adapt_color(roi_bgr, hsv_mask, motion_mask, ts)

        comps = self._extract_components(hsv_mask)
        disps = self._compute_displacements(comps)

        if self._level_locked:
            sep_moving = self._find_separated_moving(
                comps, hsv_mask, motion_mask, disps, predicted_center
            )
            self._prev_candidates = comps
            if sep_moving is not None:
                if self._check_watchdog(sep_moving, ts):
                    return VisionScanResult(
                        moving=None,
                        tower=self._tower,
                        target=self._target,
                        mode="STUCK",
                        mask=hsv_mask if return_mask else None,
                    )
                self._last_moving_center = (sep_moving.center_x, sep_moving.center_y)
                if (
                    not self._template_locked
                    and self._tower is not None
                    and self._can_lock_clean_template(sep_moving, self._tower, roi_bgr.shape[1])
                ):
                    self._capture_template(roi_bgr, hsv_mask, sep_moving)
                    off_x, off_y = self._template_centroid_offset
                    self._tower_match_top_left = (
                        self._tower.center_x - off_x,
                        self._tower.center_y - off_y,
                    )
                    self._template_locked = True
                return VisionScanResult(
                    moving=sep_moving,
                    tower=self._tower,
                    target=self._target,
                    mode="SEPARATED",
                    mask=hsv_mask if return_mask else None,
                )

            tracked = self._track_with_template(roi_bgr, predicted_center=predicted_center)
            if tracked is not None:
                if self._check_watchdog(tracked, ts):
                    return VisionScanResult(
                        moving=None,
                        tower=self._tower,
                        target=self._target,
                        mode="STUCK",
                        mask=hsv_mask if return_mask else None,
                    )
                return VisionScanResult(
                    moving=tracked,
                    tower=self._tower,
                    target=self._target,
                    mode="TEMPLATE",
                    mask=hsv_mask if return_mask else None,
                )

            return VisionScanResult(
                moving=None,
                tower=self._tower,
                target=self._target,
                mode="LOST",
                mask=hsv_mask if return_mask else None,
            )

        moving = self._try_lock_level(
            roi_bgr,
            hsv_mask,
            motion_mask,
            comps,
            disps,
            allow_single_frame_init=allow_single_frame_init,
        )
        self._prev_candidates = comps
        if moving is not None:
            self._last_sig_move_pos = (moving.center_x, moving.center_y)
            self._last_sig_move_ts = ts
            return VisionScanResult(
                moving=moving,
                tower=self._tower,
                target=self._target,
                mode="SEPARATED",
                mask=hsv_mask if return_mask else None,
            )

        tower_preview = comps[0] if len(comps) >= 1 else None
        target_preview = (
            (tower_preview.center_x, tower_preview.center_y - self.vision.layer_offset_y_px)
            if tower_preview is not None
            else None
        )
        return VisionScanResult(
            moving=None,
            tower=tower_preview,
            target=target_preview,
            mode="SEARCHING",
            mask=hsv_mask if return_mask else None,
        )

    def draw_debug_overlay(
        self,
        roi_bgr: np.ndarray,
        scan: VisionScanResult,
        velocity_xy: tuple[float, float] | None = None,
        t_hit_sec: float | None = None,
        fps: float = 0.0,
        state: str = "",
        latency_ms: float | None = None,
    ) -> np.ndarray:
        """Render 2D diagnostic overlay with bounding boxes, target crosshair, and Y ceiling."""
        vis = roi_bgr.copy()

        if self._search_max_y is not None:
            cv2.line(vis, (0, self._search_max_y), (vis.shape[1] - 1, self._search_max_y), (180, 120, 255), 1)

        if scan.tower is not None:
            tx, ty, tw, th = scan.tower.bbox
            cv2.rectangle(vis, (tx, ty), (tx + tw, ty + th), (0, 140, 255), 2)
            cv2.circle(
                vis,
                (int(round(scan.tower.center_x)), int(round(scan.tower.center_y))),
                4,
                (0, 140, 255),
                -1,
            )

        if scan.target is not None:
            px, py = int(round(scan.target[0])), int(round(scan.target[1]))
            cv2.line(vis, (px - 14, py), (px + 14, py), (0, 255, 255), 2)
            cv2.line(vis, (px, py - 14), (px, py + 14), (0, 255, 255), 2)
            cv2.circle(vis, (px, py), 6, (0, 0, 255), 2)

        if scan.moving is not None:
            mx, my, mw, mh = scan.moving.bbox
            mcx = int(round(scan.moving.center_x))
            mcy = int(round(scan.moving.center_y))
            cv2.rectangle(vis, (mx, my), (mx + mw, my + mh), (0, 255, 0), 2)
            cv2.circle(vis, (mcx, mcy), 5, (0, 255, 0), -1)

            if velocity_xy is not None:
                vx, vy = velocity_xy
                ex = int(round(mcx + vx * 0.15))
                ey = int(round(mcy + vy * 0.15))
                cv2.arrowedLine(vis, (mcx, mcy), (ex, ey), (255, 255, 0), 2, tipLength=0.25)

        speed = math.hypot(*velocity_xy) if velocity_xy is not None else None
        score_str = f"{scan.moving.score:.2f}" if scan.moving is not None else "---"
        lat_str = f" | lat={latency_ms:.0f}ms" if latency_ms is not None else ""
        lines = [
            f"FPS: {fps:5.1f} | {scan.mode} | {state}{lat_str}",
            f"Moving: {f'({scan.moving.center_x:.0f},{scan.moving.center_y:.0f}) s={score_str}' if scan.moving else 'NONE'}",
            f"Target: {f'({scan.target[0]:.0f},{scan.target[1]:.0f})' if scan.target else 'NONE'}",
            f"|v|={speed:.1f} px/s" if speed is not None else "|v|=---",
            f"t_hit={t_hit_sec * 1000:.1f} ms" if t_hit_sec is not None else "t_hit=---",
        ]
        y_text = 20
        for line in lines:
            cv2.putText(
                vis, line, (8, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA
            )
            cv2.putText(
                vis, line, (8, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA
            )
            y_text += 19

        return vis
