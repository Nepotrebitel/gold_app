from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import mss
import numpy as np

from gold_app.tower_bot.config import BotConfig, HSVRange, ROIConfig, ThumbZoneConfig
from gold_app.tower_bot.vision import IsometricTowerVision


def _grab_screen(monitor_index: int = 1) -> tuple[np.ndarray, dict[str, int]]:
    with mss.mss() as sct:
        mon = sct.monitors[monitor_index]
        raw = sct.grab(mon)
        img = np.ascontiguousarray(np.asarray(raw, dtype=np.uint8)[:, :, :3])
        return img, dict(mon)


def _select_box(window_title: str, image: np.ndarray) -> tuple[int, int, int, int]:
    h, w = image.shape[:2]
    scale = min(1.0, 1400.0 / max(1, w), 850.0 / max(1, h))
    disp = cv2.resize(image, (int(w * scale), int(h * scale))) if scale < 1.0 else image

    x, y, bw, bh = cv2.selectROI(window_title, disp, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(window_title)
    if bw <= 0 or bh <= 0:
        raise RuntimeError("Selection cancelled.")
    return (
        int(round(x / scale)),
        int(round(y / scale)),
        int(round(bw / scale)),
        int(round(bh / scale)),
    )


def run_calibration(
    output_path: Path,
    monitor_index: int = 1,
    image_path: Path | None = None,
) -> None:
    cfg = BotConfig.load(output_path) if output_path.exists() else BotConfig()

    if image_path is not None:
        # Support Unicode paths on Windows via np.fromfile + cv2.imdecode
        data = np.fromfile(str(image_path), dtype=np.uint8)
        full_img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if full_img is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        mon_offset_x, mon_offset_y = 0, 0
        live_mode = False
    else:
        print("[CALIBRATE] Capturing screen... Make sure scrcpy / iPhone Mirroring is visible.")
        full_img, mon = _grab_screen(monitor_index)
        mon_offset_x, mon_offset_y = mon["left"], mon["top"]
        live_mode = True

    print("[STEP 1/3] Draw a rectangle around the GAME PLAY AREA (ROI), then press ENTER/SPACE.")
    rx, ry, rw, rh = _select_box("Step 1/3: Select Game ROI (ENTER to confirm)", full_img)
    cfg.roi = ROIConfig(
        left=mon_offset_x + rx,
        top=mon_offset_y + ry,
        width=rw,
        height=rh,
    )
    roi_sample = full_img[ry : ry + rh, rx : rx + rw].copy()

    print("[STEP 2/3] Tune layer_dy & HSV bounds for isometric cake layers.")
    print("  - Left-click on a cake layer (корж) to auto-sample its HSV color.")
    print("  - Adjust 'layer_dy' so the red-yellow crosshair sits right above the tower center.")
    print("  - Press 'A' to add current HSV range (for multi-color layers), 'C' to clear extras.")
    print("  - Press ENTER or S to confirm and continue; ESC to abort.")

    win = "Step 2/3: Tune layer_dy & HSV (click cake, A=add HSV, S/ENTER=save)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    init_lo = cfg.vision.hsv_ranges[0].lower if cfg.vision.hsv_ranges else [5, 65, 90]
    init_hi = cfg.vision.hsv_ranges[0].upper if cfg.vision.hsv_ranges else [50, 255, 255]
    extra_ranges: list[HSVRange] = list(cfg.vision.hsv_ranges[1:]) if len(cfg.vision.hsv_ranges) > 1 else []

    def _noop(_: int) -> None:
        pass

    cv2.createTrackbar("layer_dy", win, min(250, max(0, int(round(cfg.vision.layer_offset_y_px)))), 250, _noop)
    cv2.createTrackbar("min_area", win, min(2000, max(50, int(cfg.vision.min_block_area_px))), 2000, _noop)
    cv2.createTrackbar("H_min", win, init_lo[0], 179, _noop)
    cv2.createTrackbar("H_max", win, init_hi[0], 179, _noop)
    cv2.createTrackbar("S_min", win, init_lo[1], 255, _noop)
    cv2.createTrackbar("S_max", win, init_hi[1], 255, _noop)
    cv2.createTrackbar("V_min", win, init_lo[2], 255, _noop)
    cv2.createTrackbar("V_max", win, init_hi[2], 255, _noop)

    latest_roi = {"img": roi_sample}

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        img = latest_roi["img"]
        if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
            patch = img[max(0, y - 3) : y + 4, max(0, x - 3) : x + 4]
            hsv_patch = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            med = np.median(hsv_patch.reshape(-1, 3), axis=0).astype(int)
            h_c, s_c, v_c = int(med[0]), int(med[1]), int(med[2])
            cv2.setTrackbarPos("H_min", win, max(0, h_c - 20))
            cv2.setTrackbarPos("H_max", win, min(179, h_c + 20))
            cv2.setTrackbarPos("S_min", win, max(0, s_c - 65))
            cv2.setTrackbarPos("S_max", win, min(255, s_c + 65))
            cv2.setTrackbarPos("V_min", win, max(0, v_c - 75))
            cv2.setTrackbarPos("V_max", win, min(255, v_c + 75))
            print(f"[SAMPLE] Clicked HSV=({h_c}, {s_c}, {v_c})")

    cv2.setMouseCallback(win, on_mouse)

    sct = mss.mss() if live_mode else None
    mon_roi = {
        "left": cfg.roi.left,
        "top": cfg.roi.top,
        "width": cfg.roi.width,
        "height": cfg.roi.height,
    }

    try:
        while True:
            if sct is not None:
                raw = sct.grab(mon_roi)
                roi_bgr = np.ascontiguousarray(np.asarray(raw, dtype=np.uint8)[:, :, :3])
            else:
                roi_bgr = roi_sample
            latest_roi["img"] = roi_bgr

            layer_dy = float(cv2.getTrackbarPos("layer_dy", win))
            min_area = max(50, cv2.getTrackbarPos("min_area", win))
            h_min = cv2.getTrackbarPos("H_min", win)
            h_max = cv2.getTrackbarPos("H_max", win)
            s_min = cv2.getTrackbarPos("S_min", win)
            s_max = cv2.getTrackbarPos("S_max", win)
            v_min = cv2.getTrackbarPos("V_min", win)
            v_max = cv2.getTrackbarPos("V_max", win)

            active_range = HSVRange(lower=[h_min, s_min, v_min], upper=[h_max, s_max, v_max])
            cfg.vision.layer_offset_y_px = layer_dy
            cfg.vision.min_block_area_px = min_area
            cfg.vision.hsv_ranges = [active_range, *extra_ranges]

            vision = IsometricTowerVision(cfg.vision)
            scan = vision.scan(roi_bgr, return_mask=True, allow_single_frame_init=True)
            overlay = vision.draw_debug_overlay(
                roi_bgr,
                scan=scan,
                state=f"CALIBRATE (HSV ranges: {len(cfg.vision.hsv_ranges)})",
            )

            mask_bgr = (
                cv2.cvtColor(scan.mask, cv2.COLOR_GRAY2BGR)
                if scan.mask is not None
                else np.zeros_like(roi_bgr)
            )
            combined = np.hstack([overlay, mask_bgr])
            cv2.imshow(win, combined)

            key = cv2.waitKey(16) & 0xFF
            if key in (ord("a"), ord("A")):
                extra_ranges.append(
                    HSVRange(lower=[h_min, s_min, v_min], upper=[h_max, s_max, v_max])
                )
                print(
                    f"[HSV] Added range #{len(extra_ranges) + 1}: "
                    f"lower={[h_min, s_min, v_min]}, upper={[h_max, s_max, v_max]}"
                )
            elif key in (ord("c"), ord("C")):
                extra_ranges.clear()
                print("[HSV] Cleared extra HSV ranges.")
            elif key in (13, ord("s"), ord("S")):
                break
            elif key == 27:
                raise RuntimeError("Calibration cancelled.")
    finally:
        if sct is not None:
            sct.close()
        cv2.destroyWindow(win)

    print("[STEP 3/3] Select the THUMB ZONE (safe area inside the game for taps), then press ENTER.")
    tx, ty, tw, th = _select_box("Step 3/3: Select Thumb Zone (ENTER to confirm)", latest_roi["img"])
    cfg.thumb_zone = ThumbZoneConfig(
        left=cfg.roi.left + tx,
        top=cfg.roi.top + ty,
        width=tw,
        height=th,
    )

    cfg.save(output_path)
    print(f"[OK] Saved calibration to {output_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive isometric calibrator for TowerBot")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("config.json"),
        help="Output JSON config path (default: config.json)",
    )
    parser.add_argument(
        "--monitor",
        type=int,
        default=1,
        help="Monitor index for mss (default: 1 = primary monitor)",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Optional screenshot path for offline calibration",
    )
    args = parser.parse_args()
    run_calibration(output_path=args.output, monitor_index=args.monitor, image_path=args.image)


if __name__ == "__main__":
    main()
