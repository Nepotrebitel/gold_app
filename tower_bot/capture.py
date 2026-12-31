from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import mss
import numpy as np

from .config import ROIConfig


@dataclass(slots=True)
class CapturedFrame:
    image_bgr: np.ndarray
    timestamp: float


class ScreenCapture:
    """High-FPS ROI screen capture backed by mss."""

    def __init__(self, roi: ROIConfig) -> None:
        mss_cls = getattr(mss, "MSS", mss.mss)
        self._sct = mss_cls()
        self._monitor = {
            "left": int(roi.left),
            "top": int(roi.top),
            "width": int(roi.width),
            "height": int(roi.height),
        }
        self._frame_times: deque[float] = deque(maxlen=60)

    @property
    def monitor(self) -> dict[str, int]:
        return dict(self._monitor)

    def grab(self) -> CapturedFrame:
        """Capture the configured ROI as a contiguous BGR numpy array."""
        raw = self._sct.grab(self._monitor)
        ts = time.perf_counter()
        # mss returns BGRA; slicing [:, :, :3] gives BGR without a full cvtColor copy
        arr = np.asarray(raw, dtype=np.uint8)[:, :, :3]
        self._frame_times.append(ts)
        return CapturedFrame(image_bgr=arr, timestamp=ts)

    def grab_full_monitor(self, monitor_index: int = 1) -> tuple[np.ndarray, dict[str, int]]:
        """Capture a full display (used by the interactive calibrator)."""
        mon = self._sct.monitors[monitor_index]
        raw = self._sct.grab(mon)
        arr = np.ascontiguousarray(np.asarray(raw, dtype=np.uint8)[:, :, :3])
        return arr, dict(mon)

    @property
    def fps(self) -> float:
        if len(self._frame_times) < 2:
            return 0.0
        dt = self._frame_times[-1] - self._frame_times[0]
        if dt <= 0:
            return 0.0
        return (len(self._frame_times) - 1) / dt

    def close(self) -> None:
        self._sct.close()

    def __enter__(self) -> "ScreenCapture":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
