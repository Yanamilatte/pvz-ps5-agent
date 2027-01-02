"""HUD parsing: sun/coins, seed slots, conveyor belt, wave bar and weather."""
from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any, NamedTuple

import cv2
import numpy as np

from .common import Rect, to_hsv, validate_frame
from .screen_classifier import ScreenClassifier


class Weather(str, Enum):
    SUNNY = "sunny"
    CLOUDY = "cloudy"
    UNKNOWN = "unknown"


class HudValues(NamedTuple):
    sun: int | None
    coins: int | None


class WaveInfo(NamedTuple):
    progress: float
    filled_px: int
    total_px: int


class SlotObservation(NamedTuple):
    identity: str
    brightness: float
    ready_brightness: float
    ratio: float | None


@dataclass(frozen=True)
class HudCalibration:
    """Pixel geometry and thresholds reserved for real-capture calibration."""

    sun_roi: Rect = Rect(20, 12, 150, 48)
    coin_roi: Rect = Rect(1090, 12, 170, 46)

    slot_origin: tuple[int, int] = (270, 14)
    slot_size: tuple[int, int] = (66, 86)
    slot_gap: int = 6
    slot_count: int = 10
    slot_inner_margin: int = 6
    slot_min_brightness: float = 18.0
    slot_ready_ratio: float = 0.92
    slot_identity_threshold: float = 0.90

    selected_border: int = 4
    selected_v_min: int = 185
    selected_white_s_max: int = 85
    selected_yellow_h_low: int = 16
    selected_yellow_h_high: int = 40
    selected_yellow_s_min: int = 105
    selected_min_score: float = 0.45

    conveyor_roi: Rect = Rect(270, 112, 700, 70)
    conveyor_bg_diff: int = 25
    conveyor_min_area: int = 250
    conveyor_icon_size: tuple[int, int] = (24, 24)

    wave_roi: Rect = Rect(920, 676, 300, 18)
    wave_v_threshold: int = 100

    weather_roi: Rect = Rect(1030, 90, 210, 120)
    cloud_saturation_max: int = 60
    cloud_value_min: int = 140
    cloud_ratio_threshold: float = 0.45
    sunny_min_saturation: float = 80.0
    sunny_min_value: float = 80.0

    def slot_rect(self, slot: int) -> Rect:
        """Return the pixel rectangle for a one-based seed slot."""
        if type(slot) is not int or not 1 <= slot <= self.slot_count:
            raise ValueError(f"slot must be in 1..{self.slot_count}, got {slot!r}")
        x = self.slot_origin[0] + (slot - 1) * (
            self.slot_size[0] + self.slot_gap
        )
        return Rect(x, self.slot_origin[1], self.slot_size[0], self.slot_size[1])


def replanted_hud_calibration(slot_count: int = 10) -> HudCalibration:
    """Return 1280x720 HUD geometry derived from Replanted v1.4.1461.0 4K UI prefabs.

    Key differences from legacy defaults:
    - ``sun_roi`` tightened to the cream number plate (22, 86, 58, 24).
    - ``coin_roi`` placed at bottom-left P_CoinBank (47, 676, 142, 37).
    - ``slot_origin``=(114, 21), ``slot_size``=(62, 86), ``slot_gap``=7 (pitch 69px).
    - ``wave_roi`` aligned to FlagMeter (1044, 684, 190, 29).
    """
    return HudCalibration(
        sun_roi=Rect(22, 86, 58, 24),
        coin_roi=Rect(47, 676, 142, 37),
        slot_origin=(114, 21),
        slot_size=(62, 86),
        slot_gap=7,
        slot_count=int(slot_count),
        wave_roi=Rect(1044, 684, 190, 29),
    )


def _normalise_vector(values: np.ndarray) -> np.ndarray:
    flat = values.astype(np.float32).ravel()
    flat = flat - float(flat.mean())
    norm = float(np.linalg.norm(flat))
    if norm <= 1e-6:
        return np.zeros_like(flat, dtype=np.float32)
    return flat / norm


def _icon_components(
    icon_bgr: np.ndarray,
) -> tuple[np.ndarray, tuple[np.ndarray, ...], tuple[float, ...]]:
    if not isinstance(icon_bgr, np.ndarray) or icon_bgr.ndim != 3 or icon_bgr.shape[2] != 3:
        raise ValueError("icon must be a non-empty BGR image")
    if icon_bgr.shape[0] < 4 or icon_bgr.shape[1] < 4:
        raise ValueError("icon must be at least 4x4 pixels")
    gray = cv2.cvtColor(icon_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    my, mx = max(1, int(h * 0.1)), max(1, int(w * 0.1))
    if h - 2 * my >= 4 and w - 2 * mx >= 4:
        # Ignore the slot frame/selection border around the icon interior.
        gray = gray[my : h - my, mx : w - mx]
    resized = cv2.resize(gray, (16, 16), interpolation=cv2.INTER_AREA)
    full = _normalise_vector(resized)
    strips = tuple(_normalise_vector(resized[i * 2 : (i + 1) * 2]) for i in range(8))
    strip_stds = tuple(
        float(resized[i * 2 : (i + 1) * 2].std()) for i in range(8)
    )
    return full, strips, strip_stds


@dataclass
class SlotRecord:
    identity: str
    fingerprint: np.ndarray
    strips: tuple[np.ndarray, ...]
    strip_stds: tuple[float, ...] = ()
    ready_brightness: float | None = None
    last_brightness: float | None = None


class SlotIdentityCache:
    """Recognise seed-packet icons and cache each identity's ready brightness.

    Fingerprints are zero-mean unit-norm 16x16 grayscale vectors.  Matching
    also checks four horizontal strips so a partial cooldown mask (which
    darkens one end of the packet) still identifies the underlying icon.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.90,
        max_entries: int = 256,
        min_strip_std: float = 6.0,
    ) -> None:
        if not 0.0 < similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be within (0, 1]")
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self.similarity_threshold = float(similarity_threshold)
        self.max_entries = int(max_entries)
        self.min_strip_std = float(min_strip_std)
        self._records: dict[str, SlotRecord] = {}
        self._next_id = 1

    def __len__(self) -> int:
        return len(self._records)

    def clear(self) -> None:
        self._records.clear()
        self._next_id = 1

    def get(self, identity: str) -> SlotRecord | None:
        return self._records.get(identity)

    def _similarity(
        self,
        full: np.ndarray,
        strips: tuple[np.ndarray, ...],
        strip_stds: tuple[float, ...],
        record: SlotRecord,
    ) -> float:
        scores = [float(np.dot(full, record.fingerprint))]
        for strip, std, ref, ref_std in zip(
            strips, strip_stds, record.strips, record.strip_stds
        ):
            # A nearly uniform strip (e.g. plain icon background) carries no
            # identity information after normalisation; ignore it.
            if std < self.min_strip_std or ref_std < self.min_strip_std:
                continue
            scores.append(float(np.dot(strip, ref)))
        return max(scores)

    def identify(self, icon_bgr: np.ndarray) -> str | None:
        full, strips, strip_stds = _icon_components(icon_bgr)
        best_id: str | None = None
        best_score = self.similarity_threshold
        for identity, record in self._records.items():
            score = self._similarity(full, strips, strip_stds, record)
            if score >= best_score:
                best_score = score
                best_id = identity
        return best_id

    def remember(
        self,
        icon_bgr: np.ndarray,
        *,
        ready_brightness: float | None = None,
        assume_ready: bool = True,
    ) -> str:
        full, strips, strip_stds = _icon_components(icon_bgr)
        for identity, record in self._records.items():
            if (
                self._similarity(full, strips, strip_stds, record)
                >= self.similarity_threshold
            ):
                if ready_brightness is not None and record.ready_brightness is None:
                    record.ready_brightness = float(ready_brightness)
                return identity
        identity = f"slot-{self._next_id}"
        self._next_id += 1
        ready = (
            float(ready_brightness)
            if ready_brightness is not None
            else None
        )
        self._records[identity] = SlotRecord(
            identity=identity,
            fingerprint=full,
            strips=strips,
            strip_stds=strip_stds,
            ready_brightness=ready,
            last_brightness=ready,
        )
        if len(self._records) > self.max_entries:
            oldest = next(iter(self._records))
            del self._records[oldest]
        return identity

    def observe(
        self,
        icon_bgr: np.ndarray,
        brightness: float,
        *,
        assume_ready: bool = True,
    ) -> SlotObservation:
        brightness = float(brightness)
        full, strips, strip_stds = _icon_components(icon_bgr)
        identity: str | None = None
        best_score = self.similarity_threshold
        for candidate, record in self._records.items():
            score = self._similarity(full, strips, strip_stds, record)
            if score >= best_score:
                best_score = score
                identity = candidate
        if identity is None:
            identity = f"slot-{self._next_id}"
            self._next_id += 1
            record = SlotRecord(
                identity=identity,
                fingerprint=full,
                strips=strips,
                strip_stds=strip_stds,
                ready_brightness=brightness if assume_ready else None,
                last_brightness=brightness,
            )
            self._records[identity] = record
            if len(self._records) > self.max_entries:
                oldest = next(iter(self._records))
                del self._records[oldest]
        else:
            record = self._records[identity]
            record.last_brightness = brightness
            if record.ready_brightness is None and assume_ready:
                record.ready_brightness = brightness
            elif (
                record.ready_brightness is not None
                and brightness > record.ready_brightness
                and brightness / max(record.ready_brightness, 1e-6) >= 0.98
            ):
                # Slight brightening while still ready: refresh the reference.
                record.ready_brightness = brightness
        assert record.ready_brightness is not None or not assume_ready
        if record.ready_brightness is None or record.ready_brightness <= 1e-6:
            ratio = None
            ready_ref = 0.0
        else:
            ready_ref = record.ready_brightness
            ratio = float(np.clip(brightness / ready_ref, 0.0, 1.0))
        return SlotObservation(identity, brightness, ready_ref, ratio)


@dataclass(frozen=True)
class ConveyorIcon:
    """Detected icon on the seed conveyor belt."""

    x: int
    y: int
    w: int
    h: int
    fingerprint: np.ndarray

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.w / 2.0, self.y + self.h / 2.0)

    @property
    def digest(self) -> str:
        quantised = np.round(self.fingerprint, 4).astype(np.float32)
        return hashlib.sha1(quantised.tobytes()).hexdigest()[:16]


def fingerprint24(icon_bgr: np.ndarray) -> np.ndarray:
    """Return a zero-mean unit-norm 24x24 grayscale fingerprint."""
    if not isinstance(icon_bgr, np.ndarray) or icon_bgr.ndim != 3 or icon_bgr.shape[2] != 3:
        raise ValueError("icon must be a non-empty BGR image")
    if icon_bgr.shape[0] < 1 or icon_bgr.shape[1] < 1:
        raise ValueError("icon must be non-empty")
    gray = cv2.cvtColor(icon_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (24, 24), interpolation=cv2.INTER_AREA)
    vector = _normalise_vector(resized)
    return vector.reshape(24, 24)


def _parse_counter(text: str) -> int | None:
    cleaned = re.sub(r"[\s,，]", "", text)
    match = re.search(r"\d+", cleaned)
    if not match:
        return None
    try:
        return int(match.group(0))
    except ValueError:
        return None


class HudParser:
    """Deterministic parser for HUD widgets and numeric counters."""

    def __init__(
        self,
        lang: str = "zh_CN",
        *,
        ocr_engine: Callable[[np.ndarray], Any] | None = None,
        calibration: HudCalibration | None = None,
        classifier: ScreenClassifier | None = None,
        slot_cache: SlotIdentityCache | None = None,
    ) -> None:
        self.lang = lang
        self.calibration = calibration or HudCalibration()
        self.classifier = classifier or ScreenClassifier(
            lang=lang, ocr_engine=ocr_engine
        )
        self.slot_cache = slot_cache if slot_cache is not None else SlotIdentityCache(
            similarity_threshold=self.calibration.slot_identity_threshold
        )
        # Convenient alias used by runtime integrations.
        self.cache = self.slot_cache

    # ------------------------------------------------------------------ OCR
    def _read_counter(
        self, frame: np.ndarray, roi: Rect, keywords: tuple[str, ...]
    ) -> int | None:
        validate_frame(frame)
        tokens = self.classifier.ocr(frame, roi)
        if not tokens:
            return None
        for token in tokens:
            lowered = token.text.lower()
            if any(
                kw.lower() in lowered if kw.isascii() else kw in token.text
                for kw in keywords
            ):
                value = _parse_counter(token.text)
                if value is not None:
                    return value
        for token in tokens:
            value = _parse_counter(token.text)
            if value is not None:
                return value
        return None

    def sun(self, frame: np.ndarray) -> int | None:
        """Read the sun counter, or ``None`` when OCR finds no number."""
        return self._read_counter(
            frame, self.calibration.sun_roi, ("阳光", "sun")
        )

    def coins(self, frame: np.ndarray) -> int | None:
        """Read the coin counter, or ``None`` when OCR finds no number."""
        return self._read_counter(
            frame,
            self.calibration.coin_roi,
            ("金币", "钱", "coin", "coins", "$"),
        )

    def hud_values(self, frame: np.ndarray) -> HudValues:
        return HudValues(sun=self.sun(frame), coins=self.coins(frame))

    # ----------------------------------------------------------- seed slots
    def _validate_slot(self, slot: int) -> None:
        if type(slot) is not int or not 1 <= slot <= self.calibration.slot_count:
            raise ValueError(
                f"slot must be in 1..{self.calibration.slot_count}, got {slot!r}"
            )

    def slot_rect(self, slot: int) -> Rect:
        self._validate_slot(slot)
        return self.calibration.slot_rect(slot)

    def _slot_icon(self, frame: np.ndarray, slot: int) -> np.ndarray:
        self._validate_slot(slot)
        rect = self.calibration.slot_rect(slot).clamp()
        margin = self.calibration.slot_inner_margin
        if 2 * margin < min(rect.w, rect.h):
            rect = rect.inset(margin, margin)
        return rect.crop(frame)

    def slot_brightness(self, frame: np.ndarray, slot: int) -> float:
        """Mean grayscale brightness of a slot's icon interior."""
        validate_frame(frame)
        icon = self._slot_icon(frame, slot)
        gray = cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY)
        return float(gray.mean())

    def slot_observation(
        self, frame: np.ndarray, slot: int
    ) -> SlotObservation | None:
        """Identify the icon and compare brightness against its ready cache."""
        validate_frame(frame)
        icon = self._slot_icon(frame, slot)
        brightness = float(cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY).mean())
        if brightness < self.calibration.slot_min_brightness:
            return None
        return self.slot_cache.observe(icon, brightness)

    def slot_identity(self, frame: np.ndarray, slot: int) -> str | None:
        obs = self.slot_observation(frame, slot)
        return None if obs is None else obs.identity

    def slot_ratio(self, frame: np.ndarray, slot: int) -> float | None:
        """Current/ready brightness ratio in ``[0, 1]`` (1.0 = ready)."""
        obs = self.slot_observation(frame, slot)
        return None if obs is None else obs.ratio

    def slot_cooldown(self, frame: np.ndarray, slot: int) -> float | None:
        """Cooldown progress: 0.0 ready, 1.0 fully dark."""
        ratio = self.slot_ratio(frame, slot)
        if ratio is None:
            return None
        return float(np.clip(1.0 - ratio, 0.0, 1.0))

    def slot_ready(self, frame: np.ndarray, slot: int) -> bool:
        ratio = self.slot_ratio(frame, slot)
        return ratio is not None and ratio >= self.calibration.slot_ready_ratio

    def selected_slot(self, frame: np.ndarray) -> int | None:
        """Return the one-based highlighted seed slot, or ``None``."""
        validate_frame(frame)
        cal = self.calibration
        hsv = to_hsv(frame)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        white = (v >= cal.selected_v_min) & (s <= cal.selected_white_s_max)
        yellow = (
            (h >= cal.selected_yellow_h_low)
            & (h <= cal.selected_yellow_h_high)
            & (s >= cal.selected_yellow_s_min)
            & (v >= cal.selected_v_min)
        )
        highlight = white | yellow
        best_slot: int | None = None
        best_score = cal.selected_min_score
        border = max(1, min(cal.selected_border, min(cal.slot_size) // 4))
        for slot in range(1, cal.slot_count + 1):
            rect = cal.slot_rect(slot).clamp()
            crop = highlight[rect.y : rect.y2, rect.x : rect.x2]
            if crop.size == 0:
                continue
            ring = np.ones(crop.shape, dtype=bool)
            ring[border:-border, border:-border] = False
            ring_area = int(ring.sum())
            if ring_area <= 0:
                continue
            score = float((crop & ring).sum()) / ring_area
            if score >= cal.selected_min_score and best_slot is not None:
                return None
            if score >= best_score:
                best_score = score
                best_slot = slot
        return best_slot

    # -------------------------------------------------------------- conveyor
    def conveyor_icons(self, frame: np.ndarray) -> tuple[ConveyorIcon, ...]:
        """Detect seed packets on the conveyor belt as 24x24 fingerprints."""
        validate_frame(frame)
        cal = self.calibration
        roi = cal.conveyor_roi.clamp()
        crop = roi.crop(frame)
        if crop.size == 0:
            return ()
        background = np.median(crop.reshape(-1, 3), axis=0)
        diff = np.max(
            np.abs(crop.astype(np.int16) - background.astype(np.int16)), axis=2
        )
        mask = (diff > cal.conveyor_bg_diff).astype(np.uint8) * 255
        if int(mask.sum()) == 0:
            return ()
        kernel3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        kernel5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel3)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel5)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        icons: list[ConveyorIcon] = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < 12 or h < 12:
                continue
            if w * h < cal.conveyor_min_area:
                continue
            aspect = w / float(h)
            if not 0.35 <= aspect <= 2.8:
                continue
            patch = crop[y : y + h, x : x + w]
            if patch.size == 0:
                continue
            fp = fingerprint24(patch)
            icons.append(
                ConveyorIcon(x=roi.x + x, y=roi.y + y, w=w, h=h, fingerprint=fp)
            )
        icons.sort(key=lambda icon: (icon.x, icon.y))
        return tuple(icons)

    def conveyor_fingerprints(self, frame: np.ndarray) -> tuple[np.ndarray, ...]:
        return tuple(icon.fingerprint for icon in self.conveyor_icons(frame))

    # ------------------------------------------------------- wave / weather
    def wave_info(self, frame: np.ndarray) -> WaveInfo | None:
        """Measure the horizontal fill fraction of the wave progress bar."""
        validate_frame(frame)
        roi = self.calibration.wave_roi.clamp()
        crop = roi.crop(frame)
        if crop.size == 0:
            return None
        v = to_hsv(crop)[:, :, 2].astype(np.float32)
        column_mean = v.mean(axis=0)
        bright = column_mean >= self.calibration.wave_v_threshold
        filled = int(bright.sum())
        total = int(bright.size)
        if filled == 0 or total == 0:
            return None
        return WaveInfo(progress=filled / total, filled_px=filled, total_px=total)

    def wave_progress(self, frame: np.ndarray) -> float | None:
        info = self.wave_info(frame)
        return None if info is None else info.progress

    def cloud_ratio(self, frame: np.ndarray) -> float:
        """Fraction of weather ROI pixels that look like grey/white cloud."""
        validate_frame(frame)
        cal = self.calibration
        roi = cal.weather_roi.clamp()
        hsv = to_hsv(roi.crop(frame))
        s, v = hsv[:, :, 1], hsv[:, :, 2]
        cloud = (s <= cal.cloud_saturation_max) & (v >= cal.cloud_value_min)
        return float(cloud.mean())

    def weather(self, frame: np.ndarray) -> Weather:
        """Classify Cloudy Day weather from the calibrated sky ROI."""
        validate_frame(frame)
        cal = self.calibration
        roi = cal.weather_roi.clamp()
        hsv = to_hsv(roi.crop(frame))
        s, v = hsv[:, :, 1], hsv[:, :, 2]
        cloud = (s <= cal.cloud_saturation_max) & (v >= cal.cloud_value_min)
        ratio = float(cloud.mean())
        if ratio >= cal.cloud_ratio_threshold:
            return Weather.CLOUDY
        if (
            float(s.mean()) >= cal.sunny_min_saturation
            and float(v.mean()) >= cal.sunny_min_value
        ):
            return Weather.SUNNY
        return Weather.UNKNOWN

    def is_cloudy(self, frame: np.ndarray) -> bool:
        return self.weather(frame) is Weather.CLOUDY
