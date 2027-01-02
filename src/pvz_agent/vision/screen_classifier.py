"""OCR driven game-screen classification.

The PS5 build defaults to Simplified Chinese UI.  ``ScreenClassifier`` reads
text with RapidOCR (lazily instantiated, models are bundled with
``rapidocr-onnxruntime``), matches language specific keyword tables and falls
back to English keywords when the primary language yields no match.  Tests and
runtime callers may inject any OCR callable returning RapidOCR-like results.
"""
from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from enum import Enum
from typing import Any, NamedTuple

import numpy as np

from .common import Rect, validate_frame


class Screen(str, Enum):
    """Recognised top-level UI states."""

    MAIN_MENU = "main_menu"
    LEVEL_SELECT = "level_select"
    SEED_SELECT = "seed_select"
    LAWN = "lawn"
    PAUSE = "pause"
    SHOP = "shop"
    GAME_OVER = "game_over"
    VICTORY = "victory"
    UNKNOWN = "unknown"


class OcrToken(NamedTuple):
    text: str
    score: float
    box: Any = None


class RapidOcrEngine:
    """Small lazy wrapper around ``rapidocr_onnxruntime.RapidOCR``."""

    def __init__(self, **kwargs: Any) -> None:
        self._kwargs = dict(kwargs)
        self._engine: Any = None

    def _get(self) -> Any:
        if self._engine is None:
            from rapidocr_onnxruntime import RapidOCR

            self._engine = RapidOCR(**self._kwargs)
        return self._engine

    def __call__(self, image: np.ndarray) -> Any:
        result = self._get()(image)
        if isinstance(result, tuple) and len(result) == 2:
            # RapidOCR returns (detections, elapsed_times).
            return result[0]
        return result


# Screen priority is significant: overlays (pause/game over/victory) and modal
# menus must win over the HUD/lawn keywords underneath them.
SCREEN_PRIORITY: tuple[Screen, ...] = (
    Screen.GAME_OVER,
    Screen.VICTORY,
    Screen.PAUSE,
    Screen.SEED_SELECT,
    Screen.SHOP,
    Screen.LEVEL_SELECT,
    Screen.MAIN_MENU,
    Screen.LAWN,
)


SCREEN_KEYWORDS: dict[str, dict[Screen, tuple[str, ...]]] = {
    "zh_CN": {
        Screen.GAME_OVER: (
            "游戏结束",
            "僵尸吃掉了你的脑子",
            "再来一次",
            "你输了",
        ),
        Screen.VICTORY: (
            "关卡完成",
            "冒险模式完成",
            "你赢了",
            "获得新植物",
            "胜利",
            "完美通关",
        ),
        Screen.PAUSE: (
            "继续游戏",
            "返回游戏",
            "游戏暂停",
            "重新开始",
            "重玩本关",
            "返回主菜单",
            "暂停",
            "退出关卡",
        ),
        Screen.SEED_SELECT: (
            "选择你的植物",
            "选择你的植物吧",
            "选择植物",
            "躁起来吧",
            "开始战斗",
            "一起摇滚",
            "已选植物",
            "确认选择",
        ),
        Screen.SHOP: (
            "商店",
            "购买",
            "出售",
            "花肥",
            "智慧树肥料",
            "疯狂戴夫",
        ),
        Screen.LEVEL_SELECT: (
            "选择关卡",
            "关卡选择",
            "第1关",
            "第2关",
        ),
        Screen.MAIN_MENU: (
            "开始冒险",
            "冒险模式",
            "迷你游戏",
            "解谜模式",
            "生存模式",
            "禅境花园",
            "图鉴",
            "选项",
            "主菜单",
        ),
        Screen.LAWN: (
            "阳光",
            "金币",
            "波僵尸",
            "一大波僵尸",
            "最后一波",
            "第1波",
            "乌云正在聚集",
            "乌云正逐渐消散",
        ),
    },
    "en_US": {
        Screen.GAME_OVER: (
            "GAME OVER",
            "THE ZOMBIES ATE YOUR BRAINS",
            "TRY AGAIN",
            "YOU LOSE",
        ),
        Screen.VICTORY: (
            "LEVEL COMPLETE",
            "ADVENTURE COMPLETE",
            "YOU WIN",
            "YOU GOT A NEW PLANT",
            "VICTORY",
            "PERFECT",
        ),
        Screen.PAUSE: (
            "RESUME",
            "BACK TO GAME",
            "GAME PAUSED",
            "RESTART LEVEL",
            "MAIN MENU",
            "PAUSED",
            "QUIT LEVEL",
        ),
        Screen.SEED_SELECT: (
            "CHOOSE YOUR SEEDS",
            "CHOOSE YOUR PLANTS",
            "LET'S ROCK",
            "SELECTED PLANTS",
            "START BATTLE",
        ),
        Screen.SHOP: (
            "SHOP",
            "BUY",
            "SELL",
            "FERTILIZER",
            "TREE FOOD",
            "CRAZY DAVE",
        ),
        Screen.LEVEL_SELECT: (
            "SELECT LEVEL",
            "LEVEL SELECT",
        ),
        Screen.MAIN_MENU: (
            "ADVENTURE",
            "MINI-GAMES",
            "MINIGAMES",
            "PUZZLE",
            "SURVIVAL",
            "ZEN GARDEN",
            "ALMANAC",
            "OPTIONS",
            "MAIN MENU",
        ),
        Screen.LAWN: (
            "SUN",
            "COINS",
            "WAVE",
            "FINAL WAVE",
            "HUGE WAVE",
        ),
    },
}


def normalize_ocr_result(
    raw: Any, min_confidence: float = 0.5
) -> list[OcrToken]:
    """Normalise common OCR result shapes into :class:`OcrToken` objects.

    Supported inputs include RapidOCR's ``[(box, text, score), ...]`` (with or
    without the trailing ``elapsed`` tuple), dict records, plain strings, and
    ``None``.
    """
    if raw is None:
        return []
    if isinstance(raw, tuple) and len(raw) == 2:
        first, second = raw
        if (
            (first is None or isinstance(first, (list, tuple)))
            and isinstance(second, (list, tuple))
            and all(isinstance(v, (int, float)) for v in second)
        ):
            raw = first
    if raw is None:
        return []
    if isinstance(raw, (str, dict)):
        items: Iterable[Any] = [raw]
    elif isinstance(raw, np.ndarray):
        items = raw.tolist()
    elif isinstance(raw, (list, tuple)):
        items = raw
    else:
        raise TypeError(f"unsupported OCR result type: {type(raw).__name__}")

    tokens: list[OcrToken] = []
    for item in items:
        text: Any = None
        score: Any = 1.0
        box: Any = None
        if isinstance(item, str):
            text = item
        elif isinstance(item, Mapping):
            text = item.get("text", item.get("txt", item.get("transcription")))
            score = item.get("score", item.get("confidence", 1.0))
            box = item.get("box", item.get("points"))
        elif isinstance(item, (list, tuple)):
            if len(item) >= 3 and isinstance(item[1], str):
                box, text, score = item[0], item[1], item[2]
            elif len(item) == 2 and isinstance(item[0], str):
                text, score = item[0], item[1]
            elif len(item) == 1 and isinstance(item[0], str):
                text = item[0]
        if not isinstance(text, str):
            continue
        text = text.strip()
        if not text:
            continue
        try:
            score_f = float(score)
        except (TypeError, ValueError):
            score_f = 0.0
        if score_f < min_confidence:
            continue
        tokens.append(OcrToken(text=text, score=score_f, box=box))
    return tokens


def _is_ascii_keyword(keyword: str) -> bool:
    return all(ord(ch) < 128 for ch in keyword)


def _keyword_matches(text: str, keyword: str) -> bool:
    """Match ASCII keywords on word boundaries and CJK keywords by substring."""
    if not keyword:
        return False
    if _is_ascii_keyword(keyword):
        pattern = (
            r"(?<![A-Za-z0-9])"
            + re.escape(keyword)
            + r"(?![A-Za-z0-9])"
        )
        return re.search(pattern, text, flags=re.IGNORECASE) is not None
    return keyword in text


class ScreenClassifier:
    """Classify a BGR frame into a :class:`Screen` using OCR keywords."""

    SUPPORTED_LANGS = ("zh_CN", "en_US")

    def __init__(
        self,
        lang: str = "zh_CN",
        *,
        ocr_engine: Callable[[np.ndarray], Any] | None = None,
        min_confidence: float = 0.5,
        ocr_kwargs: Mapping[str, Any] | None = None,
        keyword_overrides: Mapping[
            str, Mapping[Screen | str, Iterable[str]]
        ]
        | None = None,
    ) -> None:
        if lang not in self.SUPPORTED_LANGS:
            raise ValueError(
                f"unsupported lang {lang!r}; expected one of {self.SUPPORTED_LANGS}"
            )
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be within [0, 1]")
        self.lang = lang
        self.fallback_lang = "en_US" if lang == "zh_CN" else "zh_CN"
        self.min_confidence = float(min_confidence)
        self._ocr_kwargs = dict(ocr_kwargs or {})
        self._engine: Callable[[np.ndarray], Any] | None = ocr_engine
        self._rapid_engine: RapidOcrEngine | None = None

        # Copy keyword tables so overrides never mutate module-level defaults.
        self._keywords: dict[str, dict[Screen, tuple[str, ...]]] = {
            language: {
                screen: tuple(words) for screen, words in screens.items()
            }
            for language, screens in SCREEN_KEYWORDS.items()
        }
        if keyword_overrides:
            for language, screens in keyword_overrides.items():
                if language not in self._keywords:
                    raise ValueError(f"unknown language in overrides: {language!r}")
                for screen_key, words in screens.items():
                    screen = (
                        screen_key
                        if isinstance(screen_key, Screen)
                        else Screen(screen_key)
                    )
                    existing = self._keywords[language].get(screen, ())
                    self._keywords[language][screen] = existing + tuple(words)

    def _get_engine(self) -> Callable[[np.ndarray], Any]:
        if self._engine is not None:
            return self._engine
        if self._rapid_engine is None:
            self._rapid_engine = RapidOcrEngine(**self._ocr_kwargs)
        return self._rapid_engine

    def set_ocr_engine(self, engine: Callable[[np.ndarray], Any] | None) -> None:
        """Replace the OCR callable (``None`` restores lazy RapidOCR)."""
        self._engine = engine
        self._rapid_engine = None

    def ocr(
        self,
        frame: np.ndarray,
        roi: Rect | None = None,
        *,
        min_confidence: float | None = None,
    ) -> list[OcrToken]:
        """Run OCR on the frame (or an ROI) and return normalised tokens."""
        validate_frame(frame)
        image = roi.clamp().crop(frame) if roi is not None else frame
        raw = self._get_engine()(image)
        threshold = (
            self.min_confidence if min_confidence is None else min_confidence
        )
        return normalize_ocr_result(raw, threshold)

    def ocr_text(self, frame: np.ndarray, roi: Rect | None = None) -> str:
        """Return all recognised text joined by single spaces."""
        return " ".join(token.text for token in self.ocr(frame, roi))

    def classify_text(self, text: str, *, lang: str | None = None) -> Screen:
        """Classify already-recognised text (useful for replay/unit tests)."""
        primary = lang or self.lang
        if primary not in self.SUPPORTED_LANGS:
            raise ValueError(
                f"unsupported lang {primary!r}; expected one of {self.SUPPORTED_LANGS}"
            )
        secondary = "en_US" if primary == "zh_CN" else "zh_CN"
        for language in (primary, secondary):
            table = self._keywords[language]
            for screen in SCREEN_PRIORITY:
                for keyword in table.get(screen, ()):
                    if _keyword_matches(text, keyword):
                        return screen
        return Screen.UNKNOWN

    def classify(self, frame: np.ndarray, *, lang: str | None = None) -> Screen:
        """Run OCR on *frame* and return the classified :class:`Screen`."""
        validate_frame(frame)
        tokens = self.ocr(frame)
        text = " ".join(token.text for token in tokens)
        return self.classify_text(text, lang=lang)

    def classify_detail(
        self, frame: np.ndarray, *, lang: str | None = None
    ) -> tuple[Screen, str]:
        validate_frame(frame)
        tokens = self.ocr(frame)
        text = " ".join(token.text for token in tokens)
        return self.classify_text(text, lang=lang), text

    def is_lawn(self, frame: np.ndarray) -> bool:
        return self.classify(frame) is Screen.LAWN
