"""共用工具：亂數、字型搜尋、設定覆寫。"""

from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import ImageFont


def make_rng(seed: int, index: int) -> np.random.Generator:
    """每一題用 (seed, index) 產生獨立亂數，確保第 i 題不論總題數多少都相同，可完全重現。"""
    return np.random.default_rng([seed, index])


def rand_range(rng: np.random.Generator, value: Any) -> float:
    """value 若為 (lo, hi) 則在範圍內均勻取值，否則直接回傳。"""
    if isinstance(value, (tuple, list)):
        lo, hi = value
        return float(rng.uniform(lo, hi))
    return float(value)


def rand_int_range(rng: np.random.Generator, value: Any) -> int:
    if isinstance(value, (tuple, list)):
        lo, hi = value
        return int(rng.integers(lo, hi + 1))
    return int(value)


def random_color(rng: np.random.Generator, lo: int = 0, hi: int = 255) -> tuple[int, int, int]:
    return tuple(int(c) for c in rng.integers(lo, hi + 1, size=3))  # type: ignore[return-value]


# ---------------------------------------------------------------- fonts

_SYSTEM_FONT_DIRS = [
    "/usr/share/fonts",
    "/usr/local/share/fonts",
    "~/.fonts",
    "~/.local/share/fonts",
    "/Library/Fonts",
    "/System/Library/Fonts",
    "~/Library/Fonts",
    "C:/Windows/Fonts",
]

# 偏好的字型（多數系統都有其中幾個）；找不到時會改用系統上任何 ttf/otf
_PREFERRED = [
    "DejaVuSans", "DejaVuSerif", "DejaVuSansMono", "FreeSans", "FreeSerif", "FreeMono",
    "LiberationSans", "LiberationSerif", "LiberationMono",
    "arial", "Arial", "times", "Times", "cour", "Courier", "verdana", "Verdana",
    "georgia", "Georgia", "consola", "Helvetica",
]


def find_fonts(font_dir: str | os.PathLike | None = None, limit: int = 12) -> list[Path]:
    """回傳可用字型清單。

    指定 font_dir 時只使用該資料夾內的 .ttf/.otf（建議做法：研究用固定字型，結果才可重現）。
    否則搜尋系統字型資料夾，優先挑常見的拉丁字型。
    """
    exts = {".ttf", ".otf"}
    if font_dir is not None:
        files = sorted(p for p in Path(font_dir).expanduser().rglob("*") if p.suffix.lower() in exts)
        if not files:
            raise FileNotFoundError(f"在 {font_dir} 找不到 .ttf/.otf 字型")
        return files

    found: list[Path] = []
    for d in _SYSTEM_FONT_DIRS:
        p = Path(d).expanduser()
        if p.is_dir():
            found.extend(q for q in p.rglob("*") if q.suffix.lower() in exts)
    found = sorted(set(found))

    preferred = [f for name in _PREFERRED for f in found if f.stem == name]
    seen: set[Path] = set()
    result = [f for f in preferred if not (f in seen or seen.add(f))]
    if len(result) < 3:
        # 排除符號、表情與 CJK 字型，避免出現無法顯示的字元
        bad = ("emoji", "symbol", "cjk", "noto", "wingding", "webdings", "math", "icon")
        result += [f for f in found if f not in seen and not any(b in f.stem.lower() for b in bad)]
    return result[:limit]


def load_font(path: Path | None, size: int) -> ImageFont.FreeTypeFont:
    if path is None:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    return ImageFont.truetype(str(path), size=size)


# ---------------------------------------------------------------- config overrides

def apply_overrides(config: Any, overrides: list[str] | None) -> Any:
    """以 "key=value" 字串覆寫 dataclass 設定，例如 noise_lines=5、font_size=30,40。"""
    if not overrides:
        return config
    fields = {f.name: f for f in dataclasses.fields(config)}
    changes: dict[str, Any] = {}
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"覆寫格式應為 key=value：{item}")
        key, raw = item.split("=", 1)
        key = key.strip()
        if key not in fields:
            raise KeyError(f"未知參數 {key}；可用參數：{', '.join(fields)}")
        current = getattr(config, key)
        changes[key] = _parse_like(raw.strip(), current)
    return dataclasses.replace(config, **changes)


def _parse_like(raw: str, current: Any) -> Any:
    if isinstance(current, bool):
        return raw.lower() in ("1", "true", "yes", "y")
    if isinstance(current, (tuple, list)):
        parts = [p for p in raw.split(",") if p]
        sample = current[0] if current else 0.0
        caster = int if isinstance(sample, int) and not isinstance(sample, bool) else float
        return tuple(caster(p) for p in parts) if len(parts) > 1 else caster(parts[0])
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if current is None:
        try:
            return float(raw)
        except ValueError:
            return raw
    return raw


def warn(msg: str) -> None:
    print(f"[synthcaptcha] {msg}", file=sys.stderr)
