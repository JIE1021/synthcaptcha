"""共用工具：亂數、字型搜尋、設定覆寫。"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFont


def make_rng(seed: int, index: int, stream: int = 0) -> np.random.Generator:
    """每一題用 (seed, stream, index) 產生獨立亂數，第 i 題不受總題數影響，可完全重現。"""
    return np.random.default_rng([seed, stream, index])


def config_stream(kind: str, config: Any) -> int:
    """由題型與難度參數算出亂數流編號。

    不同難度即使用同一個 seed，也會得到互不相關的題目；否則 easy 與 hard 的答案會重疊，
    汙染「已知組／未知組」這類實驗。數字一律視為浮點數，讓 noise=8 與 noise=8.0 等價。
    """
    def norm(v: Any) -> Any:
        if isinstance(v, (tuple, list)):
            return [norm(x) for x in v]
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v

    values = {k: norm(v) for k, v in dataclasses.asdict(config).items() if k != "image_dir"}
    return zlib.crc32(json.dumps([kind, values], sort_keys=True).encode())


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


def rotate_exact(img: Image.Image, angle: float, expand: bool = False, fill: int = 0) -> Image.Image:
    """逆時針旋轉 angle 度（雙三次內插），支援 L 與 RGB。

    不用 Pillow 的 rotate：它以浮點數計算後直接捨去小數，在不同 CPU（如 Apple 晶片）上
    會差 1 個色階。這裡全程使用整數定點運算，每台電腦結果相同。
    """
    src = np.asarray(img, dtype=np.int64)
    src = src.reshape(img.height, img.width, -1)
    h, w = src.shape[:2]
    cos = round(math.cos(math.radians(angle)) * 65536)
    sin = round(math.sin(math.radians(angle)) * 65536)
    out_w, out_h = w, h
    if expand:
        out_w = (w * abs(cos) + h * abs(sin) + 65535) >> 16
        out_h = (w * abs(sin) + h * abs(cos) + 65535) >> 16

    # 以影像中心為原點，單位為半像素，避免出現 0.5
    dx = 2 * np.arange(out_w, dtype=np.int64)[None, :] + 1 - out_w
    dy = 2 * np.arange(out_h, dtype=np.int64)[:, None] + 1 - out_h
    px = ((cos * dx - sin * dy) >> 1) + (w - 1) * 32768  # 來源座標，16 位元小數
    py = ((sin * dx + cos * dy) >> 1) + (h - 1) * 32768

    def taps(pos):
        t = (pos >> 8) & 255
        t2, t3 = t * t, t * t * t
        weights = (  # Catmull-Rom，總和為 2**25
            -t3 + 512 * t2 - 65536 * t,
            3 * t3 - 1280 * t2 + 2 * 256 ** 3,
            -3 * t3 + 1024 * t2 + 65536 * t,
            t3 - 256 * t2,
        )
        return [((pos >> 16) + k - 1, wt) for k, wt in enumerate(weights)]

    total = np.zeros((out_h, out_w, src.shape[2]), dtype=np.int64)
    x_taps = taps(px)
    for iy, wy in taps(py):
        rows = np.clip(iy, 0, h - 1)
        for ix, wx in x_taps:
            total += src[rows, np.clip(ix, 0, w - 1)] * (wx * wy)[..., None]
    out = np.clip((total + (1 << 49)) >> 50, 0, 255)
    inside = (px >= -32768) & (px < w * 65536 - 32768) & (py >= -32768) & (py < h * 65536 - 32768)
    out[~inside] = fill
    return Image.fromarray(out.astype(np.uint8).squeeze(), img.mode)


# ---------------------------------------------------------------- fonts

BUNDLED_FONT_DIR = Path(__file__).parent / "fonts"


def find_fonts(font_dir: str | os.PathLike | None = None) -> list[Path]:
    """回傳字型清單。預設使用隨套件附上的固定字型，不讀取系統字型，因此每台電腦結果一致。

    依檔名排序（而非完整路徑），清單順序不受資料夾位置或作業系統影響。
    """
    root = Path(font_dir).expanduser() if font_dir is not None else BUNDLED_FONT_DIR
    files = [p for p in root.rglob("*") if p.suffix.lower() in {".ttf", ".otf"}]
    if not files:
        raise FileNotFoundError(f"在 {root} 找不到 .ttf/.otf 字型")
    return sorted(files, key=lambda p: (p.name, p.as_posix()))


def load_font(path: Path | None, size: int) -> ImageFont.FreeTypeFont:
    if path is None:
        return ImageFont.load_default(size=size)  # 只用於預覽圖的說明文字
    # 固定用 BASIC 排版：RAQM 是否存在因電腦而異，會影響字元位置
    return ImageFont.truetype(str(path), size=size, layout_engine=ImageFont.Layout.BASIC)


def pixel_sha256(img: Image.Image) -> str:
    """對像素內容（非檔案位元組）取雜湊，不受 PNG 壓縮方式或存檔時間影響。"""
    rgb = img.convert("RGB")
    return hashlib.sha256(f"{rgb.width}x{rgb.height}:".encode() + rgb.tobytes()).hexdigest()


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
        if fields[key].type == "float":  # 型別以宣告為準：預設值可能寫成整數（如 noise=8）
            current = float(current)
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
