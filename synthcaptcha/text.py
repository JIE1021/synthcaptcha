"""文字類驗證碼：扭曲字元、多字型、干擾線與雜點，所有難度參數皆可調整。"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .common import load_font, rand_int_range, rand_range, random_color, rotate_exact

# 去除易混淆字元（0/O、1/I），避免人類也答不出來
DEFAULT_CHARSET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


@dataclass
class TextCaptchaConfig:
    width: int = 200
    height: int = 70
    length: tuple[int, int] = (4, 6)          # 字元數範圍
    charset: str = DEFAULT_CHARSET
    case_sensitive: bool = False
    font_size: tuple[int, int] = (36, 46)     # 每個字元的字級範圍
    fonts_per_captcha: int = 1                # 同一題混用幾種字型
    char_rotation: float = 10.0               # 每個字元最大旋轉角度（度）
    char_overlap: float = 0.0                 # 字元重疊比例，0 = 不重疊，0.3 = 重疊 30%
    baseline_jitter: float = 0.05             # 字元上下位移，佔圖高比例
    warp_amplitude: float = 0.0               # 正弦扭曲振幅（像素）
    warp_period: tuple[float, float] = (60.0, 120.0)  # 正弦扭曲週期（像素）
    noise_lines: int = 0                      # 干擾曲線數量
    line_width: tuple[int, int] = (1, 3)
    lines_use_text_color: bool = False        # 干擾線與文字同色（更難以顏色分離）
    noise_dots: int = 0                       # 雜點數量
    background: str = "plain"                 # plain / gradient / noise
    text_contrast: float = 1.0                # 1 = 高對比，越低文字顏色越接近背景
    blur: float = 0.0                         # 高斯模糊半徑


PRESETS: dict[str, TextCaptchaConfig] = {
    "easy": TextCaptchaConfig(
        length=(4, 4), char_rotation=5, baseline_jitter=0.02,
        noise_lines=0, noise_dots=0, background="plain",
    ),
    "medium": TextCaptchaConfig(
        length=(5, 6), fonts_per_captcha=2, char_rotation=20, char_overlap=0.1,
        baseline_jitter=0.08, warp_amplitude=3, noise_lines=2, noise_dots=150,
        background="gradient", text_contrast=0.8,
    ),
    "hard": TextCaptchaConfig(
        length=(6, 7), fonts_per_captcha=3, char_rotation=30, char_overlap=0.15,
        baseline_jitter=0.1, warp_amplitude=5, noise_lines=4, lines_use_text_color=True,
        noise_dots=350, background="noise", text_contrast=0.75, blur=0.4,
    ),
}


def generate_text_captcha(
    rng: np.random.Generator,
    config: TextCaptchaConfig,
    fonts: list[Path],
) -> tuple[Image.Image, str, dict]:
    """產生一題文字驗證碼。

    回傳 (圖片, 答案, 中繼資料)。答案在 case_sensitive=False 時一律為大寫。
    """
    c = config
    length = rand_int_range(rng, c.length)
    answer = "".join(rng.choice(list(c.charset), size=length))
    if not c.case_sensitive:
        answer = answer.upper()

    n_fonts = max(1, min(c.fonts_per_captcha, len(fonts)))
    chosen_fonts = [fonts[i] for i in rng.choice(len(fonts), size=n_fonts, replace=False)]

    bg, bg_mean = _background(rng, c)
    text_color = _text_color(rng, bg_mean, c.text_contrast)

    # 1) 每個字元畫在獨立透明圖層上並旋轉，再依序排列
    tiles: list[Image.Image] = []
    for ch in answer:
        font_path = chosen_fonts[int(rng.integers(len(chosen_fonts)))]
        font = load_font(font_path, rand_int_range(rng, c.font_size))
        tiles.append(_char_tile(ch, font, text_color, rng.uniform(-c.char_rotation, c.char_rotation)))

    text_layer = _layout(rng, tiles, c)

    # 2) 縮放置入目標尺寸
    text_layer = _fit(text_layer, c.width, c.height, margin=6)

    # 3) 正弦扭曲
    if c.warp_amplitude > 0:
        text_layer = _warp(rng, text_layer, c.warp_amplitude, rand_range(rng, c.warp_period))

    img = bg.copy()
    img.paste(text_layer, (0, 0), text_layer)

    draw = ImageDraw.Draw(img)
    for _ in range(c.noise_lines):
        color = text_color if c.lines_use_text_color else random_color(rng, 40, 200)
        _random_curve(rng, draw, c.width, c.height, color, rand_int_range(rng, c.line_width))
    for _ in range(c.noise_dots):
        x, y = int(rng.integers(c.width)), int(rng.integers(c.height))
        draw.point((x, y), fill=random_color(rng))

    if c.blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(c.blur))

    meta = {
        "length": length,
        "fonts": [p.name for p in chosen_fonts],
        "case_sensitive": c.case_sensitive,
    }
    return img, answer, meta


def check_text(answer: str, prediction: str, case_sensitive: bool = False) -> bool:
    """比對答案：忽略前後空白與中間空白；預設不分大小寫。"""
    a = "".join(answer.split())
    p = "".join(str(prediction).split())
    if not case_sensitive:
        a, p = a.upper(), p.upper()
    return a == p


def config_dict(config: TextCaptchaConfig) -> dict:
    return asdict(config)


# ---------------------------------------------------------------- internals

def _background(rng, c: TextCaptchaConfig) -> tuple[Image.Image, float]:
    w, h = c.width, c.height
    base = np.array(random_color(rng, 200, 255), dtype=np.float32)
    if c.background == "plain":
        arr = np.broadcast_to(base, (h, w, 3)).copy()
    elif c.background == "gradient":
        other = np.array(random_color(rng, 170, 255), dtype=np.float32)
        t = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
        arr = np.broadcast_to(base * (1 - t) + other * t, (h, w, 3)).copy()
    elif c.background == "noise":
        # 低頻色塊雜訊：先產生小圖再放大，形成不規則斑塊
        small = rng.uniform(120, 255, size=(max(2, h // 8), max(2, w // 8), 3)).astype(np.uint8)
        arr = np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC), dtype=np.float32)
        arr += rng.normal(0, 12, size=arr.shape)
    else:
        raise ValueError(f"未知背景類型 {c.background}（可用 plain/gradient/noise）")
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB"), float(arr.mean())


def _text_color(rng, bg_mean: float, contrast: float) -> tuple[int, int, int]:
    contrast = float(np.clip(contrast, 0.05, 1.0))
    # contrast=1 時文字亮度約 0~60；越低越接近背景亮度
    target = bg_mean - contrast * (bg_mean - 30)
    jitter = rng.integers(-25, 26, size=3)
    return tuple(int(np.clip(target + j, 0, 255)) for j in jitter)  # type: ignore[return-value]


def _char_tile(ch: str, font, color, angle: float) -> Image.Image:
    left, top, right, bottom = font.getbbox(ch)
    w, h = right - left + 8, bottom - top + 8
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).text((4 - left, 4 - top), ch, font=font, fill=255)
    mask = rotate_exact(mask, angle, expand=True)
    tile = Image.new("RGBA", mask.size, (*color, 0))
    tile.putalpha(mask)
    return tile


def _layout(rng, tiles: list[Image.Image], c: TextCaptchaConfig) -> Image.Image:
    max_h = max(t.height for t in tiles)
    canvas_h = int(max_h * (1 + 2 * c.baseline_jitter) + max_h * 0.2)
    canvas_w = sum(t.width for t in tiles) + 20
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    x = 10
    for t in tiles:
        dy = int(rng.uniform(-c.baseline_jitter, c.baseline_jitter) * canvas_h)
        y = (canvas_h - t.height) // 2 + dy
        canvas.alpha_composite(t, (x, max(0, min(canvas_h - t.height, y))))
        x += int(t.width * (1 - c.char_overlap))
    bbox = canvas.getbbox()
    return canvas.crop(bbox) if bbox else canvas


def _fit(layer: Image.Image, width: int, height: int, margin: int) -> Image.Image:
    scale = min((width - 2 * margin) / layer.width, (height - 2 * margin) / layer.height, 1.0)
    if scale < 1.0:
        layer = layer.resize((max(1, int(layer.width * scale)), max(1, int(layer.height * scale))), Image.LANCZOS)
    out = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    out.alpha_composite(layer, ((width - layer.width) // 2, (height - layer.height) // 2))
    return out


def _warp(rng, layer: Image.Image, amplitude: float, period: float) -> Image.Image:
    """以兩個方向的正弦位移扭曲文字圖層（最近鄰取樣以保留透明度）。"""
    arr = np.asarray(layer)
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    phase_x, phase_y = rng.uniform(0, 2 * math.pi, size=2)
    src_y = yy + amplitude * np.sin(2 * math.pi * xx / period + phase_x)
    src_x = xx + amplitude * 0.5 * np.sin(2 * math.pi * yy / (period * 0.5) + phase_y)
    src_y = np.clip(np.rint(src_y), 0, h - 1).astype(int)
    src_x = np.clip(np.rint(src_x), 0, w - 1).astype(int)
    return Image.fromarray(arr[src_y, src_x], "RGBA")


def _random_curve(rng, draw: ImageDraw.ImageDraw, w: int, h: int, color, width: int) -> None:
    """三次貝茲曲線，從左側穿越到右側。"""
    p0 = (rng.uniform(0, w * 0.2), rng.uniform(0, h))
    p3 = (rng.uniform(w * 0.8, w), rng.uniform(0, h))
    p1 = (rng.uniform(0, w), rng.uniform(-h * 0.5, h * 1.5))
    p2 = (rng.uniform(0, w), rng.uniform(-h * 0.5, h * 1.5))
    pts = []
    for t in np.linspace(0, 1, 40):
        x = (1 - t) ** 3 * p0[0] + 3 * (1 - t) ** 2 * t * p1[0] + 3 * (1 - t) * t ** 2 * p2[0] + t ** 3 * p3[0]
        y = (1 - t) ** 3 * p0[1] + 3 * (1 - t) ** 2 * t * p1[1] + 3 * (1 - t) * t ** 2 * p2[1] + t ** 3 * p3[1]
        pts.append((x, y))
    draw.line(pts, fill=color, width=width, joint="curve")
