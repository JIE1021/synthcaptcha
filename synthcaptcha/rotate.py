"""旋轉類驗證碼：把一張有明確「正向」的圖片旋轉一個角度，作答者要說出需順時針轉回幾度。

圖片來源有兩種：
1. 程式化生成的場景（預設）：天空、地面、房子、樹木等具有重力方向線索的物件，
   正確角度完全已知，不需要任何外部圖片。
2. 使用者提供的正向照片資料夾（image_dir），適合後續擴充。

答案慣例：answer = 需「順時針」旋轉多少度才能轉正，範圍 [0, 360)。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from .common import rand_int_range, random_color


@dataclass
class RotateCaptchaConfig:
    size: int = 160                           # 輸出圖片邊長（像素）
    angle_range: tuple[int, int] = (20, 340)  # 旋轉角度範圍，避開接近 0 度的「幾乎沒轉」
    angle_step: int = 1                       # 角度最小單位，例如 45 代表只會出現 45 的倍數
    tolerance: float = 10.0                   # 判定正確的容許誤差（度）
    cue_level: str = "rich"                   # rich / normal / weak / minimal：方向線索多寡
    n_objects: tuple[int, int] = (2, 4)       # 場景中具方向性的物件數
    distractors: int = 0                      # 無方向性的干擾圖形數（圓、方塊）
    circle_mask: bool = True                  # 圓形裁切（常見的旋轉驗證碼外觀）
    noise: float = 0.0                        # 高斯雜訊標準差（0~255）
    color_jitter: float = 0.0                 # 0~1，整體色調隨機偏移
    blur: float = 0.0
    image_dir: str | None = None              # 改用此資料夾中的正向照片


PRESETS: dict[str, RotateCaptchaConfig] = {
    "easy": RotateCaptchaConfig(
        angle_range=(45, 315), angle_step=45, tolerance=20, cue_level="rich", n_objects=(3, 4),
    ),
    "medium": RotateCaptchaConfig(
        angle_step=15, tolerance=10, cue_level="normal", n_objects=(2, 3),
        distractors=3, noise=8, color_jitter=0.2,
    ),
    "hard": RotateCaptchaConfig(
        angle_step=1, tolerance=6, cue_level="weak", n_objects=(1, 2),
        distractors=8, noise=18, color_jitter=0.4, blur=0.5,
    ),
}

_RENDER = 2  # 以 2 倍解析度繪製再縮小，邊緣較平滑


def generate_rotate_captcha(
    rng: np.random.Generator,
    config: RotateCaptchaConfig,
    fonts=None,  # 介面與文字類一致，旋轉類不使用字型
) -> tuple[Image.Image, int, dict]:
    """產生一題旋轉驗證碼，回傳 (旋轉後圖片, 答案角度, 中繼資料)。"""
    c = config
    big = c.size * _RENDER
    # 不做圓形裁切時，先畫大一圈（約 √2 倍）再旋轉、裁中央，避免旋轉後的白色角落洩漏角度
    canvas = big if c.circle_mask else int(math.ceil(big * 1.42))

    if c.image_dir:
        full, source = _load_photo(rng, c.image_dir, canvas)
    else:
        full = _draw_scene(rng, canvas, c)
        source = f"scene:{c.cue_level}"

    angle = _sample_angle(rng, c)
    # PIL 的 rotate 正值為逆時針；逆時針轉了 angle 度，就需順時針轉回 angle 度
    rotated = full.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))
    off = (canvas - big) // 2
    box = (off, off, off + big, off + big)
    rotated, upright = rotated.crop(box), full.crop(box)
    img = rotated.resize((c.size, c.size), Image.LANCZOS)
    upright_small = upright.resize((c.size, c.size), Image.LANCZOS)

    img = _postprocess(rng, img, c)
    upright_small = _postprocess(rng, upright_small, c, add_noise=False)

    meta = {
        "source": source,
        "tolerance": c.tolerance,
        "slider_position": round(angle / 360.0, 4),  # 若做成滑桿介面，對應的滑桿位置 0~1
    }
    meta["_upright"] = upright_small  # 由 dataset 決定是否另存正向圖，不寫入 JSON
    return img, angle, meta


def check_rotation(answer: float, prediction: float, tolerance: float) -> bool:
    """角度差以圓周距離計算，例如 答案 355、預測 3 → 誤差 8 度。"""
    return angular_error(answer, prediction) <= tolerance


def angular_error(answer: float, prediction: float) -> float:
    d = abs(float(answer) - float(prediction)) % 360.0
    return min(d, 360.0 - d)


def config_dict(config: RotateCaptchaConfig) -> dict:
    return asdict(config)


# ---------------------------------------------------------------- angle / post

def _sample_angle(rng, c: RotateCaptchaConfig) -> int:
    lo, hi = c.angle_range
    step = max(1, int(c.angle_step))
    candidates = [a for a in range(0, 360, step) if lo <= a <= hi]
    if not candidates:
        raise ValueError(f"angle_range={c.angle_range} 與 angle_step={step} 沒有可用角度")
    return int(rng.choice(candidates))


def _postprocess(rng, img: Image.Image, c: RotateCaptchaConfig, add_noise: bool = True) -> Image.Image:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    if c.color_jitter > 0:
        shift = rng.uniform(-60, 60, size=3) * c.color_jitter
        arr = arr + shift
    if add_noise and c.noise > 0:
        arr = arr + rng.normal(0, c.noise, size=arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    if c.blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(c.blur))
    if c.circle_mask:
        img = _apply_circle(img)
    return img


def _apply_circle(img: Image.Image) -> Image.Image:
    s = img.width
    mask = Image.new("L", (s * 4, s * 4), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, s * 4 - 1, s * 4 - 1), fill=255)
    mask = mask.resize((s, s), Image.LANCZOS)
    out = Image.new("RGB", (s, s), (255, 255, 255))
    out.paste(img, (0, 0), mask)
    return out


# ---------------------------------------------------------------- photo source

def _load_photo(rng, image_dir: str, size: int) -> tuple[Image.Image, str]:
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    files = sorted(p for p in Path(image_dir).expanduser().rglob("*") if p.suffix.lower() in exts)
    if not files:
        raise FileNotFoundError(f"{image_dir} 中沒有圖片")
    path = files[int(rng.integers(len(files)))]
    img = Image.open(path).convert("RGB")
    s = min(img.size)  # 中央裁切成正方形
    left, top = (img.width - s) // 2, (img.height - s) // 2
    return img.crop((left, top, left + s, top + s)).resize((size, size), Image.LANCZOS), f"photo:{path.name}"


# ---------------------------------------------------------------- procedural scene

def _draw_scene(rng, s: int, c: RotateCaptchaConfig) -> Image.Image:
    level = c.cue_level
    if level not in ("rich", "normal", "weak", "minimal"):
        raise ValueError(f"未知 cue_level {level}（可用 rich/normal/weak/minimal）")

    horizon = int(s * rng.uniform(0.55, 0.7))
    if level in ("rich", "normal"):
        img = _sky_and_ground(rng, s, horizon)
    else:
        # 弱線索：沒有天空/地面分界，只剩物件本身的方向
        img = _flat_background(rng, s)
    draw = ImageDraw.Draw(img)

    if level == "rich":
        _sun(rng, draw, s, horizon)
        for _ in range(int(rng.integers(1, 3))):
            _cloud(rng, draw, s, horizon)
        _mountains(rng, draw, s, horizon)

    # 干擾圖形先畫，避免完全蓋住主要物件
    for _ in range(c.distractors):
        _distractor(rng, draw, s)

    n = rand_int_range(rng, c.n_objects)
    if level == "minimal":
        n = 1
    ground_y = horizon if level in ("rich", "normal") else int(s * rng.uniform(0.7, 0.85))
    slots = np.linspace(0.18, 0.82, n) if n > 1 else np.array([0.5])
    rng.shuffle(slots)
    # 由後往前畫：較遠（較小）的物件先畫
    for i, frac in enumerate(slots):
        x = int(s * (frac + rng.uniform(-0.05, 0.05)))
        base = ground_y + int(s * rng.uniform(0.02, 0.12)) if level in ("rich", "normal") else ground_y
        scale = s * rng.uniform(0.18, 0.28)
        kind = rng.choice(["house", "tree", "pine", "lamp"] if level != "minimal" else ["house", "tree", "pine"])
        {"house": _house, "tree": _tree, "pine": _pine, "lamp": _lamp}[kind](rng, draw, x, base, scale)

    return img


def _sky_and_ground(rng, s: int, horizon: int) -> Image.Image:
    arr = np.zeros((s, s, 3), dtype=np.float32)
    top = np.array([rng.uniform(60, 120), rng.uniform(130, 180), rng.uniform(210, 255)])
    bottom = np.array([rng.uniform(180, 230), rng.uniform(210, 240), rng.uniform(235, 255)])
    t = np.linspace(0, 1, horizon)[:, None]
    arr[:horizon] = (top * (1 - t) + bottom * t)[:, None, :]
    ground = np.array([rng.uniform(60, 140), rng.uniform(120, 180), rng.uniform(40, 90)])  # 草地綠
    if rng.random() < 0.3:
        ground = np.array([rng.uniform(150, 200), rng.uniform(120, 160), rng.uniform(70, 110)])  # 沙地
    g = np.linspace(1.0, 0.75, s - horizon)[:, None]
    arr[horizon:] = (ground * g)[:, None, :]
    arr[horizon:] += rng.normal(0, 6, size=(s - horizon, s, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def _flat_background(rng, s: int) -> Image.Image:
    small = rng.uniform(150, 240, size=(6, 6, 3)).astype(np.uint8)
    return Image.fromarray(small).resize((s, s), Image.BICUBIC)


def _sun(rng, draw, s, horizon):
    r = s * rng.uniform(0.05, 0.08)
    x, y = s * rng.uniform(0.15, 0.85), horizon * rng.uniform(0.15, 0.4)
    draw.ellipse((x - r, y - r, x + r, y + r), fill=(255, int(rng.uniform(200, 240)), 80))


def _cloud(rng, draw, s, horizon):
    cx, cy = s * rng.uniform(0.1, 0.9), horizon * rng.uniform(0.15, 0.5)
    w = s * rng.uniform(0.12, 0.2)
    for dx, dy, r in [(-0.5, 0.1, 0.35), (0, -0.1, 0.45), (0.5, 0.1, 0.35)]:
        rx, ry = cx + dx * w, cy + dy * w
        rr = r * w
        draw.ellipse((rx - rr, ry - rr * 0.7, rx + rr, ry + rr * 0.7), fill=(250, 250, 252))


def _mountains(rng, draw, s, horizon):
    for _ in range(int(rng.integers(1, 4))):
        cx = s * rng.uniform(0, 1)
        w, h = s * rng.uniform(0.2, 0.4), s * rng.uniform(0.1, 0.22)
        shade = int(rng.uniform(90, 140))
        draw.polygon([(cx - w, horizon), (cx, horizon - h), (cx + w, horizon)], fill=(shade, shade + 10, shade + 30))


def _house(rng, draw, x, base, k):
    w, h = k * 0.9, k * 0.65
    wall = random_color(rng, 150, 240)
    draw.rectangle((x - w / 2, base - h, x + w / 2, base), fill=wall, outline=(60, 50, 40), width=2)
    roof = (int(rng.uniform(140, 200)), int(rng.uniform(40, 80)), int(rng.uniform(30, 60)))
    draw.polygon([(x - w * 0.62, base - h), (x, base - h - k * 0.5), (x + w * 0.62, base - h)], fill=roof)
    dw = w * 0.2
    draw.rectangle((x - dw / 2, base - h * 0.55, x + dw / 2, base), fill=(110, 70, 40))  # 門貼地
    ww = w * 0.16
    for side in (-1, 1):
        wx = x + side * w * 0.3
        draw.rectangle((wx - ww / 2, base - h * 0.8, wx + ww / 2, base - h * 0.55), fill=(180, 220, 250))


def _tree(rng, draw, x, base, k):
    tw, th = k * 0.12, k * 0.5
    draw.rectangle((x - tw / 2, base - th, x + tw / 2, base), fill=(110, 75, 40))
    r = k * 0.32
    green = (int(rng.uniform(30, 70)), int(rng.uniform(110, 170)), int(rng.uniform(30, 70)))
    draw.ellipse((x - r, base - th - r * 1.6, x + r, base - th + r * 0.3), fill=green)


def _pine(rng, draw, x, base, k):
    tw = k * 0.1
    draw.rectangle((x - tw / 2, base - k * 0.2, x + tw / 2, base), fill=(100, 70, 40))
    green = (int(rng.uniform(20, 50)), int(rng.uniform(90, 130)), int(rng.uniform(40, 70)))
    for i in range(3):
        w = k * (0.42 - i * 0.1)
        y0 = base - k * 0.15 - i * k * 0.25
        draw.polygon([(x - w, y0), (x, y0 - k * 0.45), (x + w, y0)], fill=green)


def _lamp(rng, draw, x, base, k):
    pw = max(2, k * 0.04)
    top = base - k * 1.1
    draw.rectangle((x - pw, top, x + pw, base), fill=(50, 50, 60))
    draw.rectangle((x - pw * 3, base - pw * 2, x + pw * 3, base), fill=(50, 50, 60))  # 底座
    draw.line((x, top, x + k * 0.22, top), fill=(50, 50, 60), width=int(pw * 2))
    lx = x + k * 0.22
    draw.polygon([(lx - k * 0.08, top + k * 0.02), (lx + k * 0.08, top + k * 0.02), (lx, top - k * 0.06)],
                 fill=(50, 50, 60))
    draw.ellipse((lx - k * 0.05, top + k * 0.02, lx + k * 0.05, top + k * 0.1), fill=(255, 240, 150))


def _distractor(rng, draw, s):
    """無方向性的圖形：圓形或正方形，只增加視覺雜訊、不提供方向線索。"""
    color = random_color(rng, 60, 230)
    r = s * rng.uniform(0.03, 0.08)
    x, y = s * rng.uniform(0.05, 0.95), s * rng.uniform(0.05, 0.95)
    if rng.random() < 0.5:
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
    else:
        ang = rng.uniform(0, math.pi / 2)
        pts = [(x + r * math.cos(ang + i * math.pi / 2), y + r * math.sin(ang + i * math.pi / 2)) for i in range(4)]
        draw.polygon(pts, fill=color)
