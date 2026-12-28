"""批次產生資料集：圖片 + labels.jsonl + 設定檔，可用 seed、題號與難度參數完全重現。"""

from __future__ import annotations

import json
import platform
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy
import PIL
from PIL import Image, features

from . import __version__, rotate, text
from .common import apply_overrides, config_stream, file_sha256, find_fonts, make_rng, pixel_sha256

GENERATORS: dict[str, tuple[dict, Callable]] = {
    "text": (text.PRESETS, text.generate_text_captcha),
    "rotate": (rotate.PRESETS, rotate.generate_rotate_captcha),
}


def build_config(kind: str, difficulty: str, overrides: list[str] | None = None):
    presets, _ = GENERATORS[kind]
    if difficulty not in presets:
        raise KeyError(f"{kind} 沒有難度 {difficulty}；可用：{', '.join(presets)}")
    return apply_overrides(presets[difficulty], overrides)


def resolve_fonts(kind: str, font_dir: str | None = None) -> list:
    return find_fonts(font_dir) if kind == "text" else []


def generate_one(kind: str, config, fonts: list, seed: int, index: int):
    _, fn = GENERATORS[kind]
    return fn(make_rng(seed, index, config_stream(kind, config)), config, fonts)


def generate_dataset(
    kind: str,
    difficulty: str,
    n: int,
    out_dir: str | Path,
    seed: int = 0,
    overrides: list[str] | None = None,
    font_dir: str | None = None,
    start_index: int = 0,
    save_upright: bool = False,
    image_format: str = "png",
) -> Path:
    """產生 n 題並寫入 out_dir。

    out_dir/
      images/{kind}_{index:06d}.png
      upright/...           （旋轉類且 save_upright=True 時，供人工檢查）
      labels.jsonl          每行一題：id、檔名、答案、判分所需資訊
      dataset.json          產生時的完整設定，供論文附錄與重現
    """
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    if save_upright and kind == "rotate":
        (out / "upright").mkdir(exist_ok=True)

    config = build_config(kind, difficulty, overrides)
    fonts = resolve_fonts(kind, font_dir)

    labels_path = out / "labels.jsonl"
    mode = "a" if start_index > 0 and labels_path.exists() else "w"
    with labels_path.open(mode, encoding="utf-8") as f:
        for i in range(start_index, start_index + n):
            img, answer, meta = generate_one(kind, config, fonts, seed, i)
            name = f"{kind}_{i:06d}.{image_format}"
            img.save(out / "images" / name)
            upright: Image.Image | None = meta.pop("_upright", None)
            if upright is not None and save_upright:
                upright.save(out / "upright" / name)
            record = {
                "id": f"{kind}-{difficulty}-{seed}-{i:06d}",
                "file": f"images/{name}",
                "type": kind,
                "difficulty": difficulty,
                "seed": seed,
                "index": i,
                "answer": answer,
                "pixel_sha256": pixel_sha256(img),
                **meta,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    info = {
        "generator": "synthcaptcha",
        "version": __version__,
        "type": kind,
        "difficulty": difficulty,
        "seed": seed,
        "count": start_index + n,
        "overrides": overrides or [],
        "config": asdict(config),
        "fonts": {p.name: file_sha256(p) for p in fonts},
        "answer_convention": (
            "text: 圖中字元（case_sensitive=false 時為大寫）"
            if kind == "text"
            else "rotate: 需順時針旋轉多少度才能轉正，0~359；誤差 <= tolerance 視為正確"
        ),
        "environment": environment(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "dataset.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def environment() -> dict:
    """會影響像素結果的執行環境。"""
    return {
        "python": platform.python_version(),
        "pillow": PIL.__version__,
        "numpy": numpy.__version__,
        "freetype": features.version("freetype2"),
        "platform": platform.platform(),
    }


def verify_dataset(dataset_dir: str | Path, font_dir: str | None = None) -> dict:
    """依 dataset.json 與 labels.jsonl 重新產生每一題，比對答案與像素雜湊，並檢查磁碟上的圖檔。"""
    root = Path(dataset_dir)
    info = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    kind = info["type"]
    config = build_config(kind, info["difficulty"], info["overrides"])
    fonts = resolve_fonts(kind, font_dir)

    problems = []
    if json.loads(json.dumps(asdict(config))) != info["config"]:
        problems.append("難度設定與產生時不同（預設值可能已改版）")
    if {p.name: file_sha256(p) for p in fonts} != info["fonts"]:
        problems.append("字型檔與產生時不同")

    records = load_labels(root)
    mismatched = []
    for r in records:
        img, answer, _ = generate_one(kind, config, fonts, r["seed"], r["index"])
        with Image.open(root / r["file"]) as stored:
            on_disk = pixel_sha256(stored)
        if not (answer == r["answer"] and pixel_sha256(img) == r["pixel_sha256"] == on_disk):
            mismatched.append(r["id"])
    return {
        "total": len(records),
        "mismatched": mismatched,
        "problems": problems,
        "recorded_environment": info["environment"],
        "current_environment": environment(),
        "ok": not mismatched and not problems,
    }


def load_labels(dataset_dir: str | Path) -> list[dict]:
    path = Path(dataset_dir) / "labels.jsonl"
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def score(dataset_dir: str | Path, predictions: dict[str, str]) -> dict:
    """以 {題目 id: 預測答案} 計分，回傳整體正確率與逐題結果。之後前導實驗會直接用到。"""
    records = load_labels(dataset_dir)
    results = []
    for r in records:
        pred = predictions.get(r["id"])
        if pred is None:
            ok = False
        elif r["type"] == "text":
            ok = text.check_text(r["answer"], pred, r.get("case_sensitive", False))
        else:
            try:
                ok = rotate.check_rotation(r["answer"], float(pred), r["tolerance"])
            except ValueError:
                ok = False
        results.append({"id": r["id"], "answer": r["answer"], "prediction": pred, "correct": ok})
    answered = sum(1 for r in results if r["prediction"] is not None)
    correct = sum(r["correct"] for r in results)
    return {
        "total": len(results),
        "answered": answered,
        "correct": correct,
        "accuracy": correct / len(results) if results else 0.0,
        "results": results,
    }
