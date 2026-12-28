import json

import numpy as np
import pytest

from synthcaptcha import check_rotation, check_text
from synthcaptcha.common import apply_overrides
from synthcaptcha.dataset import build_config, generate_dataset, generate_one, load_labels, resolve_fonts, score
from synthcaptcha.rotate import angular_error


@pytest.mark.parametrize("kind", ["text", "rotate"])
@pytest.mark.parametrize("level", ["easy", "medium", "hard"])
def test_generate_each_level(kind, level):
    cfg = build_config(kind, level)
    fonts = resolve_fonts(kind, None)
    img, answer, meta = generate_one(kind, cfg, fonts, seed=1, index=0)
    if kind == "text":
        assert img.size == (cfg.width, cfg.height)
        assert cfg.length[0] <= len(answer) <= cfg.length[1]
        assert set(answer) <= set(cfg.charset.upper())
    else:
        assert img.size == (cfg.size, cfg.size)
        assert cfg.angle_range[0] <= answer <= cfg.angle_range[1]
        assert answer % cfg.angle_step == 0


@pytest.mark.parametrize("kind", ["text", "rotate"])
def test_reproducible(kind):
    cfg = build_config(kind, "medium")
    fonts = resolve_fonts(kind, None)
    a = generate_one(kind, cfg, fonts, 42, 7)
    b = generate_one(kind, cfg, fonts, 42, 7)
    c = generate_one(kind, cfg, fonts, 42, 8)
    assert a[1] == b[1]
    assert np.array_equal(np.asarray(a[0]), np.asarray(b[0]))
    assert not np.array_equal(np.asarray(a[0]), np.asarray(c[0]))


def test_rotation_is_invertible():
    """把題目順時針轉回 answer 度，應與正向圖幾乎一致（驗證答案慣例正確）。"""
    from PIL import Image
    cfg = build_config("rotate", "easy", ["noise=0", "color_jitter=0"])
    for i in range(5):
        img, angle, meta = generate_one("rotate", cfg, [None], 3, i)
        upright = np.asarray(meta["_upright"], dtype=float)
        restored = np.asarray(img.rotate(-angle, resample=Image.BICUBIC), dtype=float)
        wrong = np.asarray(img.rotate(-angle + 90, resample=Image.BICUBIC), dtype=float)
        s = img.width
        yy, xx = np.mgrid[0:s, 0:s]
        inner = (xx - s / 2) ** 2 + (yy - s / 2) ** 2 < (s * 0.42) ** 2
        err_ok = np.abs(restored - upright)[inner].mean()
        err_bad = np.abs(wrong - upright)[inner].mean()
        assert err_ok < 12 and err_ok < err_bad / 2, (i, angle, err_ok, err_bad)


def test_check_functions():
    assert check_text("AB3K", " ab3k ")
    assert not check_text("AB3K", "AB3X")
    assert not check_text("AbC", "abc", case_sensitive=True)
    assert angular_error(355, 3) == 8
    assert check_rotation(355, 3, 10)
    assert not check_rotation(90, 120, 10)


def test_overrides():
    cfg = build_config("text", "easy")
    new = apply_overrides(cfg, ["noise_lines=4", "font_size=30,40", "blur=0.5", "case_sensitive=true"])
    assert new.noise_lines == 4 and new.font_size == (30, 40) and new.blur == 0.5 and new.case_sensitive
    with pytest.raises(KeyError):
        apply_overrides(cfg, ["nope=1"])


def test_dataset_and_score(tmp_path):
    out = generate_dataset("text", "easy", 5, tmp_path / "t", seed=9)
    labels = load_labels(out)
    assert len(labels) == 5 and all((out / r["file"]).exists() for r in labels)
    info = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
    assert info["count"] == 5 and info["config"]["length"] == [4, 4]

    preds = {r["id"]: r["answer"] for r in labels[:3]}
    preds[labels[3]["id"]] = "WRONG"
    result = score(out, preds)
    assert result["correct"] == 3 and result["answered"] == 4 and result["accuracy"] == 0.6

    out_r = generate_dataset("rotate", "medium", 4, tmp_path / "r", seed=9, save_upright=True)
    labels_r = load_labels(out_r)
    assert all((out_r / "upright" / f"rotate_{i:06d}.png").exists() for i in range(4))
    preds = {r["id"]: str((r["answer"] + 5) % 360) for r in labels_r}
    assert score(out_r, preds)["accuracy"] == 1.0


def test_resume_appends(tmp_path):
    generate_dataset("rotate", "easy", 3, tmp_path, seed=1)
    generate_dataset("rotate", "easy", 2, tmp_path, seed=1, start_index=3)
    assert [r["index"] for r in load_labels(tmp_path)] == [0, 1, 2, 3, 4]
