"""命令列介面。

  python -m synthcaptcha generate --type text --difficulty medium -n 100 --out data/text_medium
  python -m synthcaptcha preview  --type rotate --out preview_rotate.png
  python -m synthcaptcha score    data/text_medium predictions.json
  python -m synthcaptcha verify   data/text_medium
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

from . import __version__
from .common import load_font
from .dataset import GENERATORS, build_config, generate_dataset, generate_one, resolve_fonts, score, verify_dataset


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="synthcaptcha", description="自行生成研究用驗證碼（文字類、旋轉類）")
    p.add_argument("--version", action="version", version=f"synthcaptcha {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="批次產生資料集")
    g.add_argument("--type", choices=list(GENERATORS), required=True)
    g.add_argument("--difficulty", default="medium", help="easy / medium / hard")
    g.add_argument("-n", "--count", type=int, default=100)
    g.add_argument("--out", required=True, help="輸出資料夾")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--set", dest="overrides", action="append", metavar="KEY=VALUE",
                   help="覆寫難度參數，可重複使用，例如 --set noise_lines=4 --set font_size=30,40")
    g.add_argument("--font-dir", help="改用此資料夾內的字型（預設使用隨套件附上的固定字型）")
    g.add_argument("--start-index", type=int, default=0, help="從第幾題開始（續產時使用）")
    g.add_argument("--save-upright", action="store_true", help="旋轉類：另存轉正後的圖，方便人工檢查")

    v = sub.add_parser("preview", help="產生各難度的範例拼圖")
    v.add_argument("--type", choices=list(GENERATORS), required=True)
    v.add_argument("--out", required=True, help="輸出 PNG 路徑")
    v.add_argument("--per-level", type=int, default=4)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--font-dir")

    s = sub.add_parser("score", help="以預測結果計分")
    s.add_argument("dataset", help="資料集資料夾（含 labels.jsonl）")
    s.add_argument("predictions", help='JSON 檔：{"題目 id": "預測答案", ...}')
    s.add_argument("--details", action="store_true", help="列出答錯的題目")

    r = sub.add_parser("verify", help="重新產生整批題目並逐張比對，確認可重現")
    r.add_argument("dataset", help="資料集資料夾")
    r.add_argument("--font-dir", help="產生時若用了 --font-dir，這裡要給相同字型")

    sub.add_parser("params", help="列出各類型的難度參數與預設值").add_argument(
        "--type", choices=list(GENERATORS), required=True)

    args = p.parse_args(argv)

    if args.cmd == "generate":
        out = generate_dataset(
            args.type, args.difficulty, args.count, args.out, seed=args.seed,
            overrides=args.overrides, font_dir=args.font_dir, start_index=args.start_index,
            save_upright=args.save_upright,
        )
        print(f"已產生 {args.count} 題 {args.type}/{args.difficulty} 至 {out}")
    elif args.cmd == "preview":
        img = preview_grid(args.type, args.per_level, args.seed, args.font_dir)
        img.save(args.out)
        print(f"已輸出範例圖 {args.out}")
    elif args.cmd == "score":
        preds = json.loads(Path(args.predictions).read_text(encoding="utf-8"))
        result = score(args.dataset, preds)
        print(f"正確 {result['correct']} / {result['total']}（作答 {result['answered']}）"
              f"，正確率 {result['accuracy']:.1%}")
        if args.details:
            for r in result["results"]:
                if not r["correct"]:
                    print(f"  ✗ {r['id']}  答案={r['answer']}  預測={r['prediction']}")
    elif args.cmd == "verify":
        result = verify_dataset(args.dataset, args.font_dir)
        same = result["total"] - len(result["mismatched"])
        print(f"逐像素一致 {same} / {result['total']}")
        for msg in result["problems"]:
            print(f"  ✗ {msg}")
        for qid in result["mismatched"][:10]:
            print(f"  ✗ {qid}")
        if not result["ok"]:
            print(f"  產生時環境：{result['recorded_environment']}")
            print(f"  目前環境：  {result['current_environment']}")
            return 1
    elif args.cmd == "params":
        presets, _ = GENERATORS[args.type]
        from dataclasses import asdict
        rows = {lvl: asdict(cfg) for lvl, cfg in presets.items()}
        keys = list(next(iter(rows.values())))
        print(f"{'參數':<22}" + "".join(f"{lvl:<22}" for lvl in rows))
        for k in keys:
            print(f"{k:<22}" + "".join(f"{str(rows[l][k]):<22}" for l in rows))
    return 0


def preview_grid(kind: str, per_level: int = 4, seed: int = 0, font_dir: str | None = None) -> Image.Image:
    presets, _ = GENERATORS[kind]
    fonts = resolve_fonts(kind, font_dir)
    rows = []
    for level in presets:
        cfg = build_config(kind, level)
        cells = []
        for i in range(per_level):
            img, ans, _ = generate_one(kind, cfg, fonts, seed, i)
            cells.append((img, str(ans) + ("°" if kind == "rotate" else "")))
        rows.append((level, cells))

    cw = max(c[0].width for _, cells in rows for c in cells)
    ch = max(c[0].height for _, cells in rows for c in cells)
    label_w, cap_h, pad = 80, 22, 10
    W = label_w + per_level * (cw + pad) + pad
    H = len(rows) * (ch + cap_h + pad) + pad
    grid = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(grid)
    font = load_font(None, 14)
    for r, (level, cells) in enumerate(rows):
        y = pad + r * (ch + cap_h + pad)
        d.text((10, y + ch // 2 - 7), level, fill=(0, 0, 0), font=font)
        for k, (img, cap) in enumerate(cells):
            x = label_w + pad + k * (cw + pad)
            grid.paste(img, (x, y))
            d.rectangle((x - 1, y - 1, x + img.width, y + img.height), outline=(200, 200, 200))
            d.text((x, y + ch + 3), f"answer: {cap}", fill=(80, 80, 80), font=font)
    return grid


if __name__ == "__main__":
    sys.exit(main())
