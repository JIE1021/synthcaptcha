"""前導實驗：開源視覺語言模型對自生成驗證碼的零樣本測試。

用法（先啟動 llama-server，見 experiments/README.md）：
    python -m experiments.pilot.run --model qwen3-vl-4b --out experiments/pilot/results/qwen3-vl-4b.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from experiments.vlm import chat, image_part
from synthcaptcha.common import pixel_sha256
from synthcaptcha.dataset import build_config, generate_one, resolve_fonts
from synthcaptcha.rotate import angular_error, check_rotation
from synthcaptcha.text import check_text

PROMPTS = {
    "text": "The image contains a sequence of uppercase letters and digits. "
            "Read it from left to right. Reply with only the characters, no spaces or explanation.",
    "rotate": "This picture was rotated around its center. How many degrees clockwise (0-359) must it be rotated "
              "so that it is upright again (sky at the top, objects standing upright)? "
              "Reply with only one integer.",
}


def parse(kind: str, text: str) -> str | None:
    text = text.strip()
    if kind == "text":
        return re.sub(r"[^A-Za-z0-9]", "", text) or None
    m = re.search(r"\d+(?:\.\d+)?", text)
    return m.group() if m else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="寫入紀錄的模型名稱")
    p.add_argument("--out", required=True)
    p.add_argument("-n", type=int, default=100, help="每個題型與難度的題數")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--port", type=int, default=8080)
    a = p.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in out.open(encoding="utf-8")} if out.exists() else set()
    with out.open("a", encoding="utf-8") as f:
        for i in range(a.n):  # 逐題輪流各組，避免時間量測受單一時段影響
            for kind in ("text", "rotate"):
                for level in ("easy", "medium", "hard"):
                    qid = f"{kind}-{level}-{a.seed}-{i:06d}"
                    if qid in done:
                        continue
                    cfg = build_config(kind, level)
                    img, answer, _ = generate_one(kind, cfg, resolve_fonts(kind), a.seed, i)
                    r = chat([image_part(img), {"type": "text", "text": PROMPTS[kind]}], 32, a.port)
                    pred = parse(kind, r["text"])
                    rec = {"id": qid, "model": a.model, "type": kind, "difficulty": level, "seed": a.seed, "index": i,
                           "pixel_sha256": pixel_sha256(img), "answer": answer, "prediction": pred}
                    if kind == "text":
                        rec["correct"] = pred is not None and check_text(answer, pred)
                    else:
                        rec["error_deg"] = None if pred is None else round(angular_error(answer, float(pred)), 1)
                        rec["correct"] = pred is not None and check_rotation(answer, float(pred), cfg.tolerance)
                    f.write(json.dumps({**rec, **r}, ensure_ascii=False) + "\n")
                    f.flush()


if __name__ == "__main__":
    main()
