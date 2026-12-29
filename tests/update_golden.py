"""刻意改變繪圖結果後，重新產生 tests/golden.json。用法：python tests/update_golden.py"""
import json
from pathlib import Path

from synthcaptcha.common import pixel_sha256
from synthcaptcha.dataset import GENERATORS, build_config, generate_one, resolve_fonts

golden = {}
for kind in GENERATORS:
    for level in ("easy", "medium", "hard"):
        config, fonts = build_config(kind, level), resolve_fonts(kind)
        for i in range(50):
            img, answer, _ = generate_one(kind, config, fonts, 0, i)
            golden[f"{kind}/{level}/{i}"] = [str(answer), pixel_sha256(img)]
(Path(__file__).parent / "golden.json").write_text(json.dumps(golden, indent=1) + "\n", encoding="utf-8")
