"""整理前導實驗結果：正確率、95% Wilson 信賴區間、每題時間與旋轉題的猜測基準線。

    python -m experiments.pilot.analyze experiments/pilot/results/*.jsonl
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from collections import Counter

from synthcaptcha.dataset import build_config
from synthcaptcha.rotate import check_rotation


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def constant_baseline(level: str, answers: list[int]) -> float:
    """完全不看圖、永遠回答同一個角度時，最好能得到的正確率。"""
    tol = build_config("rotate", level).tolerance
    return max(sum(check_rotation(a, g, tol) for a in answers) for g in range(360)) / len(answers)


def main() -> None:
    print("| 模型 | 題型 | 難度 | 答對 | 正確率 | 95% 信賴區間 | 固定猜測 | 每題秒數（中位數） |")
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for path in sys.argv[1:]:
        rows = [json.loads(line) for line in open(path, encoding="utf-8")]
        for kind in ("text", "rotate"):
            for level in ("easy", "medium", "hard"):
                g = [r for r in rows if r["type"] == kind and r["difficulty"] == level]
                if not g:
                    continue
                k, n = sum(r["correct"] for r in g), len(g)
                lo, hi = wilson(k, n)
                base = f"{constant_baseline(level, [r['answer'] for r in g]):.0%}" if kind == "rotate" else "約 0%"
                sec = statistics.median(r["seconds"] for r in g)
                print(f"| {g[0]['model']} | {kind} | {level} | {k}/{n} | {k / n:.0%} | {lo:.0%}–{hi:.0%} | {base} | {sec:.1f} |")
        top = Counter(r["prediction"] for r in rows if r["type"] == "rotate").most_common(4)
        print(f"\n{rows[0]['model']} 旋轉題最常見的回答：{top}\n", file=sys.stderr)


if __name__ == "__main__":
    main()
