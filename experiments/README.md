# 前導實驗

以開源視覺語言模型 Qwen3-VL 4B 對本專案生成的驗證碼做零樣本測試。模型在本機執行，只連 127.0.0.1，不使用商用服務，也不接觸任何真實網站。

## 結果

| 題型 | 難度 | 答對 | 95% 信賴區間 | 固定猜測 | 每題秒數（中位數） |
| --- | --- | --- | --- | --- | --- |
| 文字 | easy | 100/100 | 96%–100% | 約 0% | 1.2 |
| 文字 | medium | 55/100 | 45%–64% | 約 0% | 1.3 |
| 文字 | hard | 2/100 | 1%–7% | 約 0% | 1.4 |
| 旋轉 | easy | 16/100 | 10%–24% | 20% | 1.3 |
| 旋轉 | medium | 1/100 | 0%–5% | 18% | 1.3 |
| 旋轉 | hard | 6/100 | 3%–12% | 10% | 1.3 |

- 文字題的正確率隨難度明顯下降，難度參數有效
- 旋轉題沒有優於「固定猜測」（不看圖、永遠回答同一個最有利的角度）。模型 300 題只回答過 180、90、270 三種角度，等於沒有解題能力

限制：只測一個小型量化模型與一種提示詞，結果不代表其他模型。時間在 4 核心 CPU、無 GPU 的機器上量測。

## 設定

- 題目：文字與旋轉兩類，各三種難度，每格 100 題，種子 1000
- 解碼：temperature 0，關閉提示快取；提示詞見 `pilot/run.py`
- 紀錄：`pilot/results/qwen3-vl-4b.jsonl` 每行一題，含題目像素雜湊、原始回應、判分與時間

## 重現

模型取自 Docker Hub 官方目錄 `ai/qwen3-vl`，標籤 `4B-UD-Q4_K_XL`，manifest `sha256:3e5d230bbae92673e7ac4a0d6da2f996e56a1ddf40005b7ada0adcc4695d5e08`。執行引擎為 llama-cpp-python 0.3.38 原始碼內附的 llama.cpp。

```bash
llama-server -m 模型.gguf --mmproj mmproj.gguf -c 8192 -np 1 -t 4 --port 8080 --host 127.0.0.1
```

```bash
python -m experiments.pilot.run --model qwen3-vl-4b --out experiments/pilot/results/qwen3-vl-4b.jsonl
```

```bash
python -m experiments.pilot.analyze experiments/pilot/results/qwen3-vl-4b.jsonl
```

題目可逐像素重現；模型輸出在不同 CPU 或 llama.cpp 版本上可能有少數差異，請以統計結果比較。
