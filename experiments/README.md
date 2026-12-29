# 前導實驗

以開源視覺語言模型 Qwen3-VL 對本專案生成的驗證碼做零樣本測試。模型在本機執行，只連 127.0.0.1，不使用商用服務，也不接觸任何真實網站。

- 題目：文字與旋轉兩類，各三種難度，每格 100 題，種子 1000
- 解碼：temperature 0，關閉提示快取；提示詞見 `pilot/run.py`
- 紀錄：`pilot/results/*.jsonl` 每行一題，含題目像素雜湊、原始回應、判分與時間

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

## 結果

實驗進行中，`results/` 內的紀錄尚未完整，請勿引用。
