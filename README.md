# synthcaptcha

研究用的驗證碼生成器，目前支援**文字類**與**旋轉類**兩種題型，每種題型都有 easy / medium / hard 三種預設難度，所有難度參數也可以個別調整。字型隨專案附上，同一個 `seed` 產生的題目逐像素相同，可完全重現。

本專案是大專學生研究計畫「運用可執行技能庫之自適應驗證碼辨識與耐用度評估」的資料集工具。研究全程只使用本工具自行生成的驗證碼，不連線、不測試任何真實網站或服務。

## 範例

文字類（由上而下為 easy、medium、hard）：

![文字類範例](examples/preview_text.png)

旋轉類（答案為「需順時針旋轉幾度才能轉正」）：

![旋轉類範例](examples/preview_rotate.png)

## 安裝

需要 Python 3.9 以上。

```bash
git clone https://github.com/JIE1021/synthcaptcha.git
cd synthcaptcha
pip install -e .
```

要重現正式實驗的資料集，請用 Python 3.12 以上並安裝固定版本：

```bash
pip install -r requirements-lock.txt
```

## 使用方式

### 產生資料集

```bash
# 100 題中等難度文字驗證碼
python -m synthcaptcha generate --type text --difficulty medium -n 100 --out data/text_medium --seed 0

# 200 題困難旋轉驗證碼，另存轉正後的圖片供人工檢查
python -m synthcaptcha generate --type rotate --difficulty hard -n 200 --out data/rotate_hard --seed 0 --save-upright
```

輸出結構：

```
data/text_medium/
├── images/text_000000.png ...
├── labels.jsonl      每行一題：id、檔名、答案、像素雜湊、判分所需資訊
└── dataset.json      產生時的完整參數、字型雜湊、套件版本與時間，供重現與論文附錄
```

`labels.jsonl` 範例：

```json
{"id": "text-medium-0-000000", "file": "images/text_000000.png", "type": "text", "difficulty": "medium", "seed": 0, "index": 0, "answer": "D84WDW", "pixel_sha256": "f051c3a4…", "length": 6, "fonts": ["DejaVuSans.ttf", "LiberationMono-Regular.ttf"], "case_sensitive": false}
{"id": "rotate-hard-0-000000", "file": "images/rotate_000000.png", "type": "rotate", "difficulty": "hard", "seed": 0, "index": 0, "answer": 237, "pixel_sha256": "2f6f5b08…", "source": "scene:weak", "tolerance": 6, "slider_position": 0.6583}
```

### 自訂難度參數

用 `--set 參數=值` 覆寫預設值，可重複使用。範圍型參數用逗號分隔：

```bash
python -m synthcaptcha generate --type text --difficulty easy -n 50 --out data/text_custom \
    --set noise_lines=3 --set font_size=28,34 --set warp_amplitude=4
```

查看所有參數與三種難度的預設值：

```bash
python -m synthcaptcha params --type text
python -m synthcaptcha params --type rotate
```

### 預覽

```bash
python -m synthcaptcha preview --type text --out preview_text.png
```

### 計分

把模型或受試者的答案存成 `{"題目 id": "答案"}` 格式的 JSON，即可計算正確率：

```bash
python -m synthcaptcha score data/text_medium predictions.json --details
```

- 文字類：忽略空白，預設不分大小寫
- 旋轉類：以圓周距離計算誤差（例如答案 355、作答 3，誤差為 8 度），誤差不超過 `tolerance` 即為正確

### 在 Python 中使用

```python
from synthcaptcha.dataset import build_config, generate_one, resolve_fonts

cfg = build_config("text", "hard", ["noise_lines=2"])
img, answer, meta = generate_one("text", cfg, resolve_fonts("text", None), seed=0, index=0)
img.save("sample.png")
print(answer)
```

## 難度參數

### 文字類

| 參數 | 說明 | easy | medium | hard |
| --- | --- | --- | --- | --- |
| `length` | 字元數範圍 | 4 | 5–6 | 6–7 |
| `fonts_per_captcha` | 同一題混用字型數 | 1 | 2 | 3 |
| `char_rotation` | 單一字元最大旋轉角度 | 5° | 20° | 30° |
| `char_overlap` | 字元重疊比例 | 0 | 0.1 | 0.15 |
| `warp_amplitude` | 正弦扭曲振幅（像素） | 0 | 3 | 5 |
| `noise_lines` | 干擾曲線數 | 0 | 2 | 4（與文字同色） |
| `noise_dots` | 雜點數 | 0 | 150 | 350 |
| `background` | 背景 | 單色 | 漸層 | 色塊雜訊 |
| `text_contrast` | 文字與背景對比 | 1.0 | 0.8 | 0.75 |
| `blur` | 高斯模糊 | 0 | 0 | 0.4 |

字元集預設排除易混淆的 `0 O 1 I`，可用 `--set charset=...` 修改。

### 旋轉類

| 參數 | 說明 | easy | medium | hard |
| --- | --- | --- | --- | --- |
| `angle_step` | 角度最小單位 | 45° | 15° | 1° |
| `tolerance` | 判定正確的容許誤差 | 20° | 10° | 6° |
| `cue_level` | 方向線索 | rich：天空、地面、太陽、雲、山、物件 | normal：天空、地面、物件 | weak：無地平線，只剩物件 |
| `n_objects` | 具方向性的物件數（房子、樹、路燈） | 3–4 | 2–3 | 1–2 |
| `distractors` | 無方向性的干擾圖形 | 0 | 3 | 8 |
| `noise` / `color_jitter` / `blur` | 影像雜訊 | 無 | 輕度 | 重度 |

另有 `cue_level=minimal`（只有一個物件）可用於更極端的測試。場景完全由程式繪製，正確角度精確已知，不需要任何外部圖片；若要改用自己拍攝的正向照片，可加上 `--set image_dir=照片資料夾`。

不使用圓形裁切（`--set circle_mask=false`）時，程式會先畫較大的圖再旋轉、裁切中央，避免旋轉後的白色角落洩漏角度。

## 重現性

拿到別人的資料集後，一個指令就能重新產生全部題目並逐張比對：

```bash
python -m synthcaptcha verify data/text_medium
```

- **亂數**：每題只由 seed、題號與難度參數決定，與總題數無關；可用 `--start-index` 接續產生。不同難度即使用同一個 seed，題目也互不相關
- **字型**：固定使用 `synthcaptcha/fonts/` 內的 6 款字型（DejaVu 與 Liberation 的 Sans、Serif、Mono），不讀取系統字型。要換字型可用 `--font-dir`
- **紀錄**：`labels.jsonl` 存每張圖的像素 SHA-256；`dataset.json` 存完整參數、字型 SHA-256 與 Python、Pillow、numpy、FreeType 版本
- **版本**：`requirements-lock.txt` 為正式實驗用版本。在 Linux 上實測 Pillow 10.1～13.0、numpy 1.26～2.6 的四種組合，300 張基準圖全部逐像素相同
- **跨平台**：GitHub Actions 在 Linux、Windows、macOS（Apple 晶片）上比對 `tests/golden.json` 的 300 張基準圖，三者皆逐像素相同

使用自己的照片（`image_dir`）時，照片本身不會被記錄雜湊，需自行保存同一批檔案。

## 測試

```bash
pip install pytest
python -m pytest
```

測試包含：各難度都能產生、相同 seed 結果一致、與基準雜湊逐像素相同、`verify` 能抓出被改動的圖、計分函式正確，以及「把旋轉題目順時針轉回答案角度後與正向圖一致」的答案慣例檢查。

## 前導實驗

開源模型 Qwen3-VL 4B 的零樣本正確率（每格 100 題）：文字題 easy 100%、medium 55%、hard 2%；旋轉題三種難度皆未優於固定猜測。方法、原始紀錄與限制見 [experiments/](experiments/README.md)。

## 研究倫理

- 本專案包含題目生成、標準答案與模型評測，不包含任何破解程式
- 研究只使用本工具生成的驗證碼，不連線、不測試任何真實網站或服務

## 授權

程式碼採 MIT License，Copyright (c) 2026 YinChieh。

`synthcaptcha/fonts/` 內的字型不屬於 MIT 授權範圍：DejaVu 採 Bitstream Vera 授權，Liberation 採 SIL OFL 1.1，全文見該資料夾。
