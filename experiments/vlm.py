"""呼叫本機 llama.cpp 伺服器（OpenAI 相容介面）。只連 127.0.0.1，不使用任何商用服務。"""

from __future__ import annotations

import base64
import io
import json
import time
import urllib.request

from PIL import Image


def image_part(img: Image.Image) -> dict:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "PNG")
    return {"type": "image_url",
            "image_url": {"url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()}}


def chat(content: list[dict] | str, max_tokens: int, port: int = 8080, timeout: float = 1200,
         temperature: float = 0, seed: int = 0) -> dict:
    """預設貪婪解碼（temperature=0），關閉提示快取，讓每題的時間與結果互不影響。"""
    body = {
        "messages": [{"role": "user", "content": content}],
        "temperature": temperature, "seed": seed, "max_tokens": max_tokens, "cache_prompt": False,
    }
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    start = time.perf_counter()
    with opener.open(req, timeout=timeout) as r:
        data = json.load(r)
    return {
        "text": data["choices"][0]["message"]["content"] or "",
        "seconds": round(time.perf_counter() - start, 3),
        "prompt_tokens": data["usage"]["prompt_tokens"],
        "completion_tokens": data["usage"]["completion_tokens"],
        "finish_reason": data["choices"][0]["finish_reason"],
    }
