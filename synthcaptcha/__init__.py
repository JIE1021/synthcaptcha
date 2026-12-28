"""synthcaptcha：研究用的驗證碼生成器（文字類、旋轉類），難度可調、結果可重現。"""

__version__ = "0.1.0"

from .rotate import RotateCaptchaConfig, check_rotation, generate_rotate_captcha  # noqa: E402
from .text import TextCaptchaConfig, check_text, generate_text_captcha  # noqa: E402

__all__ = [
    "TextCaptchaConfig", "generate_text_captcha", "check_text",
    "RotateCaptchaConfig", "generate_rotate_captcha", "check_rotation",
]
