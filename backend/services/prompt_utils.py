import re
from typing import Tuple

_VI_CHAR_RE = re.compile(
    r"[àáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợùúủũụưứừửữựỳýỷỹỵđ"
    r"ÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴĐ]"
)


def is_vietnamese(text: str) -> bool:
    return bool(_VI_CHAR_RE.search(text or ""))


def translate_vi_to_en(text: str) -> str:
    """Translate Vietnamese prompt to English using MyMemory (with Google fallback)."""
    text = (text or "").strip()
    if not text or not is_vietnamese(text):
        return text

    try:
        from deep_translator import MyMemoryTranslator  # type: ignore[import-not-found]

        # MyMemory has a ~500 char per-request limit; split by sentences if needed
        if len(text) <= 450:
            return MyMemoryTranslator(source="vi-VN", target="en-GB").translate(text)

        parts = re.split(r"(?<=[.!?\n])\s+", text)
        translated_parts = []
        buf = ""
        translator = MyMemoryTranslator(source="vi-VN", target="en-GB")
        for p in parts:
            if len(buf) + len(p) + 1 <= 450:
                buf = f"{buf} {p}".strip()
            else:
                if buf:
                    translated_parts.append(translator.translate(buf))
                buf = p
        if buf:
            translated_parts.append(translator.translate(buf))
        return " ".join(translated_parts)
    except Exception:
        try:
            from deep_translator import GoogleTranslator  # type: ignore[import-not-found]

            return GoogleTranslator(source="vi", target="en").translate(text)
        except Exception:
            return text


def optimize_prompt_for_diffusion(raw_prompt: str, is_edit: bool = True) -> Tuple[str, str]:
    """Translate Vietnamese if present, strip verbose boilerplate that overflows
    CLIP's 77-token limit, and move 'Do not add ...' clauses into negative_prompt.
    Returns (positive_prompt, extra_negative_prompt).
    """
    en_prompt = translate_vi_to_en(raw_prompt)
    extra_neg = []

    # Extract "Do not add ..." / "Don't add ..." sentences into negative prompt
    lines = re.split(r"(?<=[.!?\n])\s+", en_prompt)
    kept_lines = []
    for line in lines:
        low = line.lower().strip()
        if not low:
            continue
        if low.startswith(("do not add", "don't add", "no extra", "avoid adding")):
            cleaned = re.sub(r"^(do not add|don't add|no extra|avoid adding)\s*(any)?\s*", "", low).rstrip(".")
            if cleaned:
                extra_neg.append(cleaned)
            continue
        # Strip pure boilerplate sentences that waste CLIP tokens
        if any(
            phrase in low
            for phrase in (
                "recreate the exact same character from the reference",
                "preserving its original appearance",
                "preserve the original sticker",
                "keep the entire character clearly visible",
                "transparent background, isolated character",
            )
        ):
            continue
        kept_lines.append(line.strip())

    condensed = " ".join(kept_lines).strip()
    if not condensed:
        condensed = en_prompt.strip()

    # Remove common prefix like "Change only the character's pose:"
    condensed = re.sub(r"^change only (the character's )?pose:\s*", "", condensed, flags=re.IGNORECASE)

    # Avoid CLIP drawing objects mentioned in negation/simile like "invisible rope"
    if "invisible rope" in condensed.lower() or "overhead swing line" in condensed.lower():
        condensed = re.sub(
            r"(as if )?(grabbing and )?holding (onto )?(an )?invisible rope( or overhead swing line)?",
            "reaching upward with fingers curled in a gripping gesture",
            condensed,
            flags=re.IGNORECASE,
        )
        extra_neg.append("rope, swing line, string, pole")

    # Trim to ~60 words so it never exceeds CLIP's 77-token window
    words = condensed.split()
    if len(words) > 58:
        condensed = " ".join(words[:58])

    if is_edit and "white background" not in condensed.lower():
        condensed = f"{condensed}, clean bold sticker outlines, solid pure white background"

    return condensed, ", ".join(extra_neg)
