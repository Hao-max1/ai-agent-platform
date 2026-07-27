from __future__ import annotations

"""Text processing utilities."""

import re


def truncate_text(text: str, max_length: int = 500, suffix: str = "...") -> str:
    """Truncate text to a maximum length, preserving word boundaries.

    Args:
        text: Input text to truncate.
        max_length: Maximum character count (including suffix).
        suffix: String to append when truncated.

    Returns:
        Truncated text with suffix if truncated, or original text if within limit.
    """
    if len(text) <= max_length:
        return text

    effective_length = max_length - len(suffix)
    if effective_length <= 0:
        return suffix

    truncated = text[:effective_length]
    # Try to cut at last space for word boundary
    last_space = truncated.rfind(" ")
    if last_space > effective_length // 2:
        truncated = truncated[:last_space]

    return truncated + suffix


def mask_sensitive(
    text: str,
    patterns: dict[str, str] | None = None,
) -> str:
    """Mask sensitive information in text.

    Args:
        text: Input text potentially containing sensitive data.
        patterns: Dict of {name: regex_pattern} for custom patterns.

    Returns:
        Text with sensitive data replaced by masks.
    """
    default_patterns = {
        "phone": r"\b1[3-9]\d{9}\b",
        "id_card": r"\b\d{17}[\dXx]\b",
        "email": r"\b[\w.-]+@[\w.-]+\.\w+\b",
        "bank_card": r"\b\d{16,19}\b",
    }

    all_patterns = {**default_patterns, **(patterns or {})}

    masks = {
        "phone": "***-****-****",
        "id_card": "******************",
        "email": "***@***.***",
        "bank_card": "****-****-****-****",
    }

    result = text
    for name, pattern in all_patterns.items():
        mask = masks.get(name, "***")
        result = re.sub(pattern, mask, result)

    return result


def count_tokens_estimate(text: str) -> int:
    """Rough token count estimation (Chinese/English aware).

    This is a heuristic approximation. For precise counts, use tiktoken.

    Args:
        text: Input text.

    Returns:
        Estimated token count.
    """
    chinese_chars = len(re.findall(r"[一-鿿]", text))
    english_words = len(re.findall(r"[a-zA-Z]+", text))
    # Rough: 1 Chinese char ≈ 1.5 tokens, 1 English word ≈ 1.3 tokens
    return int(chinese_chars * 1.5 + english_words * 1.3)
