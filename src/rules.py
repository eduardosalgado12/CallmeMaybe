
"""Rules that decide which text is valid, without using the model."""

from typing import Callable
import numpy as np

REGEX_CHARS = set(
    "abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789"
    "()[]{}+*?.^$|-,\\ "
)
DIGITS = "0123456789"
BOOLEAN_CHOICES = ("true", "false")


def is_prefix_of_any_name(text: str, names: list[str]) -> bool:
    """Return True if some name starts with text."""
    for name in names:
        if name.startswith(text):
            return True
    return False


def is_number_prefix(text: str) -> bool:
    """Return True if text could still become a valid number."""
    seen_dot = False
    for i in range(len(text)):
        char = text[i]
        if char == "-":
            if i != 0:
                return False
        elif char == ".":
            if seen_dot:
                return False
            seen_dot = True
        elif char.isdigit():
            pass
        else:
            return False
    return True


def is_complete_number(text: str) -> bool:
    """Return True if text is already a complete, valid number."""
    if not is_number_prefix(text):
        return False
    has_digit = False
    for char in text:
        if char.isdigit():
            has_digit = True
    if not has_digit:
        return False
    if text.endswith("-") or text.endswith("."):
        return False
    return True


def allowed_tokens(
    generated_text: str,
    is_valid_prefix: Callable[[str], bool],
    id_to_text: dict[int, str],
) -> list[int]:
    """Return the token IDs that keep the text valid,
        ignoring the Ġ space marker."""
    allowed = []
    for token_id, text in id_to_text.items():
        clean = text.replace("Ġ", "")
        if clean == "":
            continue
        if is_valid_prefix(generated_text + clean):
            allowed.append(token_id)
    return allowed


def pick_best_allowed(logits: list[float], allowed: list[int]) -> int:
    """Return the allowed token ID with the highest logit."""
    scores = np.full(len(logits), -np.inf)
    for token_id in allowed:
        scores[token_id] = logits[token_id]
    return int(np.argmax(scores))


def regex_token_lists(
    id_to_text: dict[int, str]
) -> tuple[list[int], list[int]]:
    inside = []
    outside = []
    for token_id, text in id_to_text.items():
        clean = text.replace("Ġ", " ")
        if clean and all(char in REGEX_CHARS for char in clean):
            inside.append(token_id)
            if ")" not in clean:
                outside.append(token_id)
        if clean == '"':
            outside.append(token_id)
    return inside, outside


def is_boolean_prefix(text: str) -> bool:
    return any(choice.startswith(text) for choice in BOOLEAN_CHOICES)
