"""Constrained decoding: generate text that must follow fixed rules."""

import numpy as np

from llm_sdk import Small_LLM_Model


class DecodingError(Exception):
    """Raised when the constrained generation cannot finish."""


def is_prefix_of_any_name(text: str, names: list[str]) -> bool:
    """Return True if some name starts with text."""
    for name in names:
        if name.startswith(text):
            return True
    return False


def allowed_name_tokens(
    generated_text: str, names: list[str], id_to_text: dict[int, str]
) -> list[int]:
    """Return the token IDs that keep the text a prefix of some name."""
    allowed = []
    for token_id in id_to_text:
        candidate = generated_text + id_to_text[token_id]
        if is_prefix_of_any_name(candidate, names):
            allowed.append(token_id)
    return allowed


def pick_best_allowed(logits: list[float], allowed: list[int]) -> int:
    """Return the allowed token ID with the highest logit."""
    scores = np.full(len(logits), -np.inf)
    for token_id in allowed:
        scores[token_id] = logits[token_id]
    return int(np.argmax(scores))


def generate_function_name(
    model: Small_LLM_Model,
    id_to_text: dict[int, str],
    prompt: str,
    names: list[str],
    max_steps: int = 30,
) -> str:
    """Let the model choose one of the names, token by token.

    Raises:
        DecodingError: if no name is complete after max_steps tokens.
    """
    ids = model.encode(prompt).tolist()[0]
    generated_text = ""
    for _ in range(max_steps):
        if generated_text in names:
            return generated_text
        allowed = allowed_name_tokens(generated_text, names, id_to_text)
        if len(allowed) == 0:
            break
        logits = model.get_logits_from_input_ids(ids)
        chosen = pick_best_allowed(logits, allowed)
        ids.append(chosen)
        generated_text = generated_text + id_to_text[chosen]
    if generated_text in names:
        return generated_text
    raise DecodingError(
         f"Could not generate a function name: {generated_text!r}")
