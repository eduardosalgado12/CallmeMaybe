"""Constrained decoding: generate text that must follow fixed rules."""

from typing import Callable

import numpy as np
from llm_sdk import Small_LLM_Model

from src.models import FunctionDefinition

BOOLEAN_CHOICES = ("true", "false")


class DecodingError(Exception):
    """Raised when the constrained generation cannot finish."""


def allowed_tokens(
    generated_text: str,
    is_valid_prefix: Callable[[str], bool],
    id_to_text: dict[int, str],
) -> list[int]:
    """Return the token IDs that keep the text valid for the given rule."""
    allowed = []
    for token_id in id_to_text:
        candidate = generated_text + id_to_text[token_id]
        if is_valid_prefix(candidate):
            allowed.append(token_id)
    return allowed


def is_prefix_of_any_name(text: str, names: list[str]) -> bool:
    """Return True if some name starts with text."""
    for name in names:
        if name.startswith(text):
            return True
    return False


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
        allowed = allowed_tokens(
            generated_text,
            lambda text: is_prefix_of_any_name(text, names),
            id_to_text,
        )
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


def generate_number(
    model: Small_LLM_Model,
    id_to_text: dict[int, str],
    prompt: str,
    newline_id: int,
    max_steps: int = 20,
) -> float:
    """Let the model write a number, token by token.

    Raises:
        DecodingError: if no complete number is written in max_steps.
    """
    ids = model.encode(prompt).tolist()[0]
    generated_text = ""
    for _ in range(max_steps):
        allowed = allowed_tokens(generated_text, is_number_prefix, id_to_text)
        if is_complete_number(generated_text):
            allowed.append(newline_id)
        if len(allowed) == 0:
            break
        logits = model.get_logits_from_input_ids(ids)
        chosen = pick_best_allowed(logits, allowed)
        if chosen == newline_id:
            return float(generated_text)
        ids.append(chosen)
        generated_text = generated_text + id_to_text[chosen]
    if is_complete_number(generated_text):
        return float(generated_text)
    raise DecodingError(f"Could not generate a number: {generated_text!r}")


def string_tokens(id_to_text: dict[int, str]) -> list[int]:
    return list(id_to_text.keys())


def generate_string(
    model: Small_LLM_Model,
    id_to_text: dict[int, str],
    prompt: str,
    max_steps: int = 50,
) -> str:
    ids = model.encode(prompt).tolist()[0]
    value_ids: list[int] = []
    allowed = string_tokens(id_to_text)

    for _ in range(max_steps):
        logits = model.get_logits_from_input_ids(ids)
        chosen = pick_best_allowed(logits, allowed)
        ids.append(chosen)

        if '"' in id_to_text[chosen]:
            return model.decode(value_ids).strip()

        value_ids.append(chosen)

    raise DecodingError("String did not end within max_steps")


def generate_boolean(
    model: Small_LLM_Model,
    id_to_text: dict[int, str],
    prompt: str,
    max_steps: int = 10,
) -> bool:
    ids = model.encode(prompt).tolist()[0]
    generated_text = ""

    for _ in range(max_steps):
        allowed = []
        for token_id, text in id_to_text.items():
            clean = text.replace("Ġ", "")
            if clean and any(
                choice.startswith(generated_text + clean)
                for choice in BOOLEAN_CHOICES
            ):
                allowed.append(token_id)
        logits = model.get_logits_from_input_ids(ids)
        chosen = pick_best_allowed(logits, allowed)
        ids.append(chosen)
        generated_text += id_to_text[chosen].replace("Ġ", "")

        if generated_text == "true":
            return True
        if generated_text == "false":
            return False

    raise DecodingError("Boolean did not resolve within max_steps")


def generate_arguments(
    model: Small_LLM_Model,
    id_to_text: dict[int, str],
    prompt: str,
    function: FunctionDefinition,
    newline_id: int,
) -> dict[str, float | str | bool]:
    """Generate a value for each parameter of the chosen function.

    Raises:
        DecodingError: if a value cannot be generated.
    """
    values: dict[str, float | str | bool | int] = {}
    prompt = prompt + function.name + "\n"
    for param_name in function.parameters:
        param_type = function.parameters[param_name].type
        prompt = prompt + param_name + " = "
        value: float | str | bool | int
        if param_type == "number" or param_type == "float":
            value = generate_number(model, id_to_text, prompt, newline_id)
        elif param_type == "integer":
            value = int(generate_number(model, id_to_text, prompt, newline_id))
        elif param_type == "string":
            value = generate_string(model, id_to_text, prompt + '"')
        elif param_type == "boolean":
            value = generate_boolean(model, id_to_text, prompt)
        else:
            raise DecodingError(f"Unsupported parameter type: {param_type}")
        values[param_name] = value
        prompt = prompt + str(value) + "\n"
    return values
