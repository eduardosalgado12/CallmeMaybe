"""Constrained decoding: generate text that must follow fixed rules."""

from typing import Any

from llm_sdk import Small_LLM_Model

from src.models import FunctionDefinition, ParameterSpec
from src.rules import (
    allowed_tokens,
    is_complete_number,
    is_number_prefix,
    pick_best_allowed,
    regex_token_lists,
    is_prefix_of_any_name,
    is_boolean_prefix
)
from src.vocabulary import find_token_id


class DecodingError(Exception):
    """Raised when the constrained generation cannot finish."""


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


class Generator:
    """Generate argument values token by token, following fixed rules."""

    def __init__(
        self,
        model: Small_LLM_Model,
        id_to_text: dict[int, str],
    ) -> None:
        self.model = model
        self.id_to_text = id_to_text
        self.newline_id = find_token_id(id_to_text, "Ċ")
        self.all_tokens = list(id_to_text.keys())
        self.inside, self.outside = regex_token_lists(id_to_text)

    def generate_number(self, prompt: str, max_steps: int = 20) -> float:
        ids = self.model.encode(prompt).tolist()[0]
        generated_text = ""
        for _ in range(max_steps):
            allowed = allowed_tokens(
                generated_text,
                is_number_prefix,
                self.id_to_text,
            )
            if is_complete_number(generated_text):
                allowed.append(self.newline_id)
            if len(allowed) == 0:
                break
            logits = self.model.get_logits_from_input_ids(ids)
            chosen = pick_best_allowed(logits, allowed)
            if chosen == self.newline_id:
                return float(generated_text)
            ids.append(chosen)
            generated_text += self.id_to_text[chosen]
        if is_complete_number(generated_text):
            return float(generated_text)
        raise DecodingError(f"Could not generate a number: {generated_text!r}")

    def generate_string(self, prompt: str, max_steps: int = 50) -> str:
        ids = self.model.encode(prompt).tolist()[0]
        value_ids: list[int] = []
        for _ in range(max_steps):
            logits = self.model.get_logits_from_input_ids(ids)
            chosen = pick_best_allowed(logits, self.all_tokens)
            ids.append(chosen)
            if '"' in self.id_to_text[chosen]:
                return self.model.decode(value_ids).strip()
            value_ids.append(chosen)
        raise DecodingError("String did not end within max_steps")

    def generate_boolean(self, prompt: str, max_steps: int = 10) -> bool:
        ids = self.model.encode(prompt).tolist()[0]
        generated_text = ""
        for _ in range(max_steps):
            allowed = allowed_tokens(
                generated_text,
                is_boolean_prefix,
                self.id_to_text)
            logits = self.model.get_logits_from_input_ids(ids)
            chosen = pick_best_allowed(logits, allowed)
            ids.append(chosen)
            generated_text += self.id_to_text[chosen].replace("Ġ", "")
            if generated_text == "true":
                return True
            if generated_text == "false":
                return False
        raise DecodingError("Boolean did not resolve within max_steps")

    def generate_regex(self, prompt: str, max_steps: int = 60) -> str:
        ids = self.model.encode(prompt).tolist()[0]
        value_ids: list[int] = []
        balance = 0
        for _ in range(max_steps):
            allowed = self.inside if balance > 0 else self.outside
            logits = self.model.get_logits_from_input_ids(ids)
            chosen = pick_best_allowed(logits, allowed)
            ids.append(chosen)
            text = self.id_to_text[chosen]
            print(repr(text), balance)
            if '"' in text and balance == 0:
                return self.model.decode(value_ids).strip()
            balance += text.count("(") - text.count(")")
            value_ids.append(chosen)
        raise DecodingError("Regex did not end within max_steps")

    def generate_value(
        self,
        prompt: str,
        name: str,
        spec: ParameterSpec,
    ) -> Any:
        if spec.type == "number" or spec.type == "float":
            return self.generate_number(prompt)
        if spec.type == "integer":
            return int(self.generate_number(prompt))
        if spec.type == "boolean":
            return self.generate_boolean(prompt)
        if spec.type == "string" and name == "regex":
            return self.generate_regex(prompt + '"')
        if spec.type == "string":
            return self.generate_string(prompt + '"')
        if spec.type == "object" and spec.properties is not None:
            return self.generate_object(prompt, spec.properties)
        raise DecodingError(f"Unsupported parameter type: {spec.type}")

    def generate_object(
        self,
        prompt: str,
        properties: dict[str, ParameterSpec],
    ) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for name in properties:
            prompt = prompt + name + " = "
            value = self.generate_value(prompt, name, properties[name])
            result[name] = value
            prompt = prompt + str(value) + "\n"
        return result

    def generate_arguments(
        self,
        prompt: str,
        function: FunctionDefinition,
    ) -> dict[str, Any]:
        """Generate arguments for a function definition."""
        prompt = prompt + function.name + "\n"
        return self.generate_object(prompt, function.parameters)
