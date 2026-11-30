"""Read and validate the input JSON files."""

import json
from typing import Any

from pydantic import ValidationError

from src.models import FunctionDefinition, PromptItem


class InputError(Exception):
    """Raised when an input file is missing or invalid."""


def read_json(path: str) -> Any:
    """Read a JSON file and return its content.

    Raises:
        InputError: if the file is missing, unreadable or not valid JSON.
    """
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError as error:
        raise InputError(f"File not found: {path}") from error
    except json.JSONDecodeError as error:
        raise InputError(f"Invalid JSON in {path}: {error}") from error
    except OSError as error:
        raise InputError(f"Cannot read {path}: {error}") from error


def load_functions(path: str) -> list[FunctionDefinition]:
    """Load and validate the function definitions file.

    Raises:
        InputError: if the file is missing, invalid or empty.
    """
    data = read_json(path)
    if not isinstance(data, list):
        raise InputError(f"{path} must contain a JSON array")
    if len(data) == 0:
        raise InputError(f"{path} does not define any function")

    functions = []
    for index in range(len(data)):
        try:
            functions.append(FunctionDefinition.model_validate(data[index]))
        except ValidationError as error:
            raise InputError(
                f"Invalid function at position {index} in {path}:\n{error}"
            ) from error
    return functions


def load_prompts(path: str) -> list[PromptItem]:
    """Load and validate the function calling tests file.

    Raises:
        InputError: if the file is missing, invalid or empty.
    """
    data = read_json(path)
    if not isinstance(data, list):
        raise InputError(f"{path} must contain a JSON array")
    if len(data) == 0:
        raise InputError(f"{path} does not contain any prompt")

    prompts = []
    for index in range(len(data)):
        try:
            prompts.append(PromptItem.model_validate(data[index]))
        except ValidationError as error:
            raise InputError(
                f"Invalid prompt at position {index} in {path}:\n{error}"
            ) from error
    return prompts
