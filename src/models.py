"""Pydantic models for the input and output files."""

from pydantic import BaseModel, ConfigDict
from typing import Any


class ParameterSpec(BaseModel):
    """Type information for one parameter or return value."""

    type: str
    properties: dict[str, "ParameterSpec"] | None = None


class FunctionDefinition(BaseModel):
    """One function that the LLM can choose from."""

    name: str
    description: str
    parameters: dict[str, ParameterSpec]
    returns: ParameterSpec


class PromptItem(BaseModel):
    """One natural-language request to process."""

    prompt: str


class FunctionCall(BaseModel):
    """One result written to the output file."""

    model_config = ConfigDict(extra="forbid")

    prompt: str
    name: str
    parameters: dict[str, Any]
