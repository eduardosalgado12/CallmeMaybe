"""Build the text prompts given to the LLM."""

from src.models import FunctionDefinition


def build_function_prompt(
    functions: list[FunctionDefinition], request: str
) -> str:
    """Return the prompt used to choose the function for a request."""
    prompt = "Available functions:\n"
    for function in functions:
        prompt = prompt + function.name + ": " + function.description + "\n"
    prompt = prompt + "\n"
    prompt = prompt + "Request: " + request + "\n"
    prompt = prompt + "Function name:\n"
    return prompt
