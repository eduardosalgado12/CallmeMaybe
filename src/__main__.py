"""Entry point of the program: python -m src."""

import argparse
import sys
import time
import re
import json
from pathlib import Path

from llm_sdk import Small_LLM_Model

from src.loader import InputError, load_functions, load_prompts
from src.decoder import (
    DecodingError,
    generate_arguments,
    generate_function_name,
)
from src.prompt import build_function_prompt
from src.vocabulary import load_id_to_text, find_token_id
from src.models import FunctionDefinition, FunctionCall


def parse_arguments() -> argparse.Namespace:
    """Read the command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Translate prompts into function calls."
    )
    parser.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json",
    )
    parser.add_argument(
        "--input",
        default="data/input/function_calling_tests.json",
    )
    parser.add_argument(
        "--output",
        default="data/output/function_calls.json",
    )
    return parser.parse_args()


def find_function(
    functions: list[FunctionDefinition], name: str
) -> FunctionDefinition:
    """Return the function definition with the given name."""
    for function in functions:
        if function.name == name:
            return function
    raise DecodingError(f"Unknown function: {name}")


def save_results(results: list[FunctionCall], path: str) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    data = [result.model_dump() for result in results]
    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


def main() -> int:
    """Run the program and return the exit code."""
    args = parse_arguments()
    results: list[FunctionCall] = []
    try:
        functions = load_functions(args.functions_definition)
        prompts = load_prompts(args.input)
    except InputError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    print("Loading the model...")
    model = Small_LLM_Model()
    id_to_text = load_id_to_text(model)
    newline_id = find_token_id(id_to_text, "Ċ")

    names = []
    for function in functions:
        names.append(function.name)

    start = time.perf_counter()
    for item in prompts:
        prompt = build_function_prompt(functions, item.prompt)
        try:
            name = generate_function_name(model, id_to_text, prompt, names)
            function = find_function(functions, name)
            values = generate_arguments(
                model, id_to_text, prompt, function, newline_id
            )
            if "regex" in values:
                try:
                    re.compile(str(values["regex"]))
                except re.error as error:
                    print(
                        f"Error for {item.prompt!r}: invalid regex {values['regex']!r} ({error})",
                        file=sys.stderr,
                    )
            results.append(
                FunctionCall(prompt=item.prompt, name=name, parameters=values)
            )
            print(f"{item.prompt} -> {name} {values}")
        except DecodingError as error:
            print(f"Error for {item.prompt!r}: {error}", file=sys.stderr)
    elapsed = time.perf_counter() - start
    print(f"Processed {len(prompts)} prompts in {elapsed:.1f} s")
    try:
        save_results(results, args.output)
    except OSError as error:
        print(f"Error writing output: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
