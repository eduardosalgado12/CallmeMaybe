"""Entry point of the program: python -m src."""

import argparse
import sys
import time
import re
import json
from pathlib import Path
from pydantic import ValidationError

from llm_sdk import Small_LLM_Model

from src.loader import InputError, load_functions, load_prompts
from src.decoder import (
    Generator,
    DecodingError,
    generate_function_name
)
from src.prompt import build_function_prompt
from src.vocabulary import load_id_to_text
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
    args = parse_arguments()

    try:
        functions = load_functions(args.functions_definition)
        prompts = load_prompts(args.input)
    except InputError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    model = Small_LLM_Model()
    id_to_text = load_id_to_text(model)
    generator = Generator(model, id_to_text)
    names = [function.name for function in functions]
    results: list[FunctionCall] = []

    start = time.perf_counter()
    for item in prompts:
        prompt_start = time.perf_counter()
        prompt = build_function_prompt(functions, item.prompt)
        try:
            name = generate_function_name(model, id_to_text, prompt, names)
            function = find_function(functions, name)
            values = generator.generate_arguments(prompt, function)
        except DecodingError as error:
            print(f"Error for {item.prompt!r}: {error}", file=sys.stderr)
            continue
        if "regex" in values:
            try:
                re.compile(str(values["regex"]))
            except re.error as error:
                print(
                    f"Warning for {item.prompt!r}: invalid regex ({error})",
                    file=sys.stderr,
                )
        try:
            results.append(
                FunctionCall(prompt=item.prompt, name=name, parameters=values)
            )
        except ValidationError as error:
            print(f"Error for {item.prompt!r}: invalid output ({error})",
                  file=sys.stderr)
            continue
        elapsed = time.perf_counter() - prompt_start
        print(f"{item.prompt} -> {name} {values} ({elapsed:.1f} s)")

    total = time.perf_counter() - start
    minutes = int(total // 60)
    seconds = total % 60
    print(f"Processed {len(prompts)} prompts in {minutes} min {seconds:.1f} s")

    try:
        save_results(results, args.output)
    except OSError as error:
        print(f"Error writing output: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
