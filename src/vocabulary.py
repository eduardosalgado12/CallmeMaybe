"""Map token IDs to their text, using the model's vocabulary file."""

import json

from llm_sdk import Small_LLM_Model


def load_id_to_text(model: Small_LLM_Model) -> dict[int, str]:
    """Return a dictionary that maps each token ID to its text."""
    path = model.get_path_to_vocab_file()
    with open(path, "r", encoding="utf-8") as file:
        vocab = json.load(file)

    id_to_text: dict[int, str] = {}
    for text in vocab:
        id_to_text[vocab[text]] = text
    return id_to_text


def find_token_id(id_to_text: dict[int, str], text: str) -> int:
    """Return the ID of the token with exactly this text."""
    for token_id in id_to_text:
        if id_to_text[token_id] == text:
            return token_id
    raise ValueError(f"Token not found in vocabulary: {text!r}")
