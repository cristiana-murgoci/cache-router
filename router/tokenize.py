"""Prompt text -> token ids, for building block chains in the real router.

The router needs the same token boundaries the serving engine uses, otherwise
its 16-token blocks do not line up with the engine's cache blocks. `HFTokenizer`
loads the served model's own tokenizer. `WordTokenizer` is a dependency-free
stand-in (one whitespace-separated word = one token) used by the mock backend
and the tests.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

Message = Mapping[str, Any]


class Tokenizer(Protocol):
    def completion(self, prompt: str) -> list[int]: ...

    def chat(self, messages: Sequence[Message]) -> list[int]: ...


def _word_id(word: str) -> int:
    return int.from_bytes(hashlib.blake2b(word.encode(), digest_size=4).digest(), "little")


def _content_text(content: object) -> str:
    """Text of an OpenAI message `content` (a string or a list of typed parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, dict)]
        return " ".join(str(p) for p in parts)
    return ""


class WordTokenizer:
    """One token per whitespace-separated word; ids are stable across processes."""

    def completion(self, prompt: str) -> list[int]:
        return [_word_id(w) for w in prompt.split()]

    def chat(self, messages: Sequence[Message]) -> list[int]:
        out: list[int] = []
        for m in messages:
            out.append(_word_id(f"<{m.get('role', 'user')}>"))
            out.extend(self.completion(_content_text(m.get("content"))))
        return out


class HFTokenizer:
    """The served model's tokenizer, loaded with Hugging Face `transformers`."""

    def __init__(self, model: str) -> None:
        from transformers import AutoTokenizer

        self._tok: Any = AutoTokenizer.from_pretrained(model)  # type: ignore[no-untyped-call]

    def completion(self, prompt: str) -> list[int]:
        return [int(t) for t in self._tok.encode(prompt)]

    def chat(self, messages: Sequence[Message]) -> list[int]:
        ids = self._tok.apply_chat_template(
            [dict(m) for m in messages], tokenize=True, add_generation_prompt=True
        )
        return [int(t) for t in ids]


def load(name: str) -> Tokenizer:
    """`words` for the stand-in, anything else is a Hugging Face model id."""
    if name == "words":
        return WordTokenizer()
    return HFTokenizer(name)
